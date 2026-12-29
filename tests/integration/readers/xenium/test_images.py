"""Xenium post-run registration, native image grids and multiscale representation."""

from __future__ import annotations

import json
from contextlib import nullcontext
from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest
from dask.callbacks import Callback
from spatialdata import read_zarr
from spatialdata.transformations import Affine, Identity, get_transformation
from xarray import DataTree

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.xenium import xenium
from tests._assertions import json_object
from tests.integration._coordinates import before_and_after, check_grid, check_pixels
from tests.integration.readers.xenium import _fixtures as fx
from tests.integration.readers.xenium._assertions import global_transform, single_scale

if TYPE_CHECKING:
    from pathlib import Path


class TestMissingPitch:
    def test_selected_calibration(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_2_0, fx.Options(aligned=("he",)))
        path = bundle.root / "experiment.xenium"
        manifest = json.loads(path.read_text())
        del manifest["pixel_size"]
        path.write_text(json.dumps(manifest))

        with pytest.warns(UserWarning, match="xenium.*native morphology OME"):
            both = xenium(bundle.root, elements=("morphology_focus", "cell_labels", "he_image"))
        attrs = json_object(both.attrs, "spatialdata_io", "dataset")
        assert "pixel_size" not in json_object(attrs, "source", "experiment")
        assert attrs["pixel_calibration"] == {"calibration_source": "morphology_ome", "pixel_size_um": fx.PIXEL_SIZE}
        assert both.coordinate_systems == ["global"]

        target = tmp_path / "recovered.zarr"
        both.write(target)
        reopened = read_zarr(target)
        assert (
            json_object(reopened.attrs, "spatialdata_io", "dataset")["pixel_calibration"] == attrs["pixel_calibration"]
        )

        # H&E columns run along +Y and rows along -X in the focus image.
        for data in (both, reopened):
            check_grid(data.images["morphology_focus"], "global", first=(0.10625, 0.10625), spacing=(0.2125, 0.2125))
            check_pixels(
                single_scale(data.images["he_image"]),
                "global",
                [[0, 0], [1, 0], [3, 2]],
                np.array([[9.75, 2.25], [9.75, 2.75], [8.75, 3.75]]) * fx.PIXEL_SIZE,
            )

        # NGFF includes the existing channel axis in the transform. Compare both maps in CYX order.
        axes = ("c", "y", "x")
        assert reopened.images["he_image"].dims == both.images["he_image"].dims == axes
        assert reopened.images["he_image"].sizes == both.images["he_image"].sizes
        np.testing.assert_array_equal(
            global_transform(reopened.images["he_image"]).to_affine_matrix(axes, axes),
            global_transform(both.images["he_image"]).to_affine_matrix(axes, axes),
        )

        with pytest.warns(UserWarning, match="xenium.*masks/homogeneous_transform"):
            mask = xenium(bundle.root, elements=("cell_labels",))
        assert (
            json_object(mask.attrs, "spatialdata_io", "dataset", "pixel_calibration")["calibration_source"]
            == "mask_transform"
        )
        assert global_transform(mask.labels["cell_labels"]) == global_transform(both.labels["cell_labels"])

        transcripts = xenium(bundle.root, elements=("transcripts",))
        assert transcripts.coordinate_systems == ["global"]
        assert "pixel_calibration" not in json_object(transcripts.attrs, "spatialdata_io", "dataset")

        with pytest.raises(ReaderFormatError, match="pixel_size"):
            xenium(bundle.root, elements=("he_image",))


class TestAlignedImages:
    """Check H&E and IF alignment, source selection and frame independence."""

    def test_explicit_post_run_images_are_required_and_independent(self, tmp_path: Path) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(aligned=("if",)))
        with pytest.raises(ReaderFormatError, match="no H&E image"):
            xenium(tmp_path, elements=("he_image",))
        (tmp_path / "broken_he_image.ome.tif").write_bytes(b"bad")
        result = xenium(tmp_path, elements=("if_image",))
        assert set(result.images) == {"if_image"}
        assert not result.tables
        assert not result.labels
        assert not result.shapes
        assert not result.points

    @pytest.mark.parametrize("with_if_matrix", [False, True])
    def test_aligned_images(self, tmp_path: Path, *, with_if_matrix: bool) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_2_0, fx.Options(aligned=("he", "if")))
        if with_if_matrix:
            (tmp_path / "synthetic_if_imagealignment.csv").write_text("2,0,-4\n0,2,3\n0,0,1\n")

        result = xenium(bundle.root)

        records = json_object(result.attrs, "spatialdata_io", "elements")
        assert set(records) == {"he_image", "if_image"}
        assert json_object(records, "he_image", "registration") == {
            "transform_source": "matrix",
            "frame": "global",
            "units": "micrometer",
            "landmark_check": "not_supplied",
        }
        if not with_if_matrix:
            assert json_object(records, "if_image", "registration") == {
                "transform_source": "unregistered",
                "frame": "if_image_pixels",
                "units": "pixel",
                "landmark_check": "not_applicable",
            }
        assert sorted(result.images) == ["he_image", "if_image", "morphology_focus"]
        assert isinstance(global_transform(result.images["he_image"]), Affine)
        immunofluorescence = single_scale(result.images["if_image"])
        if with_if_matrix:
            # Twice the focus pitch, offset by (-4, 3) focus pixels.
            for data in before_and_after(result, tmp_path / "registered.zarr"):
                assert json_object(data.attrs, "spatialdata_io", "elements") == records
                check_grid(data.images["if_image"], "global", first=(-0.6375, 0.85), spacing=(0.425, 0.425))
        else:
            assert get_transformation(immunofluorescence, get_all=True) == {"if_image_pixels": Identity()}
        assert immunofluorescence.coords["c"].to_numpy().tolist() == ["CD20", "DAPI"]
        assert sorted(
            xenium(
                bundle.root,
                elements=(
                    "table",
                    "cell_labels",
                    "nucleus_labels",
                    "cell_boundaries",
                    "nucleus_boundaries",
                    "transcripts",
                    "morphology_focus",
                ),
            ).images
        ) == ["morphology_focus"]

    def test_unregistered_images_use_separate_pixel_frames(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_2_0, fx.Options(aligned=("he", "if")))
        (tmp_path / "synthetic_he_imagealignment.csv").unlink()

        with pytest.warns(UserWarning, match="unregistered") as caught:
            result = xenium(bundle.root)
        warnings = [str(w.message) for w in caught if "unregistered" in str(w.message)]
        assert len(warnings) == 2
        for frame in ("he_image_pixels", "if_image_pixels"):
            assert any("xenium" in w and frame in w for w in warnings)

        he, immunofluorescence = (single_scale(result.images[name]) for name in ("he_image", "if_image"))
        for data in before_and_after(result, tmp_path / "independent.zarr"):
            for name in ("he_image", "if_image"):
                assert (
                    json_object(data.attrs, "spatialdata_io", "elements", name, "registration")["frame"]
                    == name + "_pixels"
                )
                check_grid(data.images[name], name + "_pixels", first=(0.5, 0.5), spacing=(1, 1))
        assert get_transformation(he, get_all=True) == {"he_image_pixels": Identity()}
        assert get_transformation(immunofluorescence, get_all=True) == {"if_image_pixels": Identity()}
        assert sorted(result.filter_by_coordinate_system("global").images) == ["morphology_focus"]
        rgb_pixels = np.arange(12 * 16 * 3, dtype=np.uint8).reshape(12, 16, 3)
        if_pixels = np.arange(2 * 12 * 16, dtype=np.uint16).reshape(2, 12, 16)
        np.testing.assert_array_equal(he.data[:, :2, :3].compute(), np.moveaxis(rgb_pixels[:2, :3], -1, 0))
        np.testing.assert_array_equal(immunofluorescence.data[:, :2, :3].compute(), if_pixels[:, :2, :3])

    @pytest.mark.parametrize(
        ("mode", "with_matrix"), [("auto", False), ("auto", True), ("affine", True), ("similarity", True)]
    )
    def test_he_alignment_keypoints(
        self, tmp_path: Path, mode: Literal["auto", "affine", "similarity"], *, with_matrix: bool
    ) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_2_0, fx.Options(aligned=("he", "if")))
        matrix = tmp_path / "synthetic_he_imagealignment.csv"
        uses_matrix = with_matrix and mode == "auto"
        if uses_matrix:
            matrix.write_text("0.25,-0.5,30\n0.5,0,2\n0,0,1\n")
        else:
            matrix.unlink()
            if with_matrix:
                matrix.mkdir()
        (tmp_path / "synthetic_keypoints.csv").write_text(fx.HE_KEYPOINTS)

        warning = (
            pytest.warns(UserWarning, match=r"synthetic_he_imagealignment\.csv.*median residual.*4 landmarks")
            if uses_matrix
            else nullcontext()
        )
        if mode == "auto" and not with_matrix:
            warning = pytest.warns(UserWarning, match="xenium.*HE image.*no alignment matrix.*similarity")
        with warning:
            result = xenium(bundle.root, he_alignment=mode)

        transform = global_transform(result.images["he_image"])
        assert isinstance(transform, Affine)
        record = json_object(result.attrs, "spatialdata_io", "elements", "he_image", "registration")
        if uses_matrix:
            assert record["landmark_check"] == "high_residual"
            assert record["landmark_count"] == 4
        else:
            assert record["fit_model"] == ("similarity" if mode == "auto" else mode)
        if uses_matrix:
            expected = [[0.25, -0.5, 30], [0.5, 0, 2], [0, 0, 1]]
        elif mode != "affine":
            expected = [[3, 0, 9], [0, 3, 21], [0, 0, 1]]
        else:
            expected = [[2, 0, 10], [0, 4, 20], [0, 0, 1]]
        np.testing.assert_allclose(
            transform.to_affine_matrix(("x", "y"), ("x", "y")),
            np.diag([fx.PIXEL_SIZE, fx.PIXEL_SIZE, 1]) @ expected,
            atol=1e-14,
        )
        assert get_transformation(result.images["if_image"], get_all=True) == {"if_image_pixels": Identity()}

    def test_image_stem_keypoints_register_only_the_matching_stain(self, tmp_path: Path) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_2_0, fx.Options(aligned=("he", "if")))
        (tmp_path / "synthetic_he_imagealignment.csv").rename(tmp_path / "synthetic_he_image_imagealignment.csv")
        (tmp_path / "synthetic_if_image_keypoints.csv").write_text(fx.HE_KEYPOINTS)
        with pytest.warns(UserWarning, match=r"IF image.*similarity"):
            result = xenium(tmp_path, elements=("he_image", "if_image"))

        records = json_object(result.attrs, "spatialdata_io", "elements")
        assert json_object(records, "he_image", "registration")["transform_source"] == "matrix"
        assert json_object(records, "if_image", "registration")["transform_source"] == "keypoints"
        np.testing.assert_allclose(
            global_transform(result.images["if_image"]).to_affine_matrix(("x", "y"), ("x", "y")),
            np.diag([fx.PIXEL_SIZE, fx.PIXEL_SIZE, 1]) @ [[3, 0, 9], [0, 3, 21], [0, 0, 1]],
            atol=1e-14,
        )

    def test_explicit_he_fit_rejects_malformed_keypoints_with_a_valid_matrix(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_2_0, fx.Options(aligned=("he",)))
        points = tmp_path / "synthetic_keypoints.csv"
        points.write_text("fixedX,fixedY,alignmentX,alignmentY\n0,0,1,1\n")

        with pytest.raises(ReaderFormatError, match="too few") as caught:
            xenium(bundle.root, he_alignment="affine")

        assert any(str(points) in note for note in caught.value.__notes__)

    @pytest.mark.parametrize(
        ("mode", "expected"),
        [("affine", [[2, 0, 10], [0, 4, 20], [0, 0, 1]]), ("auto", [[3, 0, 9], [0, 3, 21], [0, 0, 1]])],
    )
    def test_he_imagealignment_csv_can_contain_keypoints(
        self, tmp_path: Path, mode: Literal["auto", "affine"], expected: list[list[float]]
    ) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_2_0, fx.Options(aligned=("he",)))
        (tmp_path / "synthetic_he_imagealignment.csv").write_bytes(
            b'\xef\xbb\xbf"alignmentY",note,"fixedX",alignmentX,fixedY\r\n'
            b"0,a,10,0,20\r\n0,b,14,2,20\r\n2,c,10,0,28\r\n2,d,14,2,28\r\n"
        )
        tasks: list[object] = []

        with Callback(pretask=lambda *args: tasks.append(args)):
            result = xenium(bundle.root, he_alignment=mode)

        assert not tasks
        he = single_scale(result.images["he_image"])
        assert he.dims == ("c", "y", "x")
        assert he.dtype == np.uint8
        np.testing.assert_allclose(
            global_transform(he).to_affine_matrix(("x", "y"), ("x", "y")),
            np.diag([fx.PIXEL_SIZE, fx.PIXEL_SIZE, 1]) @ expected,
            rtol=0,
            atol=1e-14,
        )

    @pytest.mark.parametrize("filename", ["metrics_summary.csv", "synthetic_he_imagealignment.csv"])
    def test_plain_csv_with_gzip_named_target(self, tmp_path: Path, filename: str) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_2_0, fx.Options(aligned=("he",)))
        (tmp_path / "synthetic_he_imagealignment.csv").write_text(fx.HE_KEYPOINTS)
        logical = tmp_path / filename
        payload = logical.rename(tmp_path / "payload.gz")
        logical.symlink_to(payload)

        for policy in ("strict", "relaxed"):
            result = xenium(bundle.root, elements=("he_image",), he_alignment="affine", path_policy=policy)
            metrics = json_object(result.attrs, "spatialdata_io", "dataset", "source", "metrics_summary")
            assert metrics["num_cells_detected"] == 4
            np.testing.assert_allclose(
                global_transform(result.images["he_image"]).to_affine_matrix(("x", "y"), ("x", "y")),
                np.diag([fx.PIXEL_SIZE, fx.PIXEL_SIZE, 1]) @ [[2, 0, 10], [0, 4, 20], [0, 0, 1]],
                atol=1e-14,
            )

    def test_he_preview_matrix_spelling_takes_precedence_over_keypoints(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_2_0, fx.Options(aligned=("he",)))
        matrix = tmp_path / "synthetic_he_imagealignment.csv"
        matrix.rename(tmp_path / "synthetic_he_alignment.csv")
        (tmp_path / "synthetic_keypoints.csv").write_text(
            "fixedX,fixedY,alignmentX,alignmentY\n50,20,0,0\n54,20,2,0\n50,28,0,2\n54,28,2,2\n"
        )

        with pytest.warns(UserWarning, match=r"synthetic_he_alignment\.csv.*median residual.*4 landmarks"):
            result = xenium(bundle.root)

        transform = global_transform(result.images["he_image"])
        np.testing.assert_array_equal(
            transform.to_affine_matrix(("x", "y"), ("x", "y")),
            np.diag([fx.PIXEL_SIZE, fx.PIXEL_SIZE, 1]) @ [[0, -0.5, 10], [0.5, 0, 2], [0, 0, 1]],
        )


class TestNativeRasters:
    """Check morphology values, grid dimensions and pyramid selections."""

    def test_mip_of_xoa_1(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_1_9)

        mip = single_scale(
            xenium(
                bundle.root,
                elements=(
                    "table",
                    "cell_labels",
                    "nucleus_labels",
                    "cell_boundaries",
                    "nucleus_boundaries",
                    "transcripts",
                    "morphology_focus",
                    "morphology_mip",
                ),
            ).images["morphology_mip"]
        )

        np.testing.assert_array_equal(mip.data.compute(), bundle.focus + np.uint16(500))

    def test_pyramids_and_chunks(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0)

        result = xenium(bundle.root, scale_factors=(2,), chunks=(1, 8, 16))

        image = result.images["morphology_focus"]
        labels = result.labels["cell_labels"]
        assert isinstance(image, DataTree)
        assert isinstance(labels, DataTree)
        assert image["scale0"]["image"].data.chunksize == (1, 8, 16)
        assert labels["scale0"]["image"].data.chunksize == (8, 16)
        assert labels["scale1"]["image"].shape == (12, 16)
        for data in before_and_after(result, tmp_path / "pyramids.zarr"):
            check_grid(data.images["morphology_focus"], "global", first=(0.10625, 0.10625), spacing=(0.2125, 0.2125))
        np.testing.assert_array_equal(labels["scale0"]["image"].data.compute(), bundle.cell_mask)

    def test_scale_factors_must_fit_every_raster(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0)

        # The 24 x 32 pixel fixture cannot be reduced by 32.
        with pytest.raises(ValueError, match=r"exceed the spatial extent of cell labels \(24 x 32 pixels\)"):
            xenium(
                bundle.root,
                elements=(
                    "table",
                    "cell_labels",
                    "nucleus_labels",
                    "cell_boundaries",
                    "nucleus_boundaries",
                    "transcripts",
                ),
                scale_factors=(4, 8),
            )
        with pytest.raises(ValueError, match=r"exceed the spatial extent of the morphology image"):
            xenium(
                bundle.root,
                elements=("table", "cell_boundaries", "nucleus_boundaries", "transcripts", "morphology_focus"),
                table_target=None,
                scale_factors=(4, 8),
            )
