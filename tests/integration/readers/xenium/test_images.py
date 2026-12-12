"""Xenium post-run registration, native image grids and multiscale representation."""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest
from dask.callbacks import Callback
from spatialdata.transformations import Affine, Identity, get_transformation
from xarray import DataTree

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.xenium import xenium
from tests.integration.readers.xenium import _fixtures as fx
from tests.integration.readers.xenium._assertions import global_transform, single_scale

if TYPE_CHECKING:
    from pathlib import Path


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

        assert sorted(result.images) == ["he_image", "if_image", "morphology_focus"]
        assert isinstance(global_transform(result.images["he_image"]), Affine)
        immunofluorescence = single_scale(result.images["if_image"])
        if with_if_matrix:
            np.testing.assert_array_equal(
                global_transform(immunofluorescence).to_affine_matrix(("x", "y"), ("x", "y")),
                np.diag([fx.PIXEL_SIZE, fx.PIXEL_SIZE, 1]) @ [[2, 0, -4], [0, 2, 3], [0, 0, 1]],
            )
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

        result = xenium(bundle.root)

        he, immunofluorescence = (single_scale(result.images[name]) for name in ("he_image", "if_image"))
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
        with warning:
            result = xenium(bundle.root, he_alignment=mode)

        transform = global_transform(result.images["he_image"])
        assert isinstance(transform, Affine)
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

    def test_explicit_he_fit_rejects_malformed_keypoints_with_a_valid_matrix(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_2_0, fx.Options(aligned=("he",)))
        points = tmp_path / "synthetic_keypoints.csv"
        points.write_text("fixedX,fixedY,alignmentX,alignmentY\n0,0,1,1\n")

        with pytest.raises(ReaderFormatError, match="too few") as caught:
            xenium(bundle.root, he_alignment="affine")

        assert caught.value.path == points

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
