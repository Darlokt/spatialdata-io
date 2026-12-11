"""Aligned H&E and IF images: declared axes, channel names and the micrometre transform."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import tifffile
from dask.callbacks import Callback
from spatialdata.transformations import Affine, Scale, get_transformation

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.xenium import xenium_aligned_image

if TYPE_CHECKING:
    from pathlib import Path


# Rows of a real Xenium Explorer H&E alignment (pancreas, XOA 1.6.0.8).
MATRIX = [[0.00184638, 0.64417243, 1433.27392], [-0.6441724, 0.00184638, 12184.7121], [0.0, 0.0, 1.0]]
PIXEL_SIZE = 0.2125


def _csv(path: Path, rows: list[list[float]] | str) -> ArtifactFile:
    path.write_text(rows if isinstance(rows, str) else "\n".join(",".join(repr(v) for v in row) for row in rows) + "\n")
    return ArtifactFile(path)


def _rgb(path: Path) -> np.ndarray:
    data = np.arange(12 * 16 * 3, dtype=np.uint8).reshape(12, 16, 3)
    tifffile.imwrite(path, data, photometric="rgb", ome=True, metadata={"axes": "YXS"}, tile=(16, 16))
    return data


class TestXeniumAlignedImage:
    """Aligned images keep declared axes and channel names and map pixels to micrometres."""

    @pytest.mark.parametrize(
        ("rows", "pixel_size"),
        [("1,0,1e308\n0,1,0\n0,0,1\n", 4.0), ("1e-12,0,0\n0,1,0\n0,0,1\n", 1e-320)],
    )
    def test_composed_transform_must_be_representable(self, tmp_path: Path, rows: str, pixel_size: float) -> None:
        path = tmp_path / "image.ome.tif"
        _rgb(path)
        alignment = _csv(tmp_path / "imagealignment.csv", rows)
        with pytest.raises(ReaderFormatError, match="finite, invertible image-to-micrometre") as caught:
            xenium_aligned_image(path, alignment, pixel_size=pixel_size)
        assert caught.value.path == alignment

    @pytest.mark.parametrize("planar", [False, True])
    def test_rgb_samples_with_alignment(self, tmp_path: Path, *, planar: bool) -> None:
        path = tmp_path / "x_he_image.ome.tif"
        data = _rgb(path)
        if planar:
            tifffile.imwrite(
                path,
                np.moveaxis(data, -1, 0),
                photometric="rgb",
                planarconfig="separate",
                ome=True,
                metadata={"axes": "SYX"},
                tile=(16, 16),
            )
        alignment = _csv(tmp_path / "x_he_imagealignment.csv", MATRIX)

        image = xenium_aligned_image(path, alignment, pixel_size=PIXEL_SIZE)

        assert image.dims == ("c", "y", "x")
        assert image.coords["c"].to_numpy().tolist() == ["r", "g", "b"]
        np.testing.assert_array_equal(image.data.compute(), np.moveaxis(data, -1, 0))
        transformation = get_transformation(image, to_coordinate_system="global")
        assert isinstance(transformation, Affine)
        # Image pixels -> Xenium pixels (M) -> micrometres (pixel size).
        np.testing.assert_allclose(
            transformation.to_affine_matrix(("x", "y"), ("x", "y")),
            np.diag([PIXEL_SIZE, PIXEL_SIZE, 1.0]) @ np.asarray(MATRIX),
            rtol=0,
            atol=0,
        )

    def test_missing_alignment_requires_confirmation(self, tmp_path: Path) -> None:
        path = tmp_path / "x.ome.tif"
        _rgb(path)

        with pytest.raises(
            ValueError, match="Provide exactly one of alignment_file, keypoints_file or already_registered"
        ):
            xenium_aligned_image(path, pixel_size=PIXEL_SIZE)

    @pytest.mark.parametrize(
        "options",
        [
            {"alignment_file": "matrix.csv", "already_registered": True},
            {"alignment_file": "matrix.csv", "keypoints_file": "keypoints.csv"},
            {"keypoints_file": "keypoints.csv", "already_registered": True},
        ],
        ids=["matrix-and-confirmed-grid", "matrix-and-keypoints", "keypoints-and-confirmed-grid"],
    )
    def test_conflicting_registration_choices(self, tmp_path: Path, options: dict[str, str | bool]) -> None:
        with pytest.raises(ValueError, match="Provide exactly one"):
            xenium_aligned_image(tmp_path / "x.ome.tif", pixel_size=PIXEL_SIZE, **options)  # pyrefly: ignore[bad-argument-type] - Distinct option combinations.

    def test_keypoint_fit_sets_the_global_transform_of_lazy_pixels(self, tmp_path: Path) -> None:
        path = tmp_path / "region_he_image.ome.tif"
        data = _rgb(path)
        landmarks = _csv(
            tmp_path / "region_keypoints.csv",
            "fixedX,fixedY,alignmentX,alignmentY\n10,20,0,0\n14,20,2,0\n10,28,0,2\n14,28,2,2\n",
        )
        _csv(tmp_path / "region_he_imagealignment.csv", MATRIX)
        tasks: list[object] = []

        with Callback(pretask=lambda *args: tasks.append(args)):
            affine = xenium_aligned_image(path, pixel_size=PIXEL_SIZE, keypoints_file=landmarks)
            similarity = xenium_aligned_image(
                path, pixel_size=PIXEL_SIZE, keypoints_file=landmarks, keypoint_model="similarity"
            )

        assert not tasks
        for image, expected in (
            (similarity, [[3, 0, 9], [0, 3, 21], [0, 0, 1]]),
            (affine, [[2, 0, 10], [0, 4, 20], [0, 0, 1]]),
        ):
            transformation = get_transformation(image, to_coordinate_system="global")
            assert isinstance(transformation, Affine)
            np.testing.assert_allclose(
                transformation.matrix, np.diag([PIXEL_SIZE, PIXEL_SIZE, 1]) @ expected, atol=1e-14, rtol=0
            )
            assert image.dims == ("c", "y", "x")
            np.testing.assert_array_equal(image.data[:, :2, :3].compute(), np.moveaxis(data[:2, :3], -1, 0))

    def test_reports_the_keypoint_artifact_on_fit_failure(self, tmp_path: Path) -> None:
        path = tmp_path / "region_he_image.ome.tif"
        _rgb(path)
        landmarks = _csv(
            tmp_path / "region_keypoints.csv",
            "fixedX,fixedY,alignmentX,alignmentY\n0,0,0,0\n2,3,1,1\n5,2,2,2\n",
        )

        with pytest.raises(ReaderFormatError, match="degenerate source keypoints") as caught:
            xenium_aligned_image(path, pixel_size=PIXEL_SIZE, keypoints_file=landmarks, keypoint_model="affine")
        assert caught.value.path == landmarks
        assert caught.value.context == ReaderErrorContext("xenium", "image alignment keypoints")

    def test_named_channels_on_the_morphology_grid(self, tmp_path: Path) -> None:
        data = np.arange(2 * 12 * 16, dtype=np.uint16).reshape(2, 12, 16)
        path = tmp_path / "x_if_image.ome.tif"
        tifffile.imwrite(path, data, ome=True, metadata={"axes": "CYX", "Channel": {"Name": ["CD20", "DAPI"]}})

        image = xenium_aligned_image(path, pixel_size=PIXEL_SIZE, already_registered=True)

        assert image.coords["c"].to_numpy().tolist() == ["CD20", "DAPI"]
        np.testing.assert_array_equal(image.data.compute(), data)
        transformation = get_transformation(image, to_coordinate_system="global")
        assert isinstance(transformation, Scale)
        np.testing.assert_array_equal(transformation.scale, [PIXEL_SIZE, PIXEL_SIZE])

    def test_three_channel_cyx_is_never_called_rgb(self, tmp_path: Path) -> None:
        # The Breast IDC H&E stores Hematoxylin/Eosin/Residual as CYX channels.
        path = tmp_path / "x_he_image.ome.tif"
        tifffile.imwrite(
            path,
            np.zeros((3, 12, 16), dtype=np.uint8),
            ome=True,
            metadata={"axes": "CYX", "Channel": {"Name": ["Hematoxylin", "Eosin", "Residual"]}},
        )

        image = xenium_aligned_image(path, pixel_size=PIXEL_SIZE, already_registered=True)

        assert image.coords["c"].to_numpy().tolist() == ["Hematoxylin", "Eosin", "Residual"]

    def test_data_axes_override_and_options(self, tmp_path: Path) -> None:
        data = np.arange(12 * 16, dtype=np.uint16).reshape(12, 16)
        path = tmp_path / "plain.tif"
        tifffile.imwrite(path, data.T)

        image = xenium_aligned_image(
            path, pixel_size=PIXEL_SIZE, already_registered=True, data_axes="xy", chunks=(1, 4, 4), scale_factors=(2,)
        )

        scale0 = image["scale0"]["image"]
        np.testing.assert_array_equal(scale0.data.compute()[0], data)
        assert scale0.data.chunksize == (1, 4, 4)
        assert scale0.coords["c"].to_numpy().tolist() == [0]

    def test_undeclared_samples_keep_their_ome_identity(self, tmp_path: Path) -> None:
        # Three MinIsBlack samples are not RGB, whatever their count.
        path = tmp_path / "x.ome.tif"
        data = np.arange(12 * 16 * 3, dtype=np.uint8).reshape(12, 16, 3)
        tifffile.imwrite(
            path, data, photometric="minisblack", planarconfig="contig", ome=True, metadata={"axes": "YXS"}
        )

        image = xenium_aligned_image(path, pixel_size=PIXEL_SIZE, already_registered=True)

        assert image.coords["c"].to_numpy().tolist() == [f"Channel:0:0:sample:{index}" for index in range(3)]
        np.testing.assert_array_equal(image.data.compute(), np.moveaxis(data, -1, 0))

    def test_samples_read_as_channels_keep_rgb_names(self, tmp_path: Path) -> None:
        data = _rgb(tmp_path / "x.ome.tif")

        image = xenium_aligned_image(
            tmp_path / "x.ome.tif", pixel_size=PIXEL_SIZE, already_registered=True, data_axes="yxc"
        )

        assert image.coords["c"].to_numpy().tolist() == ["r", "g", "b"]
        np.testing.assert_array_equal(image.data.compute(), np.moveaxis(data, -1, 0))

    def test_repeated_ome_names_fall_back_to_ids(self, tmp_path: Path) -> None:
        path = tmp_path / "x.ome.tif"
        tifffile.imwrite(
            path, np.zeros((2, 12, 16), np.uint16), ome=True, metadata={"axes": "CYX", "Channel": {"Name": ["A", "A"]}}
        )

        image = xenium_aligned_image(path, pixel_size=PIXEL_SIZE, already_registered=True)

        assert image.coords["c"].to_numpy().tolist() == ["Channel:0:0", "Channel:0:1"]

    def test_axis_reinterpreted_as_channels_gets_positions(self, tmp_path: Path) -> None:
        path = tmp_path / "x.ome.tif"
        data = np.arange(3 * 12 * 16, dtype=np.uint16).reshape(3, 12, 16)
        tifffile.imwrite(path, data, ome=True, metadata={"axes": "ZYX", "Channel": {"Name": ["DAPI"]}})

        # The single OME channel record describes neither the Z planes nor the X columns.
        planes = xenium_aligned_image(path, pixel_size=PIXEL_SIZE, already_registered=True, data_axes="cyx")
        columns = xenium_aligned_image(path, pixel_size=PIXEL_SIZE, already_registered=True, data_axes="ycx")

        assert planes.coords["c"].to_numpy().tolist() == [0, 1, 2]
        np.testing.assert_array_equal(planes.data.compute(), data)
        assert columns.coords["c"].to_numpy().tolist() == list(range(12))

    def test_declared_axes_that_cannot_become_cyx_are_malformed(self, tmp_path: Path) -> None:
        path = tmp_path / "x.ome.tif"
        tifffile.imwrite(path, np.zeros((2, 12, 16), np.uint16), ome=True, metadata={"axes": "ZYX"})

        with pytest.raises(ReaderFormatError, match="Axis 'z' has length 2") as caught:
            xenium_aligned_image(path, pixel_size=PIXEL_SIZE, already_registered=True)

        assert caught.value.context == ReaderErrorContext("xenium", "aligned image")
        assert caught.value.path == path
        assert type(caught.value.__cause__) is ValueError

    def test_scale_factors_must_fit_the_image(self, tmp_path: Path) -> None:
        _rgb(tmp_path / "x.ome.tif")

        with pytest.raises(ValueError, match=r"exceed the spatial extent of the post-Xenium image \(12 x 16 pixels\)"):
            xenium_aligned_image(
                tmp_path / "x.ome.tif", pixel_size=PIXEL_SIZE, already_registered=True, scale_factors=(4, 4)
            )

    @pytest.mark.parametrize(
        ("options", "error", "match"),
        [
            ({"pixel_size": "0.2"}, TypeError, "number of micrometres"),
            ({"pixel_size": True}, TypeError, "number of micrometres"),
            ({"pixel_size": 0.0}, ValueError, "finite positive"),
            ({"pixel_size": float("nan")}, ValueError, "finite positive"),
            ({"pixel_size": 0.2, "already_registered": 1}, TypeError, "already_registered must be a boolean"),
            ({"pixel_size": 0.2, "keypoint_model": 1}, TypeError, "keypoint_model must be a string"),
            (
                {"pixel_size": 0.2, "keypoint_model": "auto"},
                ValueError,
                "keypoint_model must be 'similarity', 'affine' or None",
            ),
            (
                {"pixel_size": 0.2, "alignment_file": "matrix.csv", "keypoint_model": "affine"},
                ValueError,
                "requires keypoints_file",
            ),
            (
                {"pixel_size": 0.2, "data_axes": ("y", "x", "s")},
                TypeError,
                "string such as 'CYX', or None; found tuple",
            ),
            ({"pixel_size": 0.2, "data_axes": "y x"}, ValueError, "distinct single-letter"),
            ({"pixel_size": 0.2, "data_axes": "yXy"}, ValueError, "distinct single-letter"),
            # Samples beside channels, or no X, fail before the image is read.
            ({"pixel_size": 0.2, "data_axes": "cyxs"}, ValueError, r"S \(samples\) counting as C"),
            ({"pixel_size": 0.2, "data_axes": "cys"}, ValueError, "including X and Y"),
            ({"pixel_size": 0.2, "scale_factors": [1]}, ValueError, "at least 2"),
        ],
    )
    def test_rejects_invalid_options(
        self, tmp_path: Path, options: dict[str, object], error: type[Exception], match: str
    ) -> None:
        _rgb(tmp_path / "x.ome.tif")

        with pytest.raises(error, match=match):
            xenium_aligned_image(tmp_path / "x.ome.tif", **options)  # pyrefly: ignore[bad-argument-type] - Invalid runtime inputs.

    def test_wrong_axes_and_missing_files(self, tmp_path: Path) -> None:
        _rgb(tmp_path / "x.ome.tif")

        with pytest.raises(ValueError, match="rank 2 does not match array rank 3") as caught:
            xenium_aligned_image(tmp_path / "x.ome.tif", pixel_size=PIXEL_SIZE, already_registered=True, data_axes="yx")
        assert type(caught.value) is ValueError
        context = ReaderErrorContext("xenium", "aligned image")
        assert caught.value.__notes__ == [f"While handling {context.describe(path=tmp_path / 'x.ome.tif')}."]
        with pytest.raises(FileNotFoundError):
            xenium_aligned_image(tmp_path / "missing.ome.tif", pixel_size=PIXEL_SIZE, already_registered=True)
        with pytest.raises(FileNotFoundError):
            xenium_aligned_image(tmp_path / "x.ome.tif", tmp_path / "missing.csv", pixel_size=PIXEL_SIZE)
        with pytest.raises(FileNotFoundError, match=r"missing_keypoints\.csv"):
            xenium_aligned_image(
                tmp_path / "x.ome.tif", pixel_size=PIXEL_SIZE, keypoints_file=tmp_path / "missing_keypoints.csv"
            )
