"""Lazy CosMx FOV rasters with unchanged pixels and evidenced pixel-convention frames."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import imagecodecs
import numpy as np
import pytest
import tifffile
from dask.callbacks import Callback
from spatialdata.transformations import BaseTransformation, get_transformation
from xarray import DataArray, DataTree

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.cosmx._layout import FovFile
from spatialdata_io.readers.cosmx._rasters import read_image, read_labels
from spatialdata_io.readers.cosmx._transforms import Placement

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from spatialdata_io.readers._utils.image.options import RasterOptions

_DEFAULT = make_raster_options()
_PLACEMENT = Placement(1, 1, 1000.0, 5000.5)
_AXES = ("x", "y")
_THREE = [0, 1, 2]
_FOUR = [0, 1, 2, 3]


def _frames(element: DataArray | DataTree) -> dict[str, BaseTransformation]:
    frames = get_transformation(element, get_all=True)
    assert isinstance(frames, dict)
    return frames


def _matrix(transform: BaseTransformation) -> np.ndarray:
    return transform.to_affine_matrix(input_axes=_AXES, output_axes=_AXES)


class TestReadImage:
    """Encoded and TIFF images keep source pixels; frames carry the reflection."""

    @pytest.mark.parametrize("channels", [3, 4])
    def test_rgb_tiff_samples_are_channels(self, tmp_path: Path, channels: int) -> None:
        pixels = np.arange(4 * 5 * channels, dtype=np.uint8).reshape(4, 5, channels)
        path = tmp_path / "C_F002.tif"
        tifffile.imwrite(path, pixels, photometric="rgb")
        element, grid = read_image(
            FovFile(2, ArtifactFile(path), "tiff", "fov_2_composite_image"), placement=_PLACEMENT, options=_DEFAULT
        )
        assert grid == (4, 5)
        assert element.dims == ("c", "y", "x")
        assert element.coords["c"].to_numpy().tolist() == list("rgba"[:channels])
        np.testing.assert_array_equal(element.data.compute(), np.moveaxis(pixels, -1, 0))

    def test_ome_names_preserve_physical_channel_order(self, tmp_path: Path) -> None:
        path = tmp_path / "named_F2.ome.tif"
        pixels = np.arange(40, dtype=np.uint16).reshape(2, 4, 5)
        tifffile.imwrite(
            path,
            pixels,
            photometric="minisblack",
            ome=True,
            metadata={"axes": "CYX", "Channel": {"Name": ["DAPI", "CD3"]}},
        )
        element, _ = read_image(
            FovFile(2, ArtifactFile(path), "tiff", "fov_2_composite_image"), placement=_PLACEMENT, options=_DEFAULT
        )
        assert element.coords["c"].to_numpy().tolist() == ["DAPI", "CD3"]
        np.testing.assert_array_equal(element.data.compute(), pixels)

    def test_png_color_composite(self, tmp_path: Path) -> None:
        pixels = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
        (tmp_path / "C_F002.png").write_bytes(imagecodecs.png_encode(pixels))
        tasks: list[object] = []
        with Callback(posttask=lambda *args: tasks.append(args)):
            element, grid = read_image(
                FovFile(2, ArtifactFile(tmp_path / "C_F002.png"), "png", "fov_2_composite_image"),
                placement=_PLACEMENT,
                options=_DEFAULT,
            )
        assert not tasks
        assert grid == (4, 5)
        assert element.dims == ("c", "y", "x")
        assert element.coords["c"].to_numpy().tolist() == ["r", "g", "b"]
        assert element.data.chunks == ((1, 1, 1), (4,), (5,))
        np.testing.assert_array_equal(element.data.compute(), np.moveaxis(pixels, -1, 0))
        frames = _frames(element)
        assert set(frames) == {"fov_2_pixels", "global_pixels"}
        np.testing.assert_array_equal(_matrix(frames["fov_2_pixels"]), [[1, 0, -0.5], [0, -1, 4.5], [0, 0, 1]])
        np.testing.assert_array_equal(_matrix(frames["global_pixels"]), [[1, 0, 999.5], [0, -1, 5005.0], [0, 0, 1]])

    def test_calibration_replaces_the_pixel_frame_with_global_micrometres(self, tmp_path: Path) -> None:
        tifffile.imwrite(tmp_path / "C_F002.tif", np.ones((4, 5), np.uint16))
        element, _ = read_image(
            FovFile(2, ArtifactFile(tmp_path / "C_F002.tif"), "tiff", "fov_2_composite_image"),
            placement=_PLACEMENT,
            options=_DEFAULT,
            pixel_size_um=0.5,
        )
        frames = _frames(element)
        assert set(frames) == {"fov_2_pixels", "global"}
        np.testing.assert_array_equal(_matrix(frames["global"]), [[0.5, 0, 499.75], [0, -0.5, 2502.5], [0, 0, 1]])

    @pytest.mark.parametrize(
        ("name", "pixels", "writer", "expected"),
        [
            ("rgb.tif", np.zeros((4, 5, 3), np.uint16), partial(tifffile.imwrite, photometric="rgb"), ["r", "g", "b"]),
            (
                "rgba.tif",
                np.zeros((4, 5, 4), np.uint8),
                partial(tifffile.imwrite, photometric="rgb", extrasamples=[2]),
                list("rgba"),
            ),
            (
                "unspecified.tif",
                np.zeros((4, 5, 4), np.uint8),
                partial(tifffile.imwrite, photometric="rgb", extrasamples=[0]),
                _FOUR,
            ),
            (
                "samples.tif",
                np.zeros((4, 5, 3), np.uint8),
                partial(tifffile.imwrite, photometric="minisblack", planarconfig="contig"),
                _THREE,
            ),
            (
                "channels.tif",
                np.zeros((3, 4, 5), np.uint8),
                partial(tifffile.imwrite, photometric="minisblack", metadata={"axes": "CYX"}),
                _THREE,
            ),
            ("gray_alpha.png", np.zeros((4, 5, 2), np.uint8), None, [0, 1]),
            ("rgba.png", np.zeros((4, 5, 4), np.uint8), None, list("rgba")),
        ],
    )
    def test_rgb_names_only_for_declared_colour_samples(
        self,
        tmp_path: Path,
        name: str,
        pixels: np.ndarray,
        writer: Callable[[Path, np.ndarray], tuple[int, int] | None] | None,
        expected: list[object],
    ) -> None:
        path = tmp_path / name
        if writer is None:
            path.write_bytes(imagecodecs.png_encode(pixels))
        else:
            writer(path, pixels)
        element, _ = read_image(
            FovFile(1, ArtifactFile(path), "png" if writer is None else "tiff", "fov_1_composite_image"),
            placement=_PLACEMENT,
            options=_DEFAULT,
        )
        assert element.dims == ("c", "y", "x")
        assert element.coords["c"].to_numpy().tolist() == expected

    def test_jpeg_and_grayscale_tiff(self, tmp_path: Path) -> None:
        (tmp_path / "C_F001.jpg").write_bytes(imagecodecs.jpeg8_encode(np.zeros((4, 5, 3), np.uint8)))
        jpeg, _ = read_image(
            FovFile(1, ArtifactFile(tmp_path / "C_F001.jpg"), "jpeg", "fov_1_composite_image"),
            placement=_PLACEMENT,
            options=_DEFAULT,
        )
        assert jpeg.shape == (3, 4, 5)
        tifffile.imwrite(tmp_path / "C_F001.tif", np.ones((4, 5), np.uint16))
        tiff, _ = read_image(
            FovFile(1, ArtifactFile(tmp_path / "C_F001.tif"), "tiff", "fov_1_composite_image"),
            placement=_PLACEMENT,
            options=_DEFAULT,
        )
        assert tiff.shape == (1, 4, 5)
        assert tiff.coords["c"].to_numpy().tolist() == [0]

    def test_pyramid(self, tmp_path: Path) -> None:
        tifffile.imwrite(tmp_path / "C_F001.tif", np.ones((8, 8), np.uint8))
        element, _ = read_image(
            FovFile(1, ArtifactFile(tmp_path / "C_F001.tif"), "tiff", "fov_1_composite_image"),
            placement=_PLACEMENT,
            options=make_raster_options((2,), 4),
        )
        assert isinstance(element, DataTree)
        with pytest.raises(ValueError, match="exceed"):
            read_image(
                FovFile(1, ArtifactFile(tmp_path / "C_F001.tif"), "tiff", "fov_1_composite_image"),
                placement=_PLACEMENT,
                options=make_raster_options((16,)),
            )

    def test_multiple_series_and_corrupt_files(self, tmp_path: Path) -> None:
        with tifffile.TiffWriter(tmp_path / "C_F001.tif") as writer:
            writer.write(np.ones((4, 5), np.uint8), metadata={"axes": "YX"})
            writer.write(np.ones((3, 3), np.uint8), metadata={"axes": "YX"})
        with pytest.raises(ReaderFormatError, match="2 TIFF series") as caught:
            read_image(
                FovFile(1, ArtifactFile(tmp_path / "C_F001.tif"), "tiff", "fov_1_composite_image"),
                placement=_PLACEMENT,
                options=_DEFAULT,
            )
        assert caught.value.context == ReaderErrorContext("cosmx", "composite images")
        (tmp_path / "C_F002.jpg").write_bytes(b"not a jpeg")
        with pytest.raises(ValueError, match=r"JPEG|SOI") as error:
            read_image(
                FovFile(2, ArtifactFile(tmp_path / "C_F002.jpg"), "jpeg", "fov_2_composite_image"),
                placement=_PLACEMENT,
                options=_DEFAULT,
            )
        assert any("artifact 'composite images'" in note for note in getattr(error.value, "__notes__", []))

    def test_unnamed_extra_axis_fails(self, tmp_path: Path) -> None:
        tifffile.imwrite(tmp_path / "C_F001.tif", np.ones((2, 2, 4, 5), np.uint8), metadata={"axes": "ZCYX"})
        with pytest.raises(ReaderFormatError, match="singleton"):
            read_image(
                FovFile(1, ArtifactFile(tmp_path / "C_F001.tif"), "tiff", "fov_1_composite_image"),
                placement=_PLACEMENT,
                options=_DEFAULT,
            )


class TestReadLabels:
    """Labels are integer YX arrays on their image grid with the same frames."""

    def test_grid_dtype_frames(self, tmp_path: Path) -> None:
        values = np.arange(20, dtype=np.uint16).reshape(4, 5)
        tifffile.imwrite(tmp_path / "L_F002.tif", values)
        element, dtype = read_labels(
            FovFile(2, ArtifactFile(tmp_path / "L_F002.tif"), "tiff", "fov_2_cell_labels"),
            grid=(4, 5),
            placement=_PLACEMENT,
            options=make_raster_options((), chunks=(1, 2, 3)),
        )
        assert dtype == np.dtype(np.uint16)
        assert element.data.chunks == ((2, 2), (3, 2))
        np.testing.assert_array_equal(element.data.compute(), values)
        np.testing.assert_array_equal(
            _matrix(_frames(element)["fov_2_pixels"]), [[1, 0, -0.5], [0, -1, 4.5], [0, 0, 1]]
        )

    def test_default_single_scale_keeps_64_bit_labels(self, tmp_path: Path) -> None:
        values = np.array([[0, 2**40], [7, 0]], dtype=np.uint64)
        tifffile.imwrite(tmp_path / "L_F001.tif", values)
        element, dtype = read_labels(
            FovFile(1, ArtifactFile(tmp_path / "L_F001.tif"), "tiff", "fov_1_cell_labels"),
            grid=(2, 2),
            placement=_PLACEMENT,
            options=_DEFAULT,
        )
        assert isinstance(element, DataArray)
        assert dtype == np.dtype(np.uint64)
        assert element.data.chunks == ((2,), (2,))
        np.testing.assert_array_equal(element.data.compute(), values)

    @pytest.mark.parametrize(
        ("dtype", "grid", "options", "match"),
        [
            (np.uint16, (4, 6), _DEFAULT, "FOV image grid"),
            (np.float32, None, _DEFAULT, "integer labels"),
            (np.uint64, None, make_raster_options((2,)), "<=32-bit"),
        ],
    )
    def test_rejects(
        self, tmp_path: Path, dtype: type[np.number], grid: tuple[int, int] | None, options: RasterOptions, match: str
    ) -> None:
        tifffile.imwrite(tmp_path / "L_F001.tif", np.ones((4, 5), dtype))
        with pytest.raises(ValueError, match=match) as caught:
            read_labels(
                FovFile(1, ArtifactFile(tmp_path / "L_F001.tif"), "tiff", "fov_1_cell_labels"),
                grid=grid,
                placement=_PLACEMENT,
                options=options,
            )
        if isinstance(caught.value, ReaderFormatError):
            assert caught.value.context == ReaderErrorContext("cosmx", "cell labels")

    def test_multiplane_labels_are_ambiguous(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "stack.tif")
        tifffile.imwrite(path, np.ones((2, 4, 5), np.uint16), photometric="minisblack", metadata={"axes": "ZYX"})
        with pytest.raises(ReaderFormatError, match="singleton"):
            read_labels(
                FovFile(1, path, "tiff", "fov_1_cell_labels"), grid=None, placement=_PLACEMENT, options=_DEFAULT
            )
