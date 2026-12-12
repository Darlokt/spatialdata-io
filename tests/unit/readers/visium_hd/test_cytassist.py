"""Lazy image placement, selection and bounded exact CytAssist sampling."""

from __future__ import annotations

import pickle
from typing import TYPE_CHECKING

import dask.array as da
import numpy as np
import pytest
import tifffile
from dask.callbacks import Callback
from scipy.ndimage import map_coordinates

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.image.cyx import normalize_cyx_image
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.image.tiff import read as tiff_dask
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.visium_hd._cytassist import _warp_grid, _warp_tile, warp_cytassist
from spatialdata_io.readers.visium_hd._transforms import SlideFrame, apply_projective
from tests.integration.readers.visium_hd._fixtures import VERSION

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


_CONTEXT = ReaderErrorContext("visium_hd", "test image", VERSION)


def _identity_frame() -> SlideFrame:
    return SlideFrame(np.eye(3), np.eye(3), np.eye(3), 0.03, 0.01)


class TestWarpGrid:
    """The regular output grid covers the complete finite projective footprint."""

    def test_horizon(self) -> None:
        matrix = np.eye(3)
        matrix[2] = [1, 0, -5]
        with pytest.raises(ReaderFormatError, match="horizon"):
            _warp_grid((10, 10), matrix, context=_CONTEXT)

    def test_unrepresentable_size(self) -> None:
        with pytest.raises(ReaderFormatError, match="output dimensions"):
            _warp_grid((100, 100), np.diag([1e20, 1e-20, 1]), context=_CONTEXT)

    def test_rounding_preserves_fractional_extent(self) -> None:
        shape, _, _ = _warp_grid((16, 16), np.diag([1.00001, 1.0, 1.0]), context=_CONTEXT)
        assert shape == (16, 17)


class TestWarpTile:
    """Distinguish source-edge roundoff from samples outside the image."""

    def test_outside_pixel_centres_remain_background(self) -> None:
        source = np.ones((1, 3, 3), dtype=np.uint8)
        transform = np.eye(3)
        transform[:2, 2] = [-1e-8, 1e-8]
        result = _warp_tile(source, transform, (0, 3, 0, 3), (0, 0), (3, 3))
        np.testing.assert_array_equal(result[0], [[0, 1, 1], [0, 1, 1], [0, 0, 0]])


class TestWarpCytassist:
    """Each tile exactly matches whole-array SciPy sampling without eager decoding."""

    @pytest.mark.parametrize(("pitch", "shift"), [(0.6, 0.0), (1.01, 300.27)])
    def test_scaled_camera_preserves_outer_pixels(self, pitch: float, shift: float) -> None:
        image = da.ones((1, 48, 48), chunks=(1, 16, 16), dtype=np.uint8)
        transform = np.array([[pitch, 0, shift], [0, pitch, shift], [0, 0, 1]])
        for size in (8, 48):
            warped, _ = warp_cytassist(
                image, _identity_frame(), transform, make_raster_options(chunks=(1, size, size)), context=_CONTEXT
            )
            assert warped.shape == (1, 48, 48)
            np.testing.assert_array_equal(warped.compute(), np.ones((1, 48, 48), dtype=np.uint8))

    def test_rejects_excessive_tile_count_before_graph_construction(self) -> None:
        with pytest.raises(ReaderFormatError, match="CytAssist tiles"):
            warp_cytassist(
                da.ones((1, 32, 32)),
                _identity_frame(),
                np.diag([1e-8, 1.0, 1.0]),
                make_raster_options(chunks=1),
                context=_CONTEXT,
            )

    @pytest.mark.parametrize("chunks", [(1024, 1024), (32, 32), (16, 16), (1, 16), (16, 1)])
    def test_inverse_horizon_matches_whole_interpolation(self, chunks: tuple[int, int]) -> None:
        source = np.ones((32, 32), dtype=np.float64)
        angle = np.pi / 6
        reference = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0.1, 0.1, 1]])
        spot_to_grid = np.array([[2, 0, 1], [0, 2, 1], [0, 0, 1]])
        pixels = da.from_array(source[None, :, :], chunks=(1, 8, 8))
        tasks: list[object] = []
        with Callback(pretask=lambda key, _dsk, _state: tasks.append(key)):
            warped, output = warp_cytassist(
                pixels,
                _identity_frame(),
                np.linalg.solve(reference, spot_to_grid),
                make_raster_options(chunks=(1, *chunks)),
                context=_CONTEXT,
            )
        assert tasks == []
        assert warped.shape == (1, 57, 90)

        row, col = np.indices((57, 90), dtype=np.float64)
        homogeneous = np.stack((col + 0.5, row + 0.5, np.ones_like(row)), axis=-1)
        mapped = homogeneous @ (np.linalg.inv(reference) @ output).T
        coordinates = mapped[..., :2] / mapped[..., 2, None] - 0.5
        truth = map_coordinates(
            source, coordinates[..., ::-1].transpose(2, 0, 1), order=1, mode="constant", cval=0, prefilter=False
        )
        assert np.count_nonzero(truth) == 2_109
        actual = warped.compute()
        np.testing.assert_array_equal(actual[0] > 0, truth > 0)
        np.testing.assert_allclose(actual[0], truth, rtol=0, atol=2 * np.finfo(np.float64).eps)
        if chunks != (1024, 1024):
            default, _ = warp_cytassist(
                pixels,
                _identity_frame(),
                np.linalg.solve(reference, spot_to_grid),
                make_raster_options(),
                context=_CONTEXT,
            )
            np.testing.assert_array_equal(actual, default.compute())

    def test_tile_outside_footprint_reads_no_source_pixels(self) -> None:
        angle = np.pi / 4
        reference = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        spot_to_grid = np.array([[2, 0, 1], [0, 2, 1], [0, 0, 1]])
        pixels = da.ones((1, 32, 32), chunks=(1, 8, 8))
        warped, _ = warp_cytassist(
            pixels,
            _identity_frame(),
            np.linalg.solve(reference, spot_to_grid),
            make_raster_options(chunks=(1, 8, 8)),
            context=_CONTEXT,
        )

        tasks: list[object] = []
        with Callback(pretask=lambda key, _dsk, _state: tasks.append(key)):
            actual = warped[:, :8, :8].compute(optimize_graph=False, scheduler="synchronous")
        np.testing.assert_array_equal(actual, np.zeros((1, 8, 8)))
        assert all("ones_like" not in str(key) for key in tasks)

    def test_single_pixel_tiles_sample_exact_centres(self) -> None:
        source = np.arange(12, dtype=np.uint16).reshape(1, 3, 4)
        spot_to_grid = np.array([[2, 0, 1], [0, 2, 1], [0, 0, 1]], dtype=np.float64)
        warped, _ = warp_cytassist(
            da.from_array(source, chunks=(1, 2, 2)),
            _identity_frame(),
            spot_to_grid,
            make_raster_options(chunks=(1, 1, 1)),
            context=_CONTEXT,
        )

        np.testing.assert_array_equal(warped.compute(), source)

    @pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
    def test_projective_matches_scipy(self, dtype: type[np.uint8 | np.uint16 | np.float32]) -> None:
        source = (np.arange(2 * 71 * 83).reshape(2, 71, 83) % 251).astype(dtype)
        h = np.array([[1.8, 0.3, 5], [-0.2, -1.9, 140], [0.0008, -0.0006, 1]])
        pixels, matrix = warp_cytassist(
            da.from_array(source, chunks=(1, 16, 16)),
            _identity_frame(),
            h,
            make_raster_options(chunks=(1, 16, 16)),
            context=_CONTEXT,
        )
        output_to_source = h @ np.linalg.inv(np.array([[2, 0, 1], [0, 2, 1], [0, 0, 1]], dtype=float)) @ matrix
        yy, xx = np.indices((int(pixels.shape[1]), int(pixels.shape[2])), dtype=float)
        coordinates = (
            apply_projective(output_to_source, np.column_stack((xx.ravel() + 0.5, yy.ravel() + 0.5)), context=_CONTEXT)
            - 0.5
        )
        coordinates = np.stack((coordinates[:, 1], coordinates[:, 0])).reshape(2, *pixels.shape[1:])
        expected = np.stack(
            [
                map_coordinates(channel, coordinates, order=1, mode="constant", cval=0, prefilter=False)
                for channel in source
            ]
        )
        actual = pixels.compute(scheduler="synchronous")
        assert actual.dtype == source.dtype
        np.testing.assert_array_equal(actual, expected)
        restored = pickle.loads(pickle.dumps(pixels))  # noqa: S301, RUF100 - Test-owned lazy graph.
        np.testing.assert_array_equal(restored[:, :3, :4].compute(), expected[:, :3, :4])

    def test_physical_affine_ramp_at_pixel_centers(self) -> None:
        # Independent intensity oracle: the continuous field is f(gx,gy)=gx+3*gy.
        # Bilinear interpolation of an affine field must reproduce that field
        # at output pixel centres, regardless of rotation, translation or scale.
        yy, xx = np.indices((71, 83), dtype=float)
        global_x = 2 * (yy + 0.5) + 5
        global_y = -2 * (xx + 0.5) + 170
        intensity = global_x + 3 * global_y
        # Quarter-turn and dyadic scales make every expected intensity exact,
        # independently avoiding floating-point comparison tolerances.
        registration = np.array([[0, -1, 84.5], [1, 0, -2], [0, 0, 1]], dtype=float)
        pixels, output_matrix = warp_cytassist(
            da.from_array(intensity[None], chunks=(1, 16, 16)),
            _identity_frame(),
            registration,
            make_raster_options(chunks=(1, 16, 16)),
            context=_CONTEXT,
        )
        out_rows, out_cols = np.indices((int(pixels.shape[1]), int(pixels.shape[2])), dtype=float)
        gx = output_matrix[0, 0] * (out_cols + 0.5) + output_matrix[0, 2]
        gy = output_matrix[1, 1] * (out_rows + 0.5) + output_matrix[1, 2]
        source_x = (170 - gy) / 2
        source_y = (gx - 5) / 2
        interior = (source_x > 1) & (source_x < 82) & (source_y > 1) & (source_y < 70)
        actual = pixels.compute(scheduler="synchronous")[0]
        np.testing.assert_array_equal(actual[interior], (gx + 3 * gy)[interior])

    def test_tiled_tiff_partial_read(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = ArtifactFile(tmp_path / "cytassist.tiff")
        source = np.arange(256 * 256, dtype=np.uint16).reshape(256, 256)
        tifffile.imwrite(path, source, tile=(16, 16), compression="deflate")
        spy = mocker.spy(tiff_dask, "_read_tiff_selection")
        raster, _ = normalize_cyx_image(
            read_tiff(select_level(inspect_tiff(path, context=_CONTEXT), 0, 0, context=_CONTEXT), context=_CONTEXT),
            None,
            context=_CONTEXT,
        )
        # This registration makes CytAssist pixels equal global micrometres.
        h = np.array([[2, 0, 1], [0, 2, 1], [0, 0, 1]], dtype=float)
        warped, _ = warp_cytassist(
            raster, _identity_frame(), h, make_raster_options(chunks=(1, 16, 16)), context=_CONTEXT
        )
        spy.assert_not_called()
        np.testing.assert_array_equal(
            warped[:, 33:35, 33:35].compute(scheduler="synchronous"), source[None, 33:35, 33:35]
        )
        assert spy.call_count < 9
        for call in spy.call_args_list:
            selection = call.args[1]
            assert all(part.stop - part.start <= 16 for part in selection)
