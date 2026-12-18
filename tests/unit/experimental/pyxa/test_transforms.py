"""Verify native segmentation calibration independently for each axis."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_equal

from spatialdata_io.experimental.pyxa._transforms import MosaicGrid, SegmentationCalibration, calibrate, sampling_grid
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.image.zarr import ZarrArraySource
from spatialdata_io.readers._utils.paths.artifacts import ArtifactDirectory, DatasetRoot

if TYPE_CHECKING:
    from pathlib import Path


class TestCalibrate:
    def test_signed_anisotropic_scales_and_unobserved_axis(self) -> None:
        frame = pd.DataFrame(
            {
                "X_pixels": [-2.0, 4.0],
                "Y_pixels": [4.0, 1.0],
                "Z_pixels": [0.0, 0.0],
                "X_um": [-0.5, 1.0],
                "Y_um": [8.0, 2.0],
                "Z_um": [0.0, 0.0],
            }
        )
        assert calibrate(frame) == SegmentationCalibration(0.25, 2.0, None)
        frame["Z_pixels"], frame["Z_um"] = 2.0, 3.0
        assert calibrate(frame).z is None

    @pytest.mark.parametrize(
        ("px", "um"),
        [
            ([0.0, 0.0], [1.0, 1.0]),
            ([1.0, 1.0], [2.0, 3.0]),
            ([1.0, 2.0], [0.0, 0.0]),
            ([1.0, 2.0], [2.0, 3.0]),
            ([1.0, 2.0], [-1.0, -2.0]),
            ([1e-310, 2e-310], [2.0, 4.0]),
        ],
    )
    def test_rejects_offset_or_unphysical_scale(self, px: list[float], um: list[float]) -> None:
        data = pd.DataFrame({"X_pixels": px, "X_um": um})
        with pytest.raises(ReaderFormatError, match="positive through-origin X"):
            calibrate(data)

    def test_checks_a_late_centroid(self) -> None:
        pixels = np.arange(65_540, dtype=np.float64)
        observed = pixels * 0.1
        observed[-2] += 1e-8
        with pytest.raises(ReaderFormatError, match="inconsistent paired"):
            calibrate(
                pd.DataFrame({"X_pixels": pixels, "X_um": observed}),
            )


class TestSamplingGrid:
    @pytest.fixture
    def array(self, tmp_path: Path) -> ZarrArraySource:
        return ZarrArraySource(
            store=DatasetRoot(ArtifactDirectory(tmp_path), "strict"),
            key="level",
            zarr_format=3,
            shape=(1, 1, 4, 2, 2),
            chunks=(1, 1, 2, 2, 2),
            dtype=np.dtype("uint8"),
        )

    def test_native_centres_use_absolute_indices_independently_per_axis(self, array: ZarrArraySource) -> None:
        mosaic = MosaicGrid(array, spacing=(0.5, 1, 2), origin=(-0.5, -2, 1))
        grid = sampling_grid(mosaic, (1.0, 0.5, 1.0))
        assert_array_equal(grid.centres(0, 0, 4), [-0.5, 0, 0.5, 1])
        assert_array_equal(np.floor(grid.centres(0, 0, 4)), [-1, 0, 0, 1])
        assert_array_equal(grid.extent(1), [-4, -2])
        assert_array_equal(grid.centres(2, 1, 2), [3])

    @pytest.mark.parametrize(
        ("calibration", "z_origin", "message"),
        [
            (SegmentationCalibration(None, 1.0, 1.0), 0.0, "incomplete centroid calibration"),
            (SegmentationCalibration(1.0, None, 1.0), 0.0, "incomplete centroid calibration"),
            (SegmentationCalibration(1.0, 1.0, None), 0.0, "incomplete centroid calibration"),
            (SegmentationCalibration(1.0, 1.0, 1.0), float(2**63), "outside the native coordinate range"),
            (SegmentationCalibration(1.0, 1.0, 1.0), float(-(2**64)), "outside the native coordinate range"),
            (SegmentationCalibration(1.0, 1.0, 1e-308), 10.0, "outside the native coordinate range"),
        ],
    )
    def test_unrepresentable_grid_is_rejected(
        self,
        array: ZarrArraySource,
        calibration: SegmentationCalibration,
        z_origin: float,
        message: str,
    ) -> None:
        mosaic = MosaicGrid(array, spacing=(1, 1, 1), origin=(z_origin, 0, 0))
        with pytest.raises(ReaderFormatError, match=message):
            sampling_grid(mosaic, calibration.zyx_scale())

    @pytest.mark.parametrize("axis", ["x", "y"])
    def test_scaled_xy_extents_must_be_finite(self, array: ZarrArraySource, axis: str) -> None:
        calibration = SegmentationCalibration(1e-308 if axis == "x" else 1.0, 1e-308 if axis == "y" else 1.0, 1.0)
        mosaic = MosaicGrid(array, spacing=(1, 1, 1), origin=(0, 10, 10))

        with pytest.raises(ReaderFormatError, match="outside the native coordinate range"):
            sampling_grid(mosaic, calibration.zyx_scale())
