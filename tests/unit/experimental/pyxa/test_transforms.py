"""Verify native segmentation calibration independently for each axis."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from spatialdata_io.experimental.pyxa._transforms import SegmentationCalibration, calibrate
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

if TYPE_CHECKING:
    from pathlib import Path


class TestCalibrate:
    def test_signed_anisotropic_scales_and_unobserved_axis(self, tmp_path: Path) -> None:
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
        assert calibrate(frame, ArtifactFile(tmp_path / "cells")) == SegmentationCalibration(0.25, 2.0, None)
        frame["Z_pixels"], frame["Z_um"] = 2.0, 3.0
        assert calibrate(frame, ArtifactFile(tmp_path / "cells")).z is None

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
    def test_rejects_offset_or_unphysical_scale(self, tmp_path: Path, px: list[float], um: list[float]) -> None:
        data = pd.DataFrame({"X_pixels": px, "X_um": um})
        with pytest.raises(ReaderFormatError, match="positive through-origin X"):
            calibrate(data, ArtifactFile(tmp_path / "cells"))

    def test_checks_a_late_centroid(self, tmp_path: Path) -> None:
        pixels = np.arange(65_540, dtype=np.float64)
        observed = pixels * 0.1
        observed[-2] += 1e-8
        with pytest.raises(ReaderFormatError, match="inconsistent paired") as error:
            calibrate(
                pd.DataFrame({"X_pixels": pixels, "X_um": observed}),
                ArtifactFile(tmp_path / "cells"),
                context=ReaderErrorContext("pyxa", "cell metadata", "v12"),
            )
        assert error.value.context.artifact == "cell metadata"
        assert error.value.context.detected_version == "v12"
