"""Verify the native segmentation grid against paired Pyxa centroid coordinates.

Each row of ``cell_metadata_v<N>.csv`` reports a centroid in segmentation pixels
and in micrometres. Fit one positive through-origin scale per axis from the
pair with the largest absolute pixel coordinate. Check every pair in bounded
blocks, allowing eight float64 epsilons relative to the larger magnitude of
the prediction, observation or one micrometre. This tolerance applies to the
full-precision v1 exports.

A constant axis cannot establish an independently verifiable scale.
Contradictory pairs fail even on a constant axis. Shape vertices stay in
native XY with a transform to ``global`` only when both scales are available.
A source plane ``k`` covers ``[k, k+1)`` native Z and its centre is
``(k + 0.5) * scale_z`` micrometres. The mosaic grid has separate NGFF calibration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from spatialdata_io.experimental.pyxa._schemas import METADATA_CONTEXT
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError

if TYPE_CHECKING:
    import pandas as pd

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile


_CALIBRATION_ROWS = 65_536


@dataclass(frozen=True, slots=True)
class SegmentationCalibration:
    """Verified micrometres per segmentation pixel on each independently observable axis."""

    x: float | None
    y: float | None
    z: float | None


def calibrate(
    metadata: pd.DataFrame, path: ArtifactFile, *, context: ReaderErrorContext = METADATA_CONTEXT
) -> SegmentationCalibration:
    """Check all paired centroids against one positive through-origin scale on each axis."""

    def axis_scale(axis: str) -> float | None:
        """Fit from the largest absolute pixel coordinate and verify every paired centroid."""
        pixels = metadata[f"{axis}_pixels"].to_numpy(dtype=np.float64)
        observed = metadata[f"{axis}_um"].to_numpy(dtype=np.float64)
        low, high = int(pixels.argmin()), int(pixels.argmax())
        anchor = low if -pixels[low] > pixels[high] else high
        denominator = pixels[anchor]

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            scale = observed[anchor] / denominator if denominator else 1.0
            valid = np.isfinite(scale) and scale > 0
            for start in range(0, len(pixels), _CALIBRATION_ROWS):
                stop = start + _CALIBRATION_ROWS
                actual = observed[start:stop]
                predicted = scale * pixels[start:stop]
                tolerance = 8 * np.finfo(np.float64).eps * np.maximum(1, np.maximum(np.abs(actual), np.abs(predicted)))
                if not valid or not np.isfinite(predicted).all() or np.any(np.abs(predicted - actual) > tolerance):
                    raise ReaderFormatError(
                        context=context,
                        path=path,
                        expected=f"a positive through-origin {axis} pixel to micrometre scale",
                        found="inconsistent paired centroid coordinates",
                    )

        return None if pixels[low] == pixels[high] else float(scale)

    return SegmentationCalibration(axis_scale("X"), axis_scale("Y"), axis_scale("Z"))
