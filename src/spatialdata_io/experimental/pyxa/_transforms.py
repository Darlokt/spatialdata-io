"""Verify the native segmentation grid against paired Pyxa centroid coordinates.

Each row of ``cell_metadata_v<N>.csv`` reports a centroid in segmentation pixels
and in micrometres. Fit one positive through-origin scale per axis from the
pair with the largest absolute pixel coordinate. Check every pair in bounded
blocks, allowing eight float64 epsilons relative to the larger magnitude of
the prediction, observation or one micrometre. This tolerance applies to the
full-precision v1 exports.

A constant axis cannot establish an independently verifiable scale.
Labels require verified scales on all three axes to locate voxel centres.
Contradictory pairs fail even on a constant axis. Shape vertices stay in
native XY with a transform to ``global`` only when both scales are available.
A source plane ``k`` covers ``[k, k+1)`` native Z and its centre is
``(k + 0.5) * scale_z`` micrometres. The mosaic grid has separate NGFF calibration.

References
----------
https://huggingface.co/datasets/Stellaromics/demo/blob/4f1fae7db120a0f8f98fa4173832740e3213e148/scripts/make_xsmall.py
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from spatialdata.transformations import Identity, Scale, Sequence, Translation

from spatialdata_io.experimental.pyxa._schemas import METADATA_CONTEXT
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError

if TYPE_CHECKING:
    import pandas as pd
    from numpy.typing import NDArray
    from spatialdata.transformations import BaseTransformation

    from spatialdata_io.experimental.pyxa._schemas import BoundarySource
    from spatialdata_io.readers._utils.image.zarr import ZarrArraySource
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile


_CALIBRATION_ROWS = 65_536
_AXES = ("z", "y", "x")


@dataclass(frozen=True, slots=True)
class MosaicGrid:
    """Native ZYX grid in micrometres, with channel names for a selected image."""

    array: ZarrArraySource
    spacing: tuple[float, float, float]
    origin: tuple[float, float, float]
    channels: tuple[str, ...] = ()

    @property
    def shape(self) -> tuple[int, int, int]:
        """Return the ZYX extents used by label sampling."""
        return self.array.shape[2], self.array.shape[3], self.array.shape[4]

    def transformation(self) -> Sequence:
        """Map SpatialData half-integer voxel centres into global micrometres."""
        offset = np.asarray(self.origin) - 0.5 * np.asarray(self.spacing)
        return Sequence([Scale(list(self.spacing), axes=_AXES), Translation(offset, axes=_AXES)])


@dataclass(frozen=True, slots=True)
class SegmentationCalibration:
    """Verified micrometres per segmentation pixel on each independently observable axis."""

    x: float | None
    y: float | None
    z: float | None

    def xy_transformations(self) -> dict[str, BaseTransformation]:
        """Register native XY globally only when both segmentation scales are known."""
        if self.x is None or self.y is None:
            return {"segmentation_pixels": Identity()}
        return {"global": Scale([self.x, self.y], axes=("x", "y"))}


def calibrate(
    metadata: pd.DataFrame, path: ArtifactFile, *, context: ReaderErrorContext = METADATA_CONTEXT
) -> SegmentationCalibration:
    """Check all paired centroids against one positive through-origin scale on each axis.

    Check every coordinate pair, including constant axes where a scale
    cannot be independently established. Return ``None`` for each such axis.
    A contradictory pair raises even if the caller only wants XY shapes.
    """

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


@dataclass(frozen=True, slots=True)
class SamplingGrid:
    """ZYX metadata needed to compute selected native sample positions."""

    shape: tuple[int, int, int]
    spacing: tuple[float, float, float]
    origin: tuple[float, float, float]
    scale: tuple[float, float, float]

    def centres(self, axis: int, start: int, stop: int) -> NDArray[np.float64]:
        """Return one window of mosaic centres expressed in source coordinates."""
        return self.native(axis, np.arange(start, stop, dtype=np.int64))

    def extent(self, axis: int) -> NDArray[np.float64]:
        """Return the first and last native centre without allocating the whole axis."""
        return self.native(axis, np.array([0, self.shape[axis] - 1], dtype=np.int64))

    def native(self, axis: int, indices: NDArray[np.int64]) -> NDArray[np.float64]:
        """Convert zero-based mosaic sample indices to native segmentation coordinates."""
        return (self.origin[axis] + self.spacing[axis] * indices.astype(np.float64)) / self.scale[axis]


def sampling_grid(grid: MosaicGrid, calibration: SegmentationCalibration, source: BoundarySource) -> SamplingGrid:
    """Require three calibrated axes, finite XY and Z slab indices within the int64 range."""
    if calibration.z is None or calibration.y is None or calibration.x is None:
        raise ReaderFormatError(
            context=source.context,
            path=source.path,
            found="incomplete centroid calibration",
            expected="verified positive segmentation scales along X, Y, and Z",
        )

    result = SamplingGrid(grid.shape, grid.spacing, grid.origin, (calibration.z, calibration.y, calibration.x))
    with np.errstate(over="ignore", invalid="ignore"):
        z, y, x = (result.extent(axis) for axis in range(3))

    if any(not np.isfinite(axis).all() for axis in (z, y, x)) or z[0] < -(2**63) or z[-1] >= 2**63:
        raise ReaderFormatError(
            context=source.context,
            path=source.path,
            found="mosaic centres outside the native coordinate range",
            expected="finite segmentation XY and signed int64 source slabs",
        )
    return result
