"""Exact FOV placement, pixel-convention transforms and frame names for CosMx exports.

CosMx local coordinates are pixel indices with a reversed vertical axis: the
pixel at row ``r`` and column ``c`` of an ``H``-row FOV raster has local
coordinates ``(c, H - r)``. This was measured on the 2021 Lung5_Rep2 release
and on an AtoMx mouse-brain export, from label-pixel centroids against cell
metadata and from polygon extremes against label pixels. SpatialData places
pixel centres at ``(c + 0.5, r + 0.5)``, so the raster-to-local map is::

    [[1, 0, -0.5], [0, -1, H + 0.5], [0, 0, 1]]

Each FOV's local-to-global relation is a translation per axis, possibly with a
reversed axis: ``global = sign * local + offset``. Exports differ in the sign
of the y axis, so the sign and offset are derived from every metadata cell and
accepted only when one offset lies within all of their printed rounding
intervals. No affine is fitted and no tolerance is chosen. A pixel FOV
position (``fov_positions_file``) is the printed origin of a positive axis: it
must agree with the cell evidence and is preserved when feasible. Positions
alone can place an empty FOV only when both global axes are positive.

Coordinate systems, all in pixels except ``global``::

    fov_<n>_pixels  FOV n's local pixel frame, for example "fov_2_pixels"
    global_pixels   the export's global pixel frame (without pixel_size_um)
    global          global micrometres: global pixels times pixel_size_um

``global`` always means micrometres, so an uncalibrated export has no
``global`` frame.

References
----------
https://www.brukerspatialbiology.com/wp-content/uploads/2023/09/SMI-ReadMe-BETA_humanBrainRelease.html
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
import pyarrow.csv as pacsv
from spatialdata.transformations import Affine

from spatialdata_io.readers._utils.csv.header import csv_errors
from spatialdata_io.readers._utils.csv.streams import open_csv_stream
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers.cosmx._schemas import (
    POSITIONS,
    placement_values,
    require_positive,
    schema_error,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy.typing as npt

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.cosmx._layout import CosmxLayout, ProjectedCsv

type Sign = Literal[1, -1]

GLOBAL = "global"
GLOBAL_PIXELS = "global_pixels"

_AXES = ("x", "y")
# Float64 decoding error of each correctly rounded value, in units of its magnitude.
_DECODING_ULPS = 2 * np.finfo(np.float64).eps


@dataclass(frozen=True, slots=True)
class AxisSamples:
    """Borrow one axis of owned cell coordinates, alongside its printed rounding bounds."""

    local: npt.NDArray[np.float64]
    global_: npt.NDArray[np.float64]
    local_half: npt.NDArray[np.float64]
    global_half: npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class FovPosition:
    """Hold one pixel FOV position and the rounding bound of its printed values."""

    x: float
    y: float
    x_half: float
    y_half: float


@dataclass(frozen=True, slots=True)
class Placement:
    """Map one FOV's local coordinates to global pixels by sign and offset per axis."""

    sign_x: Sign
    sign_y: Sign
    offset_x: float
    offset_y: float

    def local_to_global(self) -> Affine:
        """Return the exact local-to-global affine."""
        matrix = [[self.sign_x, 0, self.offset_x], [0, self.sign_y, self.offset_y], [0, 0, 1]]
        return Affine(np.asarray(matrix, dtype=np.float64), input_axes=_AXES, output_axes=_AXES)

    def global_to_local(self) -> Affine:
        """Return the exact inverse, used to show global points in a FOV frame."""
        matrix = [
            [self.sign_x, 0, -self.sign_x * self.offset_x],
            [0, self.sign_y, -self.sign_y * self.offset_y],
            [0, 0, 1],
        ]
        return Affine(np.asarray(matrix, dtype=np.float64), input_axes=_AXES, output_axes=_AXES)


def fov_frame(fov: int) -> str:
    """Return the name of one FOV's local pixel coordinate system."""
    return f"fov_{fov}_pixels"


def global_frame(pixel_size_um: float | None) -> str:
    """Return the global coordinate system: micrometres when calibrated, else pixels."""
    return GLOBAL_PIXELS if pixel_size_um is None else GLOBAL


def raster_to_local(height: int) -> Affine:
    """Map SpatialData pixel-center coordinates ``(c + 0.5, r + 0.5)`` to ``(c, H - r)``."""
    matrix = [[1, 0, -0.5], [0, -1, height + 0.5], [0, 0, 1]]
    return Affine(np.asarray(matrix, dtype=np.float64), input_axes=_AXES, output_axes=_AXES)


def group_fov_rows(fovs: pd.Index) -> tuple[npt.NDArray[np.intp], dict[int, npt.NDArray[np.intp]]]:
    """Group rows by exact uint64 FOV in numeric FOV order and source row order."""
    codes, ordered_fovs = fovs.factorize(sort=True)
    rows = np.argsort(codes, kind="stable")
    boundaries = np.flatnonzero(np.diff(codes[rows])) + 1
    return codes, {int(fov): group for fov, group in zip(ordered_fovs, np.split(rows, boundaries), strict=True)}


def _intervals(samples: AxisSamples, rows: npt.NDArray[np.intp], path: ArtifactFile) -> dict[Sign, tuple[float, float]]:
    """Return the offset interval consistent with every selected cell, for each sign.

    Each centre pair contributes its printed uncertainty in both frames.
    Omit a sign if any bound is nonfinite or if the intervals have no
    common offset. The caller decides which signs work across FOVs.
    """
    local, global_ = samples.local[rows], samples.global_[rows]

    # A subnormal round-off allowance may underflow; printed bounds still apply.
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        rounding_tolerance = (
            samples.local_half[rows]
            + samples.global_half[rows]
            + _DECODING_ULPS * np.maximum(np.abs(local), np.abs(global_))
        )
    if not np.isfinite(rounding_tolerance).all():
        raise _error(path, found="nonfinite printed-coordinate tolerance", expected="finite offset intervals")

    feasible: dict[Sign, tuple[float, float]] = {}
    for sign in (1, -1):
        with np.errstate(over="ignore", invalid="ignore"):
            offsets = global_ - sign * local
            lower, upper = offsets - rounding_tolerance, offsets + rounding_tolerance
        # An unrepresentable sign candidate cannot establish a finite placement.
        # The other sign may still have a valid, finite intersection.
        if not (np.isfinite(lower).all() and np.isfinite(upper).all()):
            continue
        low, high = float(lower.max()), float(upper.min())
        if low <= high:
            feasible[sign] = (low, high)
    return feasible


def _error(path: ArtifactFile, *, found: str, expected: str) -> ReaderFormatError:
    """Describe a placement contract violation with the metadata artifact."""
    return ReaderFormatError(
        context=ReaderErrorContext("cosmx", "FOV placement"), path=path, found=found, expected=expected
    )


def _dataset_sign(candidates: dict[int, dict[Sign, tuple[float, float]]], axis: str, path: ArtifactFile) -> Sign:
    """Require one sign shared by every FOV whose cells determine it."""
    determined = {next(iter(feasible)) for feasible in candidates.values() if len(feasible) == 1}
    if len(determined) != 1:
        raise _error(
            path,
            found=f"{axis} local-to-global signs {sorted(determined)}",
            expected="one sign determined by cells with distinct local coordinates",
        )
    return determined.pop()


def _midpoint(low: float, high: float) -> float:
    """Choose a midpoint without overflowing or halving same-sign subnormal endpoints."""
    return low + (high - low) / 2 if low >= 0 or high <= 0 else (low + high) / 2


def _position_offset(
    value: float, half: float, interval: tuple[float, float] | None, name: str, path: ArtifactFile
) -> float:
    """Intersect a finite printed origin interval with the optional cell evidence.

    Preserve the printed origin when it is a feasible offset. If only
    part of its rounding interval is feasible, take the midpoint of the
    overlap in pixels. Disjoint intervals indicate conflicting evidence.
    """
    low, high = value - half, value + half
    if not np.isfinite([low, high]).all():
        raise _error(path, found=f"{name} nonfinite pixel-position interval", expected="finite offset intervals")
    if interval is None:
        return value

    low, high = max(interval[0], low), min(interval[1], high)
    if low > high:
        raise _error(
            path,
            found=f"{name} position {value} outside cell-derived {interval}",
            expected="FOV positions consistent with every cell",
        )
    return value if low <= value <= high else _midpoint(low, high)


def solve_placements(  # noqa: PLR0913 - Both paths identify conflicting placement evidence.
    fov_rows: Mapping[int, npt.NDArray[np.intp]],
    samples: tuple[AxisSamples, AxisSamples],
    *,
    required: frozenset[int],
    positions: Mapping[int, FovPosition],
    path: ArtifactFile,
    position_path: ArtifactFile | None = None,
) -> dict[int, Placement]:
    """Derive every required FOV's placement from all of its cells, cross-checked by positions.

    Cell centres constrain an interval of offsets for each possible axis
    sign. The sign is shared across the acquisition, while each FOV has
    its own offsets. An ambiguous FOV can inherit an established sign.
    Conflicting or wholly undetermined signs fail.

    Pixel origins constrain positive axes only. Include position-only
    FOVs when both axes are positive so that unassigned transcripts can
    still be shown in their local frames.
    """
    candidates: tuple[dict[int, dict[Sign, tuple[float, float]]], dict[int, dict[Sign, tuple[float, float]]]] = ({}, {})
    for fov, rows in fov_rows.items():
        for axis, axis_samples in enumerate(samples):
            feasible = _intervals(axis_samples, rows, path)
            if not feasible:
                raise _error(
                    path,
                    found=f"FOV {fov} {_AXES[axis]} coordinates inconsistent with any translation",
                    expected="finite global = ±local + offset within the printed precision of every cell",
                )
            candidates[axis][fov] = feasible

    signs = (_dataset_sign(candidates[0], "x", path), _dataset_sign(candidates[1], "y", path))
    placements: dict[int, Placement] = {}

    position_fovs = positions.keys() if signs == (1, 1) else ()
    for fov in sorted(set(required).union(fov_rows, position_fovs)):
        position = positions.get(fov)
        offsets: list[float] = []
        for axis, sign in enumerate(signs):
            interval = candidates[axis].get(fov, {}).get(sign)
            if position is not None and sign == 1:
                value, half = (position.x, position.x_half) if axis == 0 else (position.y, position.y_half)
                name = f"FOV {fov} {_AXES[axis]}" + (f" in {position_path}" if position_path else "")
                offset = _position_offset(value, half, interval, name, path)
            elif interval is not None:
                offset = _midpoint(*interval)
            else:
                raise _error(
                    path,
                    found=f"FOV {fov} without cells or a pixel position",
                    expected="a placement for every FOV with rasters",
                )
            offsets.append(offset)

        placements[fov] = Placement(signs[0], signs[1], offsets[0], offsets[1])
    return placements


def read_fov_positions(source: ProjectedCsv) -> dict[int, FovPosition]:
    """Read projected pixel positions; stage-only exports provide no pixel cross-check."""
    path = source.path
    context = ReaderErrorContext("cosmx", POSITIONS)
    types = source.types
    fov_name, x_name, y_name = types.names
    with (
        open_csv_stream(path, context=context, compressed=source.compressed) as stream,
        csv_errors(context=context, path=path),
    ):
        records = pacsv.read_csv(
            stream,
            parse_options=pacsv.ParseOptions(newlines_in_values=True),
            convert_options=pacsv.ConvertOptions(
                column_types=types, include_columns=types.names, null_values=[], strings_can_be_null=False
            ),
        )

    require_positive(records[fov_name], path, POSITIONS, fov_name)
    fovs = pd.Index(pd.arrays.ArrowExtensionArray(records[fov_name]))
    if not fovs.is_unique:
        raise schema_error(path, POSITIONS, found="repeated FOV positions", expected="one position per FOV")

    x, x_half = placement_values(records[x_name], path, POSITIONS, x_name)
    y, y_half = placement_values(records[y_name], path, POSITIONS, y_name)
    return {
        int(fov): FovPosition(float(x[i]), float(y[i]), float(x_half[i]), float(y_half[i]))
        for i, fov in enumerate(fovs)
    }


def place_fovs(
    layout: CosmxLayout, fov_rows: Mapping[int, npt.NDArray[np.intp]], samples: tuple[AxisSamples, AxisSamples]
) -> dict[int, Placement]:
    """Skip table-only placement and require two positive axes for any requested raster."""
    source = layout.fov_positions
    positions = {} if source is None else read_fov_positions(source)
    label_files = () if layout.labels is None else layout.labels.files
    raster_fovs = frozenset(item.fov for item in (*layout.images, *label_files))
    if not raster_fovs and (layout.source is None or layout.source.transcripts is None):
        return {}

    placements = solve_placements(
        fov_rows,
        samples,
        required=raster_fovs,
        positions=positions,
        path=layout.metadata.path,
        position_path=None if source is None else source.path,
    )

    if raster_fovs and any((p.sign_x, p.sign_y) != (1, 1) for p in placements.values()):
        raise ReaderFormatError(
            context=ReaderErrorContext("cosmx", "FOV rasters"),
            path=layout.metadata.path,
            found="rasters in an export whose global axes are reversed relative to local axes",
            expected="rasters only in exports with the evidenced local and global orientation",
        )
    return placements
