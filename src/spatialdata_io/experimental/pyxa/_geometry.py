"""Read native Pyxa cell slices and derive their XY footprints.

Each row in ``segmentation_geometries_v<N>.parquet`` identifies one cell and
signed ``ZIndex``. Its WKB encodes a Polygon or MultiPolygon in segmentation
pixels with explicit null CRS. A plane can contain holes and disconnected
components. ``cell_boundaries`` keeps the source row index and annotations.
A verified XY scale registers the vertices in global micrometres. A verified
Z scale supplies the physical plane centre in ``Z_um``.

Planes of a cell may occur in different batches or row groups. A footprint
groups all its slices by literal cell ID and unions them in native XY. Pair
adjacent slices in source order, retrying in sequential order if GEOS fails
on an intermediate overlay. If touching boundaries produce a collection,
retain every areal component and its holes in the projected footprint.
Footprints follow the cells' first occurrence in the segmentation.
Large footprint requests that omit plane shapes use a temporary SQLite
store to group WKB without retaining all source polygons in memory.

Invalidity is evaluated in the native geometry. ``drop`` excludes every
plane of the affected cell from the requested segmentation products.
``keep`` retains the source planes. A failed footprint union raises
with the cell and plane indices. These policies never filter expression.

When labels are requested, the same decoded batches feed the tile builder.
The scan checks cell/plane uniqueness across row groups, including unsampled
planes. Any invalid slice requires dropping its whole cell or failing the label
request before the reader returns.

References
----------
https://geoparquet.org/releases/v1.1.0/
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from spatialdata.models import ShapesModel

from spatialdata_io.experimental.pyxa import _footprints
from spatialdata_io.experimental.pyxa._schemas import (
    boundary_columns,
    geometry_types,
    validate_boundary_batch,
)
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.geometry.policy import invalid_geometry_mask, raise_invalid_geometries

if TYPE_CHECKING:
    import sqlite3

    from numpy.typing import NDArray

    from spatialdata_io.experimental.pyxa._label_tiles import LabelTileBuilder
    from spatialdata_io.experimental.pyxa._layout import SegmentationSource
    from spatialdata_io.experimental.pyxa._transforms import SegmentationCalibration
    from spatialdata_io.readers._utils.geometry.policy import InvalidGeometryPolicy

_BATCH_ROWS = 8192
_PARQUET_BUFFER_BYTES = 256 * 1024
_PLANE_DIMENSIONS = 2
_INVALID_ID_EXAMPLES = 10


@dataclass(frozen=True, slots=True)
class _BoundaryBatch:
    """One validated native batch with owner codes in metadata order."""

    codes: NDArray[np.intp]
    planes: NDArray[np.int64]
    wkb: NDArray[np.object_]
    geometry: NDArray[np.object_]
    invalid_codes: NDArray[np.intp]
    record: pa.RecordBatch


def _decode_boundary_batch(
    batch: pa.RecordBatch, cell_ids: pd.Index, allowed: tuple[shapely.GeometryType, ...], *, classify_topology: bool
) -> _BoundaryBatch:
    """Require known owners and finite, nonempty 2D polygons before any topology filtering."""
    validate_boundary_batch(batch)
    identifiers = pd.Index(batch.column("cell_id").to_pandas(types_mapper=pd.ArrowDtype))
    codes = cell_ids.get_indexer(identifiers)
    if (codes < 0).any():
        message = (
            f"Expected literal cell IDs present in the cell metadata. "
            f"Found unknown segmentation cell ID {identifiers[int(codes.argmin())]!r}."
        )
        raise ReaderFormatError(message)

    wkb = batch.column("geometry").to_numpy(zero_copy_only=False)
    expected = "finite, nonempty 2D Polygon or MultiPolygon WKB"
    try:
        geometry = shapely.from_wkb(wkb)
    except (TypeError, shapely.errors.GEOSException) as error:
        message = f"Expected {expected}. Found malformed WKB."
        raise ReaderFormatError(message) from error
    if not (
        np.isin(shapely.get_type_id(geometry), allowed).all()
        and not shapely.is_empty(geometry).any()
        and (shapely.get_coordinate_dimension(geometry) == _PLANE_DIMENSIONS).all()
        and np.isfinite(shapely.get_coordinates(geometry)).all()
    ):
        message = (
            f"Expected {expected} matching GeoParquet geometry_types {[kind.name for kind in allowed]}. "
            "Found unsupported polygonal WKB."
        )
        raise ReaderFormatError(message)

    invalid_codes = codes[invalid_geometry_mask(geometry)] if classify_topology else np.empty(0, dtype=np.intp)
    return _BoundaryBatch(codes, batch.column("ZIndex").to_numpy(), wkb, geometry, invalid_codes, batch)


def _check_plane_pairs(
    order: NDArray[np.intp],
    codes: NDArray[np.intp],
    planes: NDArray[np.int64],
    cell_ids: pd.Index,
) -> None:
    """Check sorted cell-plane pairs without materializing another region-size index."""
    for start in range(1, len(order), _BATCH_ROWS):
        stop = min(start + _BATCH_ROWS, len(order))
        previous, current = order[start - 1 : stop - 1], order[start:stop]
        duplicate = (codes[previous] == codes[current]) & (planes[previous] == planes[current])
        if duplicate.any():
            row = current[int(duplicate.argmax())]
            raise _duplicate_plane(cell_ids[codes[row]], int(planes[row]))


def _duplicate_plane(cell_id: str, plane: int) -> ReaderFormatError:
    """Identify a repeated source key before whole-cell exclusions."""
    message = (
        f"Expected at most one source geometry for a cell on a plane. "
        f"Found duplicate (cell_id, ZIndex) pair ({cell_id!r}, {plane})."
    )
    return ReaderFormatError(message)


def _plane_frame(
    annotations: list[pa.RecordBatch],
    geometry: NDArray[np.object_],
    retained: NDArray[np.bool_],
    calibration: SegmentationCalibration,
) -> gpd.GeoDataFrame:
    """Pair retained native polygons with their annotations and calibrated plane centres."""
    frame = pa.Table.from_batches(annotations).to_pandas(types_mapper=pd.ArrowDtype, ignore_metadata=True)
    if not retained.all():
        frame = frame.loc[retained]
        geometry = geometry[retained]

    if calibration.z is not None:
        with np.errstate(over="ignore"):
            z_um = (frame["ZIndex"].to_numpy(dtype=np.float64) + 0.5) * calibration.z
        if not np.isfinite(z_um).all():
            message = "Expected finite Z_um. Found overflowed Z plane centres."
            raise ReaderFormatError(message)
        frame["Z_um"] = pd.Series(z_um, index=frame.index, dtype=pd.ArrowDtype(pa.float64()))

    return gpd.GeoDataFrame(frame, geometry=geometry)


@dataclass(slots=True)
class _Planes:
    """Keys for global pair validation and optional eager plane data.

    Parallel arrays retain metadata row positions and signed plane
    indices in Parquet order. Only requested shapes need decoded geometry.
    A footprint alone does not need the per-plane annotation batches.
    """

    codes: NDArray[np.intp]
    slabs: NDArray[np.int64]
    geometry: NDArray[np.object_] | None
    annotations: list[pa.RecordBatch] | None
    offset: int = 0

    def append(self, batch: _BoundaryBatch) -> None:
        """Preserve source ordinals across row groups and Arrow batches."""
        stop = self.offset + len(batch.codes)
        self.codes[self.offset : stop] = batch.codes
        self.slabs[self.offset : stop] = batch.planes
        if self.geometry is not None:
            self.geometry[self.offset : stop] = batch.geometry
        if self.annotations is not None:
            self.annotations.append(batch.record.drop_columns(["geometry"]))
        self.offset = stop


def _shapes(
    data: _Planes | sqlite3.Connection,
    cell_ids: pd.Index,
    excluded: NDArray[np.bool_],
    calibration: SegmentationCalibration,
    *,
    footprints: bool,
) -> dict[str, gpd.GeoDataFrame]:
    """Check all cell-plane pairs before filtering, then project retained shapes in source order."""
    shapes: dict[str, gpd.GeoDataFrame] = {}
    transforms = calibration.xy_transformations()
    if isinstance(data, _Planes):
        order = np.lexsort((data.slabs, data.codes))
        _check_plane_pairs(order, data.codes, data.slabs, cell_ids)
        if data.geometry is None:
            return shapes

        retained = ~excluded[data.codes]
        if not retained.any():
            raise _footprints.no_retained_planes()
        if data.annotations is not None:
            frame = _plane_frame(data.annotations, data.geometry, retained, calibration)
            shapes["cell_boundaries"] = ShapesModel.parse(frame, transformations=transforms)
        if not footprints:
            return shapes
        groups = _footprints.memory_groups(order[retained[order]], data.codes, data.slabs, data.geometry)
    else:
        if duplicate := _footprints.index_planes(data):
            code, slab = duplicate
            raise _duplicate_plane(cell_ids[code], slab)
        groups = _footprints.staged_groups(data, excluded)

    shapes["cell_footprints"] = ShapesModel.parse(_footprints.footprints(groups, cell_ids), transformations=transforms)
    return shapes


def read_segmentation(
    source: SegmentationSource,
    *,
    cell_ids: pd.Index,
    calibration: SegmentationCalibration,
    policy: InvalidGeometryPolicy,
    label_tiles: LabelTileBuilder | None = None,
) -> tuple[dict[str, gpd.GeoDataFrame], NDArray[np.bool_]]:
    """Apply whole-cell exclusions across requested plane shapes, footprints and labels.

    Scan the requested columns once. Every row must have a known cell
    and a unique plane within that cell, even outside the sampling grid.
    Labels require valid polygons. With ``drop``, return a mask in metadata
    order so a late invalid slice also excludes earlier label candidates.

    The Parquet file can close after the scan. A temporary grouping store
    for large footprints must stay open until the last cell union finishes.
    """
    classify_topology = policy != "keep" or label_tiles is not None
    require_valid_labels = label_tiles is not None and policy != "drop"
    excluded = np.zeros(len(cell_ids), dtype=bool)

    with ExitStack() as scratch:
        with pq.ParquetFile(source.path, pre_buffer=False, buffer_size=_PARQUET_BUFFER_BYTES) as parquet:
            schema = parquet.schema_arrow
            columns = boundary_columns(schema, include_annotations=source.planes)
            allowed = geometry_types(schema)
            rows = parquet.metadata.num_rows
            if source.footprints and not source.planes and _footprints.needs_staging(rows, source.path):
                data = scratch.enter_context(_footprints.stage_planes())
            else:
                data = _Planes(
                    np.empty(rows, dtype=np.intp),
                    np.empty(rows, dtype=np.int64),
                    np.empty(rows, dtype=object) if source.planes or source.footprints else None,
                    [] if source.planes else None,
                )

            for record in parquet.iter_batches(batch_size=_BATCH_ROWS, columns=list(columns), use_threads=False):
                batch = _decode_boundary_batch(record, cell_ids, allowed, classify_topology=classify_topology)
                excluded[batch.invalid_codes] = True
                if require_valid_labels and len(batch.invalid_codes):
                    examples = cell_ids.take(batch.invalid_codes[:_INVALID_ID_EXAMPLES]).tolist()
                    message = (
                        f"Expected valid source polygons or invalid_geometries='drop' to remove affected cells. "
                        f"Found {len(batch.invalid_codes)} invalid geometries, e.g. {examples!r}."
                    )
                    raise ReaderFormatError(message)

                if label_tiles is not None:
                    label_tiles.add(batch.codes, batch.planes, batch.geometry, record.column("geometry"), excluded)

                if isinstance(data, _Planes):
                    data.append(batch)
                else:
                    _footprints.stage_batch(data, batch.codes, batch.planes, batch.wkb)

        if policy == "raise":
            raise_invalid_geometries(excluded, cell_ids)
        return _shapes(data, cell_ids, excluded, calibration, footprints=source.footprints), excluded
