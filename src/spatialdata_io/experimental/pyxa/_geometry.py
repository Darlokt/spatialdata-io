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

import re
import reprlib
from contextlib import ExitStack, contextmanager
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
    BoundarySource,
    boundary_columns,
    validate_boundary_batch,
)
from spatialdata_io.readers._utils.errors import ReaderFormatError, add_reader_context
from spatialdata_io.readers._utils.geometry.policy import invalid_geometry_mask, raise_invalid_geometries
from spatialdata_io.readers._utils.metadata.json import parse_json_object

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator

    from numpy.typing import NDArray

    from spatialdata_io.experimental.pyxa._label_tiles import LabelTileBuilder
    from spatialdata_io.experimental.pyxa._transforms import SegmentationCalibration
    from spatialdata_io.readers._utils.geometry.policy import InvalidGeometryPolicy

_BATCH_ROWS = 8192
_PARQUET_BUFFER_BYTES = 256 * 1024
_PLANE_DIMENSIONS = 2
_INVALID_ID_EXAMPLES = 10
_MAX_GEO_METADATA_BYTES = 1 << 20
_ANNOTATIONS = ("cell_id", "ZIndex", "Border", "FOV", "ROI")
# GeoParquet 1.x guarantees forward compatibility for recognized encodings.
_GEOPARQUET_VERSION = re.compile(r"1\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)")


@dataclass(frozen=True, slots=True)
class BoundaryBatch:
    """One validated native batch with owner codes in metadata order."""

    codes: NDArray[np.intp]
    planes: NDArray[np.int64]
    wkb: NDArray[np.object_]
    geometry: NDArray[np.object_]
    invalid_codes: NDArray[np.intp]
    record: pa.RecordBatch


def _validate_geoparquet(schema: pa.Schema, source: BoundarySource) -> None:
    """Require the explicit planar, CRS-free WKB profile.

    Native segmentation pixels have no geographic reference. Require
    an explicit null CRS because an omitted GeoParquet CRS can imply
    geographic coordinates.
    """
    data = (schema.metadata or {}).get(b"geo", b"")
    expected = "GeoParquet 1.x metadata declaring primary WKB geometry with planar edges and null CRS"
    if not data or len(data) > _MAX_GEO_METADATA_BYTES:
        raise ReaderFormatError(
            context=source.context, path=source.path, expected=expected, found="missing or oversized geo metadata"
        )
    try:
        decoded = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ReaderFormatError(
            context=source.context, path=source.path, expected=expected, found="geo metadata outside UTF-8"
        ) from error

    metadata = parse_json_object(decoded, context=source.context, path=source.path)
    columns = metadata.get("columns")
    geometry = columns.get("geometry") if isinstance(columns, dict) else None
    fields = geometry if isinstance(geometry, dict) else {}
    version = metadata.get("version")
    primary = metadata.get("primary_column")
    encoding = fields.get("encoding")
    edges = fields.get("edges", "planar")
    crs = fields.get("crs", "missing")

    if not (
        isinstance(version, str)
        and _GEOPARQUET_VERSION.fullmatch(version)
        and primary == "geometry"
        and encoding == "WKB"
        and edges == "planar"
        and crs is None
    ):
        raise ReaderFormatError(
            context=source.context,
            path=source.path,
            expected=expected,
            found=(
                f"unsupported GeoParquet metadata with version {reprlib.repr(version)}, "
                f"primary column {reprlib.repr(primary)}, encoding {reprlib.repr(encoding)}, "
                f"edges {reprlib.repr(edges)} and CRS {reprlib.repr(crs)}"
            ),
        )


@contextmanager
def open_boundary_batches(
    artifact: BoundarySource, *, include_annotations: bool
) -> Generator[tuple[int, Iterator[pa.RecordBatch]]]:
    """Open projected source batches within the Parquet owner."""
    try:
        with pq.ParquetFile(artifact.path, pre_buffer=False, buffer_size=_PARQUET_BUFFER_BYTES) as source:
            schema = source.schema_arrow
            columns = boundary_columns(schema, artifact, include_annotations=include_annotations)
            _validate_geoparquet(schema, artifact)
            yield (
                source.metadata.num_rows,
                source.iter_batches(batch_size=_BATCH_ROWS, columns=list(columns), use_threads=False),
            )
    except (OSError, pa.ArrowException) as error:
        add_reader_context(error, context=artifact.context, path=artifact.path)
        raise


def decode_boundary_batch(
    batch: pa.RecordBatch, cell_ids: pd.Index, source: BoundarySource, *, classify_topology: bool
) -> BoundaryBatch:
    """Require known owners and finite, nonempty 2D polygons before any topology filtering."""
    validate_boundary_batch(batch, source)
    identifiers = pd.Index(batch.column("cell_id").to_pandas(types_mapper=pd.ArrowDtype))
    codes = cell_ids.get_indexer(identifiers)
    if (codes < 0).any():
        raise ReaderFormatError(
            context=source.context,
            path=source.path,
            found=f"unknown segmentation cell ID {identifiers[int(codes.argmin())]!r}",
            expected="literal cell IDs present in the cell metadata",
        )

    wkb = batch.column("geometry").to_numpy(zero_copy_only=False)
    expected = "finite, nonempty 2D Polygon or MultiPolygon WKB"
    try:
        geometry = shapely.from_wkb(wkb)
    except (TypeError, shapely.errors.GEOSException) as error:
        raise ReaderFormatError(
            context=source.context, path=source.path, found="malformed WKB", expected=expected
        ) from error
    types = shapely.get_type_id(geometry)
    if not (
        ((types == shapely.GeometryType.POLYGON) | (types == shapely.GeometryType.MULTIPOLYGON)).all()
        and not shapely.is_empty(geometry).any()
        and (shapely.get_coordinate_dimension(geometry) == _PLANE_DIMENSIONS).all()
        and np.isfinite(shapely.get_coordinates(geometry)).all()
    ):
        raise ReaderFormatError(
            context=source.context, path=source.path, found="unsupported polygonal WKB", expected=expected
        )

    invalid_codes = codes[invalid_geometry_mask(geometry)] if classify_topology else np.empty(0, dtype=np.intp)
    return BoundaryBatch(codes, batch.column("ZIndex").to_numpy(), wkb, geometry, invalid_codes, batch)


def _check_plane_pairs(
    order: NDArray[np.intp],
    codes: NDArray[np.intp],
    planes: NDArray[np.int64],
    cell_ids: pd.Index,
    source: BoundarySource,
) -> None:
    """Check sorted cell-plane pairs without materializing another region-size index."""
    for start in range(1, len(order), _BATCH_ROWS):
        stop = min(start + _BATCH_ROWS, len(order))
        previous, current = order[start - 1 : stop - 1], order[start:stop]
        duplicate = (codes[previous] == codes[current]) & (planes[previous] == planes[current])
        if duplicate.any():
            row = current[int(duplicate.argmax())]
            raise _duplicate_plane(cell_ids[codes[row]], int(planes[row]), source)


def _duplicate_plane(cell_id: str, plane: int, source: BoundarySource) -> ReaderFormatError:
    """Identify a repeated source key before whole-cell exclusions."""
    return ReaderFormatError(
        context=source.context,
        path=source.path,
        found=f"duplicate (cell_id, ZIndex) pair ({cell_id!r}, {plane})",
        expected="at most one source geometry for a cell on a plane",
    )


def _plane_frame(
    annotations: list[pa.RecordBatch],
    geometry: NDArray[np.object_],
    retained: NDArray[np.bool_],
    calibration: SegmentationCalibration,
    source: BoundarySource,
) -> gpd.GeoDataFrame:
    """Pair retained native polygons with their annotations and calibrated plane centres."""
    frame = pa.Table.from_batches(annotations).to_pandas(types_mapper=pd.ArrowDtype, ignore_metadata=True)
    if not retained.all():
        frame = frame.loc[retained]

    if calibration.z is not None:
        with np.errstate(over="ignore"):
            z_um = (frame["ZIndex"].to_numpy(dtype=np.float64) + 0.5) * calibration.z
        if not np.isfinite(z_um).all():
            raise ReaderFormatError(
                context=source.context, path=source.path, found="overflowed Z plane centres", expected="finite Z_um"
            )
        frame["Z_um"] = pd.Series(z_um, index=frame.index, dtype=pd.ArrowDtype(pa.float64()))

    return gpd.GeoDataFrame(frame, geometry=geometry if len(frame) == len(geometry) else geometry[retained])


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
    annotations: list[pa.RecordBatch]
    offset: int = 0

    def append(self, batch: BoundaryBatch, *, planes: bool) -> None:
        """Preserve source ordinals across row groups and Arrow batches."""
        stop = self.offset + len(batch.codes)
        self.codes[self.offset : stop] = batch.codes
        self.slabs[self.offset : stop] = batch.planes
        if self.geometry is not None:
            self.geometry[self.offset : stop] = batch.geometry
        if planes:
            self.annotations.append(batch.record.select(_ANNOTATIONS))
        self.offset = stop


def _memory_shapes(  # noqa: PLR0913 - validate keys even when neither shape is requested.
    data: _Planes,
    cell_ids: pd.Index,
    source: BoundarySource,
    excluded: NDArray[np.bool_],
    calibration: SegmentationCalibration,
    *,
    footprints: bool,
) -> dict[str, gpd.GeoDataFrame]:
    """Validate all owner/slab pairs before filtering any output.

    A label-only scan retains keys without polygons. When shapes are
    requested, use the same exclusion mask for all source rows of each
    cell. Only plane shapes need the original per-row annotations.
    """
    order = np.lexsort((data.slabs, data.codes))
    _check_plane_pairs(order, data.codes, data.slabs, cell_ids, source)
    if data.geometry is None:
        return {}

    retained = ~excluded[data.codes]
    if not retained.any():
        raise _footprints.no_retained_planes(source)

    transforms = calibration.xy_transformations()
    shapes = {}
    if data.annotations:
        frame = _plane_frame(data.annotations, data.geometry, retained, calibration, source)
        shapes["cell_boundaries"] = ShapesModel.parse(frame, transformations=transforms)
    if footprints:
        groups = _footprints.memory_groups(order[retained[order]], data.codes, data.slabs, data.geometry)
        shapes["cell_footprints"] = ShapesModel.parse(
            _footprints.footprints(groups, cell_ids, source), transformations=transforms
        )
    return shapes


def read_segmentation(  # noqa: PLR0913 - three independent products share one projected source scan.
    source: BoundarySource,
    *,
    cell_ids: pd.Index,
    calibration: SegmentationCalibration,
    planes: bool,
    footprints: bool,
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
        with open_boundary_batches(source, include_annotations=planes) as (rows, records):
            if footprints and not planes and _footprints.needs_staging(rows, source):
                data = scratch.enter_context(_footprints.stage_planes(source))
            else:
                data = _Planes(
                    np.empty(rows, dtype=np.intp),
                    np.empty(rows, dtype=np.int64),
                    np.empty(rows, dtype=object) if planes or footprints else None,
                    [],
                )

            for record in records:
                batch = decode_boundary_batch(record, cell_ids, source, classify_topology=classify_topology)
                excluded[batch.invalid_codes] = True
                if require_valid_labels and len(batch.invalid_codes):
                    examples = cell_ids.take(batch.invalid_codes[:_INVALID_ID_EXAMPLES]).tolist()
                    raise ReaderFormatError(
                        context=source.context,
                        path=source.path,
                        found=f"{len(batch.invalid_codes)} invalid geometries, e.g. {examples!r}",
                        expected="valid source polygons or invalid_geometries='drop' to remove affected cells",
                    )

                if label_tiles is not None:
                    label_tiles.add(batch.codes, batch.planes, batch.geometry, record.column("geometry"), excluded)

                if isinstance(data, _Planes):
                    data.append(batch, planes=planes)
                else:
                    _footprints.stage_batch(data, batch.codes, batch.planes, batch.wkb)

        if policy == "raise":
            raise_invalid_geometries(excluded, cell_ids, context=source.context, path=source.path)
        if isinstance(data, _Planes):
            return _memory_shapes(data, cell_ids, source, excluded, calibration, footprints=footprints), excluded

        duplicate = _footprints.index_planes(data)
        if duplicate is not None:
            code, slab = duplicate
            raise _duplicate_plane(cell_ids[code], slab, source)

        groups = _footprints.staged_groups(data, excluded)
        frame = _footprints.footprints(groups, cell_ids, source)
        return {"cell_footprints": ShapesModel.parse(frame, transformations=calibration.xy_transformations())}, excluded
