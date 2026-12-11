"""Read native Pyxa cell slices and derive their XY footprints.

Each row in ``segmentation_geometries_v<N>.parquet`` identifies one cell and
signed ``ZIndex``. Its WKB encodes a Polygon or MultiPolygon in segmentation
pixels with explicit null CRS. A plane can contain holes and disconnected
components. ``cell_boundaries_z`` keeps the source row index and annotations.
A verified XY scale registers the vertices in global micrometres. A verified
Z scale supplies the physical plane centre in ``Z_um``.

Planes of a cell may occur in different batches or row groups. A footprint
groups all its slices by literal cell ID and unions them in native XY. Pair
adjacent slices in source order, retrying in sequential order if GEOS fails
on an intermediate overlay. If touching boundaries produce a collection,
retain every areal component and its holes in the projected footprint.
Footprints follow the cells' first occurrence in the segmentation. Large
footprint requests that omit per-plane shapes group WKB in a temporary
SQLite store so that only one cell's polygons are needed for its union.

Invalidity is evaluated in the native geometry. ``drop`` excludes every
plane of the affected cell from the requested segmentation products. ``keep`` retains the
source planes, and requesting a footprint whose polygonal union fails raises
with the cell and plane indices. These policies never filter expression.

When labels are requested, the same decoded batches feed the tile builder.
The scan checks cell/plane uniqueness across row groups, including unsampled
planes. Any invalid slice requires dropping its whole cell or failing the label
request before the reader returns.
"""

from __future__ import annotations

import re
import reprlib
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import dataclass
from functools import reduce
from itertools import groupby, islice
from operator import itemgetter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from spatialdata.models import ShapesModel
from spatialdata.transformations import Identity, Scale

from spatialdata_io.experimental.pyxa._schemas import (
    BOUNDARY_CONTEXT,
    BoundaryBatch,
    boundary_columns,
    validate_boundary_batch,
)
from spatialdata_io.readers._utils.errors import ReaderFormatError, add_reader_context
from spatialdata_io.readers._utils.geometry.policy import invalid_geometry_mask, raise_invalid_geometries
from spatialdata_io.readers._utils.metadata.json import parse_json_object

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator

    from numpy.typing import NDArray
    from spatialdata.transformations import BaseTransformation

    from spatialdata_io.experimental.pyxa._label_tiles import LabelTileBuilder
    from spatialdata_io.experimental.pyxa._transforms import SegmentationCalibration
    from spatialdata_io.readers._utils.geometry.policy import InvalidGeometryPolicy
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_BATCH_ROWS = 8192
_PARQUET_BUFFER_BYTES = 256 * 1024
_PLANE_DIMENSIONS = 2
_INVALID_ID_EXAMPLES = 10
_MAX_GEO_METADATA_BYTES = 1 << 20
# The small manufacturer crop has 166,453 planes. Keeping that crop in memory
# saves a second WKB decode, while the full-region export exceeds 17 million.
_IN_MEMORY_FOOTPRINT_ROWS = 250_000
_IN_MEMORY_FOOTPRINT_BYTES = 128 * 1024 * 1024
_PARALLEL_FOOTPRINT_CELLS = 32
_FOOTPRINT_WORKERS = 8
_PLANE_FIELDS = ("cell_id", "ZIndex", "geometry")
_ANNOTATIONS = ("cell_id", "ZIndex", "Border", "FOV", "ROI")
# GeoParquet 1.x guarantees forward compatibility for recognized encodings.
_GEOPARQUET_VERSION = re.compile(r"1\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)")


def _validate_geoparquet(schema: pa.Schema, path: ArtifactFile) -> None:
    """Require the explicit planar, CRS-free WKB profile."""
    data = (schema.metadata or {}).get(b"geo", b"")
    expected = "GeoParquet 1.x metadata declaring primary WKB geometry with planar edges and null CRS"
    if not data or len(data) > _MAX_GEO_METADATA_BYTES:
        raise ReaderFormatError(
            context=BOUNDARY_CONTEXT, path=path, expected=expected, found="missing or oversized geo metadata"
        )
    try:
        decoded = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ReaderFormatError(
            context=BOUNDARY_CONTEXT, path=path, expected=expected, found="geo metadata outside UTF-8"
        ) from error

    metadata = parse_json_object(decoded, context=BOUNDARY_CONTEXT, path=path)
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
            context=BOUNDARY_CONTEXT,
            path=path,
            expected=expected,
            found=(
                f"unsupported GeoParquet metadata with version {reprlib.repr(version)}, "
                f"primary column {reprlib.repr(primary)}, encoding {reprlib.repr(encoding)}, "
                f"edges {reprlib.repr(edges)} and CRS {reprlib.repr(crs)}"
            ),
        )


@contextmanager
def open_boundary_batches(
    path: ArtifactFile, *, include_annotations: bool
) -> Generator[tuple[int, Iterator[pa.RecordBatch]]]:
    """Open projected source batches within the Parquet owner."""
    try:
        with pq.ParquetFile(path, pre_buffer=False, buffer_size=_PARQUET_BUFFER_BYTES) as source:
            schema = source.schema_arrow
            columns = boundary_columns(schema, path)
            _validate_geoparquet(schema, path)
            projection = columns if include_annotations else _PLANE_FIELDS
            yield (
                source.metadata.num_rows,
                source.iter_batches(batch_size=_BATCH_ROWS, columns=list(projection), use_threads=False),
            )
    except (OSError, pa.ArrowException) as error:
        add_reader_context(error, context=BOUNDARY_CONTEXT, path=path)
        raise


def decode_boundary_batch(
    batch: pa.RecordBatch, cell_ids: pd.Index, path: ArtifactFile, *, classify_topology: bool
) -> BoundaryBatch:
    """Decode structural invariants, resolve cell IDs, and classify topology when needed."""
    validate_boundary_batch(batch, path)
    identifiers = pd.Index(batch.column("cell_id").to_pandas(types_mapper=pd.ArrowDtype))
    codes = cell_ids.get_indexer(identifiers)
    if (codes < 0).any():
        raise ReaderFormatError(
            context=BOUNDARY_CONTEXT,
            path=path,
            found=f"unknown segmentation cell ID {identifiers[int(codes.argmin())]!r}",
            expected="literal cell IDs present in the cell metadata",
        )

    wkb = batch.column("geometry").to_numpy(zero_copy_only=False)
    expected = "finite, nonempty 2D Polygon or MultiPolygon WKB"
    try:
        geometry = shapely.from_wkb(wkb)
    except (TypeError, shapely.errors.GEOSException) as error:
        raise ReaderFormatError(
            context=BOUNDARY_CONTEXT, path=path, found="malformed WKB", expected=expected
        ) from error
    types = shapely.get_type_id(geometry)
    if not (
        ((types == shapely.GeometryType.POLYGON) | (types == shapely.GeometryType.MULTIPOLYGON)).all()
        and not shapely.is_empty(geometry).any()
        and (shapely.get_coordinate_dimension(geometry) == _PLANE_DIMENSIONS).all()
        and np.isfinite(shapely.get_coordinates(geometry)).all()
    ):
        raise ReaderFormatError(
            context=BOUNDARY_CONTEXT, path=path, found="unsupported polygonal WKB", expected=expected
        )

    invalid_codes = codes[invalid_geometry_mask(geometry)] if classify_topology else np.empty(0, dtype=np.intp)
    return BoundaryBatch(codes, batch.column("ZIndex").to_numpy(), wkb, geometry, invalid_codes, batch)


@dataclass(frozen=True, slots=True)
class _NativePlanes:
    """Native source rows and whole-cell invalidity for eager shape construction."""

    codes: NDArray[np.intp]
    z_indices: NDArray[np.int64]
    geometry: NDArray[np.object_]
    annotations: list[pa.RecordBatch]
    invalid_cells: NDArray[np.bool_]


def _read_native(
    row_count: int,
    cell_count: int,
    batches: Iterator[BoundaryBatch],
    *,
    include_planes: bool,
) -> _NativePlanes:
    """Collect validated batches into preallocated arrays in source row order."""
    annotations: list[pa.RecordBatch] = []
    geometry = np.empty(row_count, dtype=object)
    codes = np.empty(row_count, dtype=np.intp)
    z_indices = np.empty(row_count, dtype=np.int64)
    invalid_cells = np.zeros(cell_count, dtype=bool)
    start = 0

    for batch in batches:
        stop = start + batch.record.num_rows
        geometry[start:stop] = batch.geometry
        codes[start:stop] = batch.codes
        z_indices[start:stop] = batch.planes
        invalid_cells[batch.invalid_codes] = True
        if include_planes:
            annotations.append(batch.record.select(_ANNOTATIONS))
        start = stop

    return _NativePlanes(codes, z_indices, geometry, annotations, invalid_cells)


def _check_plane_pairs(
    order: NDArray[np.intp],
    codes: NDArray[np.intp] | NDArray[np.uint32],
    planes: NDArray[np.int64],
    cell_ids: pd.Index,
    path: ArtifactFile,
) -> None:
    """Check sorted cell-plane pairs without materializing another region-size index."""
    for start in range(1, len(order), _BATCH_ROWS):
        stop = min(start + _BATCH_ROWS, len(order))
        previous, current = order[start - 1 : stop - 1], order[start:stop]
        duplicate = (codes[previous] == codes[current]) & (planes[previous] == planes[current])
        if duplicate.any():
            row = current[int(duplicate.argmax())]
            raise _duplicate_plane(cell_ids[codes[row]], int(planes[row]), path)


def _duplicate_plane(cell_id: str, plane: int, path: ArtifactFile) -> ReaderFormatError:
    """Describe the repeated cell and plane found by a geometry backend."""
    return ReaderFormatError(
        context=BOUNDARY_CONTEXT,
        path=path,
        found=f"duplicate (cell_id, ZIndex) pair ({cell_id!r}, {plane})",
        expected="at most one source geometry for a cell on a plane",
    )


def _label_batches(
    batches: Iterator[BoundaryBatch],
    label_tiles: LabelTileBuilder,
    cell_ids: pd.Index,
    path: ArtifactFile,
    *,
    require_valid: bool,
) -> Iterator[BoundaryBatch]:
    """Pack original WKB and enforce stricter topology when labels are selected."""
    for batch in batches:
        if require_valid and len(batch.invalid_codes):
            examples = cell_ids.take(batch.invalid_codes[:_INVALID_ID_EXAMPLES]).tolist()
            raise ReaderFormatError(
                context=BOUNDARY_CONTEXT,
                path=path,
                found=f"{len(batch.invalid_codes)} invalid geometries (not shapely.is_valid), e.g. {examples!r}",
                expected="valid source polygons or invalid_geometries='drop' to remove affected cells",
            )
        label_tiles.add(batch)
        yield batch


def _check_label_pairs(
    batches: Iterator[BoundaryBatch], row_count: int, cell_ids: pd.Index, path: ArtifactFile
) -> None:
    """Consume a label-only scan and validate every source key, including off-grid rows."""
    codes = np.empty(row_count, dtype=np.uint32)
    planes = np.empty(row_count, dtype=np.int64)
    start = 0
    for batch in batches:
        stop = start + len(batch.codes)
        codes[start:stop] = batch.codes
        planes[start:stop] = batch.planes
        start = stop
    codes, planes = codes[:start], planes[:start]
    _check_plane_pairs(np.lexsort((planes, codes)), codes, planes, cell_ids, path)


def _footprints(
    order: NDArray[np.intp],
    source: _NativePlanes,
    cell_ids: pd.Index,
    path: ArtifactFile,
) -> gpd.GeoDataFrame:
    # Sorting by cell and plane validates duplicates. Restore source order
    # within each union and order the resulting cells by first appearance.
    """Build one footprint per represented cell, ordered by first source occurrence."""
    codes, planes = source.codes, source.z_indices
    sorted_codes = codes[order]
    starts = np.r_[0, np.flatnonzero(sorted_codes[1:] != sorted_codes[:-1]) + 1]
    stops = np.r_[starts[1:], len(order)]
    first_rows = np.minimum.reduceat(order, starts)

    def union(offsets: tuple[int, int]) -> shapely.Polygon | shapely.MultiPolygon:
        """Union the source-ordered planes for one cell in the in-memory group."""
        start, stop = offsets
        rows = np.sort(order[start:stop])
        return _union_footprint(source.geometry[rows], cell_ids[codes[rows[0]]], planes[rows], path)

    groups = ((int(start), int(stop)) for start, stop in zip(starts, stops, strict=True))
    footprints = np.fromiter(
        _ordered_unions(union, groups, parallel=len(starts) >= _PARALLEL_FOOTPRINT_CELLS),
        dtype=object,
        count=len(starts),
    )

    source_order = np.argsort(first_rows)
    identifiers = cell_ids.take(codes[first_rows[source_order]])
    return gpd.GeoDataFrame(geometry=footprints[source_order], index=identifiers)


def _union_footprint(
    geometry: NDArray[np.object_], cell_id: str, planes: NDArray[np.int64] | list[int], path: ArtifactFile
) -> shapely.Polygon | shapely.MultiPolygon:
    """Project one cell to XY, retrying GEOS overlay with a different grouping if needed."""
    try:
        footprint = _polygonal_footprint(_balanced_union(geometry))
    except shapely.errors.GEOSException:
        footprint = None
    if footprint is not None:
        return footprint

    # GEOS overlay can fail for a particular grouping of intermediate
    # boundaries. Retry with a left fold on the unmodified source polygons.
    try:
        footprint = _polygonal_footprint(reduce(shapely.union, geometry))
    except shapely.errors.GEOSException as error:
        raise _footprint_error(cell_id, planes, path) from error
    if footprint is None:
        raise _footprint_error(cell_id, planes, path)
    return footprint


def _balanced_union(geometry: NDArray[np.object_]) -> shapely.Geometry:
    # A cascaded unary union can introduce holes in closely aligned
    # floating-point boundaries. Combine source-adjacent pairs in balanced
    # rounds, without rounding or shifting native coordinates.
    """Combine adjacent source planes in balanced pairwise rounds."""
    while len(geometry) > 1:
        paired = len(geometry) - len(geometry) % 2
        merged = shapely.union(geometry[:paired:2], geometry[1:paired:2])
        geometry = np.concatenate((merged, geometry[paired:])) if paired < len(geometry) else merged
    return geometry[0]


def _polygonal_footprint(union: shapely.Geometry) -> shapely.Polygon | shapely.MultiPolygon | None:
    """Retain a valid positive-area polygonal result or signal an overlay failure."""
    if isinstance(union, shapely.GeometryCollection):
        # A polygon overlay can emit zero-area fragments at nearly coincident
        # edges. Keep every areal member, including interior rings.
        polygons = list(_polygon_members(union))
        union = polygons[0] if len(polygons) == 1 else shapely.MultiPolygon(polygons)
    if not isinstance(union, shapely.Polygon | shapely.MultiPolygon) or not union.is_valid:
        return None
    if not 0 < union.area < float("inf"):
        return None
    return union


def _polygon_members(geometry: shapely.Geometry) -> Iterator[shapely.Polygon]:
    """Yield polygon components recursively while preserving their interior rings."""
    if isinstance(geometry, shapely.Polygon):
        yield geometry
    elif isinstance(geometry, shapely.GeometryCollection | shapely.MultiPolygon):
        for component in geometry.geoms:
            yield from _polygon_members(component)


def _footprint_error(cell_id: str, planes: NDArray[np.int64] | list[int], path: ArtifactFile) -> ReaderFormatError:
    """Identify the cell and native planes that failed to produce a usable union."""
    return ReaderFormatError(
        context=BOUNDARY_CONTEXT,
        path=path,
        found=f"invalid XY union for {cell_id!r} from ZIndex {planes if isinstance(planes, list) else planes.tolist()}",
        expected="a valid polygonal footprint with finite positive area",
    )


def _ordered_unions[Group, Result](
    union: Callable[[Group], Result], groups: Iterator[Group], *, parallel: bool
) -> Iterator[Result]:
    """Yield complete cell unions in order with a bounded number of outstanding jobs."""
    # GEOS releases the GIL. Submit only a few complete cells at a time
    # and consume their results in submission order, including exceptions.
    if not parallel:
        yield from map(union, groups)
        return
    with ThreadPoolExecutor(max_workers=_FOOTPRINT_WORKERS) as executor:
        while pending := list(islice(groups, 2 * _FOOTPRINT_WORKERS)):
            yield from executor.map(union, pending)


type _StagedRow = tuple[int, int, int, bytes]


def _staged_footprints(
    batches: Iterator[BoundaryBatch],
    cell_ids: pd.Index,
    path: ArtifactFile,
    policy: InvalidGeometryPolicy,
) -> gpd.GeoDataFrame:
    """Keep the original WKB and plane index on disk until a complete cell is needed."""
    invalid_cells = np.zeros(len(cell_ids), dtype=bool)
    # Appending the geometry in source order keeps large WKB writes sequential.
    # Only the small integer keys are sorted for grouping and pair validation.
    with (
        TemporaryDirectory(prefix="spatialdata-pyxa-") as work,
        closing(sqlite3.connect(Path(work) / "planes.sqlite")) as store,
    ):
        # This private scratch database is discarded on any failure.
        store.execute("PRAGMA journal_mode = OFF")
        store.execute("PRAGMA synchronous = OFF")
        store.execute("PRAGMA temp_store = FILE")
        store.execute("CREATE TABLE planes (cell INTEGER, plane INTEGER, wkb BLOB)")

        for batch in batches:
            invalid_cells[batch.invalid_codes] = True
            store.executemany(
                "INSERT INTO planes VALUES (?, ?, ?)",
                zip(batch.codes.tolist(), batch.planes.tolist(), batch.wkb, strict=True),
            )

        store.execute("CREATE INDEX cell_planes ON planes (cell, plane)")
        store.commit()
        duplicate = store.execute(
            "SELECT cell, plane FROM planes GROUP BY cell, plane HAVING count(*) > 1 ORDER BY cell, plane LIMIT 1"
        ).fetchone()
        if duplicate is not None:
            code, plane = duplicate
            raise _duplicate_plane(cell_ids[code], plane, path)
        if policy == "raise":
            raise_invalid_geometries(invalid_cells, cell_ids, context=BOUNDARY_CONTEXT, path=path)

        footprints = np.empty(len(cell_ids), dtype=object)
        first_rows = np.zeros(len(cell_ids), dtype=np.int64)
        # Fetch rows on the SQLite owner's thread. Workers receive complete
        # cells as detached bytes and allocate their own GEOS objects.
        rows: Iterator[_StagedRow] = iter(
            store.execute("SELECT cell, plane, rowid, wkb FROM planes ORDER BY cell, plane")
        )
        groups = (
            # SQLite rowids start at one and record the original source order.
            (code, sorted(cell_rows, key=itemgetter(2)))
            for code, cell_rows in groupby(rows, key=itemgetter(0))
            if not invalid_cells[code]
        )

        def union(group: tuple[int, list[_StagedRow]]) -> tuple[int, int, shapely.Polygon | shapely.MultiPolygon]:
            """Decode one detached SQLite group and return its footprint and first source row."""
            code, records = group
            geometry = shapely.from_wkb([wkb for _, _, _, wkb in records])
            planes = [plane for _, plane, _, _ in records]
            return code, records[0][2], _union_footprint(geometry, cell_ids[code], planes, path)

        for code, row, footprint in _ordered_unions(union, groups, parallel=len(cell_ids) >= _PARALLEL_FOOTPRINT_CELLS):
            first_rows[code] = row
            footprints[code] = footprint

    represented = np.flatnonzero(first_rows)
    if not len(represented):
        raise _no_retained_planes(path)
    source_order = represented[np.argsort(first_rows[represented])]
    return gpd.GeoDataFrame(geometry=footprints[source_order], index=cell_ids.take(source_order))


def _no_retained_planes(path: ArtifactFile) -> ReaderFormatError:
    """Report a boundary selection that has no shapes to return."""
    return ReaderFormatError(
        context=BOUNDARY_CONTEXT,
        path=path,
        found="no retained source planes",
        expected="at least one shape after applying the invalid-geometry policy",
    )


def _xy_transformations(calibration: SegmentationCalibration) -> dict[str, BaseTransformation]:
    """Register native XY globally only when both segmentation scales are known."""
    if calibration.x is None or calibration.y is None:
        return {"segmentation_pixels": Identity()}
    return {"global": Scale([calibration.x, calibration.y], axes=("x", "y"))}


def _plane_frame(
    source: _NativePlanes, retained: NDArray[np.bool_], calibration: SegmentationCalibration, path: ArtifactFile
) -> gpd.GeoDataFrame:
    """Pair retained native polygons with their annotations and calibrated plane centres."""
    frame = pa.Table.from_batches(source.annotations).to_pandas(types_mapper=pd.ArrowDtype)
    if not retained.all():
        frame = frame.loc[retained]

    if calibration.z is not None:
        with np.errstate(over="ignore"):
            z_um = (source.z_indices[retained].astype(np.float64) + 0.5) * calibration.z
        if not np.isfinite(z_um).all():
            raise ReaderFormatError(
                context=BOUNDARY_CONTEXT, path=path, found="overflowed Z plane centres", expected="finite Z_um"
            )
        frame["Z_um"] = pd.Series(z_um, index=frame.index, dtype=pd.ArrowDtype(pa.float64()))

    geometry = source.geometry
    return gpd.GeoDataFrame(frame, geometry=geometry if len(frame) == len(geometry) else geometry[retained])


def _native_shapes(  # noqa: PLR0913 - explicit selection and diagnostic context for retained native planes.
    source: _NativePlanes,
    cell_ids: pd.Index,
    path: ArtifactFile,
    *,
    calibration: SegmentationCalibration,
    boundaries: Literal["planes", "footprints", "both"],
    policy: InvalidGeometryPolicy,
) -> dict[str, gpd.GeoDataFrame]:
    """Validate retained eager planes and assemble the selected shape models."""
    # Duplicate source pairs are malformed even if their cells would be
    # dropped. Footprints reuse the same cell/plane order.
    order = np.lexsort((source.z_indices, source.codes))
    _check_plane_pairs(order, source.codes, source.z_indices, cell_ids, path)
    if policy == "raise":
        raise_invalid_geometries(source.invalid_cells, cell_ids, context=BOUNDARY_CONTEXT, path=path)
    retained = ~source.invalid_cells[source.codes]
    if not retained.any():
        raise _no_retained_planes(path)

    transformations = _xy_transformations(calibration)
    shapes = {}
    if boundaries in ("planes", "both"):
        shapes["cell_boundaries_z"] = ShapesModel.parse(
            _plane_frame(source, retained, calibration, path), transformations=transformations
        )
    if boundaries != "planes":
        footprints = _footprints(order[retained[order]], source, cell_ids, path)
        shapes["cell_footprints"] = ShapesModel.parse(footprints, transformations=transformations)
    return shapes


def read_boundaries(  # noqa: PLR0913 - explicit choices also govern the shared source pass.
    path: ArtifactFile,
    *,
    cell_ids: pd.Index,
    calibration: SegmentationCalibration,
    boundaries: Literal["none", "planes", "footprints", "both"],
    policy: InvalidGeometryPolicy,
    label_tiles: LabelTileBuilder | None = None,
) -> dict[str, gpd.GeoDataFrame]:
    """Pack label candidates and build any selected shapes from the same native batches."""
    if boundaries == "none" and label_tiles is None:
        return {}
    include_planes = boundaries in ("planes", "both")
    classify_topology = policy != "keep" or label_tiles is not None

    with open_boundary_batches(path, include_annotations=include_planes) as (row_count, records):
        batches: Iterator[BoundaryBatch] = (
            decode_boundary_batch(record, cell_ids, path, classify_topology=classify_topology) for record in records
        )
        if label_tiles is not None:
            batches = _label_batches(batches, label_tiles, cell_ids, path, require_valid=policy != "drop")
        if boundaries == "none":
            _check_label_pairs(batches, row_count, cell_ids, path)
            return {}

        if boundaries == "footprints" and (
            row_count > _IN_MEMORY_FOOTPRINT_ROWS or path.stat().st_size > _IN_MEMORY_FOOTPRINT_BYTES
        ):
            try:
                footprints = _staged_footprints(batches, cell_ids, path, policy)
            except sqlite3.Error as error:
                add_reader_context(error, context=BOUNDARY_CONTEXT, path=path)
                raise
            return {"cell_footprints": ShapesModel.parse(footprints, transformations=_xy_transformations(calibration))}
        source = _read_native(row_count, len(cell_ids), batches, include_planes=include_planes)

    return _native_shapes(
        source,
        cell_ids,
        path,
        calibration=calibration,
        boundaries=boundaries,
        policy=policy,
    )
