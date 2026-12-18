"""Group Pyxa planes in source order and project one native XY footprint per cell.

Small selections reuse decoded polygons. Large selections without plane
output stage original WKB in a temporary SQLite file. Both paths preserve
first appearance and use the same bounded, ordered union workers. The
database and temporary directory close on every exit.

References
----------
https://huggingface.co/datasets/Stellaromics/demo
"""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from functools import reduce
from itertools import groupby, islice
from operator import itemgetter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import shapely

from spatialdata_io.readers._utils.errors import ReaderFormatError, add_source_note

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator

    import pandas as pd
    from numpy.typing import NDArray

    from spatialdata_io.experimental.pyxa._schemas import BoundarySource

# The small manufacturer crop has 166,453 planes. Keeping that crop in memory
# saves a second WKB decode, while the full-region export exceeds 17 million.
_IN_MEMORY_FOOTPRINT_ROWS = 250_000
_IN_MEMORY_FOOTPRINT_BYTES = 128 * 1024 * 1024
_PARALLEL_FOOTPRINT_CELLS = 32
_FOOTPRINT_WORKERS = 8


def needs_staging(rows: int, source: BoundarySource) -> bool:
    """Choose disk grouping when source row count or file size exceeds the in-memory limit."""
    return rows > _IN_MEMORY_FOOTPRINT_ROWS or source.path.stat().st_size > _IN_MEMORY_FOOTPRINT_BYTES


@contextmanager
def stage_planes(source: BoundarySource) -> Generator[sqlite3.Connection]:
    """Own a temporary SQLite database for grouping large, out-of-order cell slices."""
    try:
        with (
            TemporaryDirectory(prefix="spatialdata-pyxa-") as work,
            closing(sqlite3.connect(Path(work) / "planes.sqlite")) as store,
        ):
            # This private scratch database is discarded on any failure.
            store.execute("PRAGMA journal_mode = OFF")
            store.execute("PRAGMA synchronous = OFF")
            store.execute("PRAGMA temp_store = FILE")
            store.execute("CREATE TABLE planes (cell INTEGER, plane INTEGER, wkb BLOB)")

            yield store
    except sqlite3.Error as error:
        add_source_note(error, source.context, source.path)
        raise


def stage_batch(
    store: sqlite3.Connection, codes: NDArray[np.intp], planes: NDArray[np.int64], wkb: NDArray[np.object_]
) -> None:
    """Append validated rows in source order using SQLite integer keys."""
    store.executemany("INSERT INTO planes VALUES (?, ?, ?)", zip(codes.tolist(), planes.tolist(), wkb, strict=True))


def index_planes(store: sqlite3.Connection) -> tuple[int, int] | None:
    """Build the grouping index and find the first duplicate before exclusions."""
    store.execute("CREATE INDEX cell_planes ON planes (cell, plane)")
    store.commit()
    return store.execute(
        "SELECT cell, plane FROM planes GROUP BY cell, plane HAVING count(*) > 1 ORDER BY cell, plane LIMIT 1"
    ).fetchone()


type _Group = tuple[int, int, NDArray[np.int64] | list[int], NDArray[np.object_] | list[bytes]]


def staged_groups(store: sqlite3.Connection, excluded: NDArray[np.bool_]) -> Iterator[_Group]:
    """Yield one retained cell in source row order without sharing SQLite handles with workers."""
    rows: Iterator[tuple[int, int, int, bytes]] = iter(
        store.execute("SELECT cell, plane, rowid, wkb FROM planes ORDER BY cell, plane")
    )
    for code, cell_rows in groupby(rows, key=itemgetter(0)):
        if not excluded[code]:
            records = sorted(cell_rows, key=itemgetter(2))
            yield code, records[0][2], [row[1] for row in records], [row[3] for row in records]


def memory_groups(
    order: NDArray[np.intp], codes: NDArray[np.intp], planes: NDArray[np.int64], geometry: NDArray[np.object_]
) -> Iterator[_Group]:
    """Restore source order within each validated group of retained planes."""
    sorted_codes = codes[order]
    starts = np.r_[0, np.flatnonzero(sorted_codes[1:] != sorted_codes[:-1]) + 1]
    for start, stop in zip(starts, np.r_[starts[1:], len(order)], strict=True):
        rows = np.sort(order[start:stop])
        yield int(codes[rows[0]]), int(rows[0]), planes[rows], geometry[rows]


def footprints(groups: Iterator[_Group], cell_ids: pd.Index, source: BoundarySource) -> gpd.GeoDataFrame:
    """Union each retained cell independently and order the footprints by first source row.

    Groups can contain decoded shapes or staged WKB. Unions are independent
    between cells, but the order of slices within each cell is significant.
    Omit metadata cells with no retained segmentation planes.
    """

    def union(group: _Group) -> tuple[int, int, shapely.Polygon | shapely.MultiPolygon]:
        """Decode staged bytes in the worker that owns the union."""
        code, first, planes, values = group
        geometry = shapely.from_wkb(values) if isinstance(values, list) else values
        return code, first, _union_footprint(geometry, cell_ids[code], planes, source)

    polygons = np.empty(len(cell_ids), dtype=object)
    first_rows = np.full(len(cell_ids), -1, dtype=np.int64)

    for code, row, polygon in _ordered_unions(union, groups, parallel=len(cell_ids) >= _PARALLEL_FOOTPRINT_CELLS):
        first_rows[code] = row
        polygons[code] = polygon
    represented = np.flatnonzero(first_rows >= 0)
    if not len(represented):
        raise no_retained_planes(source)
    order = represented[np.argsort(first_rows[represented])]
    return gpd.GeoDataFrame(geometry=polygons[order], index=cell_ids.take(order))


def no_retained_planes(source: BoundarySource) -> ReaderFormatError:
    """Report a boundary selection that has no shapes to return."""
    message = "Expected at least one shape after applying the invalid-geometry policy. Found no retained source planes."
    failure = ReaderFormatError(message)
    add_source_note(failure, source.context, source.path)
    return failure


def _union_footprint(
    geometry: NDArray[np.object_], cell_id: str, planes: NDArray[np.int64] | list[int], source: BoundarySource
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
        raise _footprint_error(cell_id, planes, source) from error
    if footprint is None:
        raise _footprint_error(cell_id, planes, source)
    return footprint


def _balanced_union(geometry: NDArray[np.object_]) -> shapely.Geometry:
    """Combine adjacent source planes in balanced pairwise rounds.

    A cascaded unary union can introduce holes in closely aligned
    floating-point boundaries. Pair adjacent source rows without rounding
    or shifting native coordinates. Carry an odd final slice to the next
    round unchanged.
    """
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


def _footprint_error(cell_id: str, planes: NDArray[np.int64] | list[int], source: BoundarySource) -> ReaderFormatError:
    """Identify the cell and native planes that failed to produce a usable union."""
    message = (
        f"Expected a valid polygonal footprint with finite positive area. "
        f"Found invalid XY union for {cell_id!r} from ZIndex "
        f"{(planes if isinstance(planes, list) else planes.tolist())}."
    )
    failure = ReaderFormatError(message)
    add_source_note(failure, source.context, source.path)
    return failure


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
