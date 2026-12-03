"""Index Pyxa cell slices for independent lazy label tile queries.

The source Parquet can scatter a cell's planes across row groups and has no
bounded viewport lookup. A cold read validates projected batches, checks
unique cell and plane pairs, and stages eligible WKB with an SQLite R*Tree.
Dropping a cell after an invalid polygon excludes every plane from that cell,
including planes staged earlier and invalid planes outside the mosaic.

The persistent cache key covers the source path and file identity, the
literal ranked cell population, the selected spatial grid and the geometry
policy. Warm reads verify the existing index identity. A per-key build lock
and atomic publication give concurrent readers a complete index.

An absolute XDG_CACHE_HOME overrides the platform's user-cache location. The
index lives in its spatialdata-io/pyxa-labels subdirectory. A lazy tile task
requires the same resolved cache path on its worker and closes its read-only
connection before returning. Keep the entry available while computing lazy
labels. Writing a SpatialData store materializes the raster independently.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import sqlite3
import sys
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal

import numpy as np
import shapely

from spatialdata_io.experimental.pyxa._geometry import duplicate_plane
from spatialdata_io.experimental.pyxa._schemas import BOUNDARY_CONTEXT
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError, add_reader_context

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator

    import pandas as pd
    from numpy.typing import NDArray

    from spatialdata_io.experimental.pyxa._metadata import MosaicGrid
    from spatialdata_io.experimental.pyxa._schemas import BoundaryBatch
    from spatialdata_io.experimental.pyxa._transforms import SegmentationCalibration
    from spatialdata_io.readers._utils.geometry import InvalidGeometryPolicy
    from spatialdata_io.readers._utils.paths import ArtifactFile

_CONTEXT = ReaderErrorContext("pyxa", "persistent label index")
_INDEX_VERSION = 1
_BUILD_TIMEOUT_SECONDS = 3600
_MAX_EXACT_DEPTH = 65_536
_QUERY_ROWS = 512
_RTREE_LIMIT = float(np.finfo(np.float32).max)
_INVALID_ID_EXAMPLES = 10
type _SourceStat = tuple[int, int, int, int, int]


@dataclass(frozen=True, slots=True)
class SamplingGrid:
    """ZYX metadata needed to compute selected native sample positions."""

    shape: tuple[int, int, int]
    spacing: tuple[float, float, float]
    origin: tuple[float, float, float]
    scale: tuple[float, float, float]

    def centres(self, axis: int, start: int, stop: int) -> NDArray[np.float64]:
        """Return one window of mosaic centres expressed in source coordinates."""
        return self._native(axis, np.arange(start, stop, dtype=np.float64))

    def extent(self, axis: int) -> NDArray[np.float64]:
        """Return first and last native centre without allocating the whole axis."""
        return self._native(axis, np.array([0, self.shape[axis] - 1], dtype=np.float64))

    def _native(self, axis: int, indices: NDArray[np.float64]) -> NDArray[np.float64]:
        """Convert zero-based mosaic sample indices to native segmentation coordinates."""
        return (self.origin[axis] + self.spacing[axis] * indices) / self.scale[axis]


def sampling_grid(grid: MosaicGrid, calibration: SegmentationCalibration, path: ArtifactFile) -> SamplingGrid:
    """Validate the native coordinate range for a selected mosaic level."""
    if calibration.z is None or calibration.y is None or calibration.x is None:
        raise ReaderFormatError(
            context=BOUNDARY_CONTEXT,
            path=path,
            found="incomplete centroid calibration",
            expected="verified positive segmentation scales along X, Y, and Z",
        )

    result = SamplingGrid(grid.shape, grid.spacing, grid.origin, (calibration.z, calibration.y, calibration.x))
    with np.errstate(over="ignore", invalid="ignore"):
        z, y, x = (result.extent(axis) for axis in range(3))
    if any(not np.isfinite(axis).all() for axis in (z, y, x)) or z[0] < -(2**63) or z[-1] >= 2**63:
        raise ReaderFormatError(
            context=BOUNDARY_CONTEXT,
            path=path,
            found="mosaic centres outside the native coordinate range",
            expected="finite segmentation XY and signed int64 source slabs",
        )

    return result


@dataclass(frozen=True, slots=True)
class LabelIndex:
    """An immutable published index that each task opens and closes itself."""

    path: Path
    key: str

    @contextmanager
    def open(self) -> Generator[sqlite3.Connection]:
        """Open an existing cache file read-only and verify its identity."""
        try:
            self.path.stat()
        except FileNotFoundError as error:
            detail = "The persistent Pyxa label index is missing"
            raise FileNotFoundError(errno.ENOENT, detail, str(self.path)) from error
        try:
            with closing(sqlite3.connect(f"{self.path.as_uri()}?mode=ro&immutable=1", uri=True)) as database:
                token = database.execute("SELECT key FROM index_identity").fetchone()
                if token != (self.key,):
                    raise ReaderFormatError(
                        context=_CONTEXT,
                        path=self.path,
                        found="a mismatched index identity",
                        expected="the persistent cache entry for this Pyxa label raster",
                    )
                yield database
        except sqlite3.Error as error:
            add_reader_context(error, context=_CONTEXT, path=self.path)
            raise


def _cache_directory() -> Path:
    """Use the platform's user-cache location with the standard environment override."""
    override = Path(os.environ.get("XDG_CACHE_HOME", ""))
    if override.is_absolute():
        base = override
    elif os.name == "nt":
        local_appdata = Path(os.environ.get("LOCALAPPDATA", ""))
        base = local_appdata if local_appdata.is_absolute() else Path.home() / "AppData" / "Local"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path.home() / ".cache"
    return base / "spatialdata-io" / "pyxa-labels"


def _source_stat(path: ArtifactFile) -> _SourceStat:
    """Capture file identity and change times without reading the Parquet payload."""
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _cell_ids_digest(cell_ids: pd.Index) -> str:
    """Hash the exact sequence of ranked cell IDs with a length prefix per ID."""
    digest = hashlib.sha256()
    for cell in cell_ids:
        raw = cell.encode("utf-8")
        digest.update(len(raw).to_bytes(8, "little"))
        digest.update(raw)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class LabelIndexBuild:
    """A cold cache entry reserved by a per-key SQLite build lock."""

    index: LabelIndex
    lock: sqlite3.Connection
    path: ArtifactFile
    source_stat: _SourceStat
    cell_ids: pd.Index
    grid: SamplingGrid
    policy: Literal["drop", "raise"]

    def batches(self, source: Iterator[BoundaryBatch]) -> Generator[BoundaryBatch]:
        """Stage each validated batch, publishing only after the stream is exhausted."""
        try:
            with TemporaryDirectory(prefix=".build-", dir=self.index.path.parent) as staged:
                candidate = Path(staged) / "index.sqlite3"
                with closing(sqlite3.connect(candidate)) as database:
                    yield from _stage_index_batches(database, self, source)
                    database.execute("CREATE TABLE index_identity (key TEXT PRIMARY KEY)")
                    database.execute("INSERT INTO index_identity VALUES (?)", (self.index.key,))
                    database.commit()
                if _source_stat(self.path) != self.source_stat:
                    raise ReaderFormatError(
                        context=BOUNDARY_CONTEXT,
                        path=self.path,
                        found="a changed Parquet source during index construction",
                        expected="a stable source while building the label index",
                    )
                candidate.replace(self.index.path)
            # A shape consumer may still have expensive footprint work after
            # staging finishes. Allow waiting readers to use the published file.
            self.lock.rollback()
            with self.index.open():
                pass
        except sqlite3.Error as error:
            add_reader_context(error, context=_CONTEXT, path=self.index.path)
            raise


@contextmanager
def open_label_index(
    path: ArtifactFile,
    *,
    cell_ids: pd.Index,
    grid: SamplingGrid,
    policy: InvalidGeometryPolicy,
) -> Generator[tuple[LabelIndex, LabelIndexBuild | None]]:
    """Verify a warm entry or reserve a cold cache key for one shared source pass."""
    cache = _cache_directory()
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    cache = cache.resolve()
    source_stat = _source_stat(path)
    effective_policy = "drop" if policy == "drop" else "raise"
    identity = (
        _INDEX_VERSION,
        shapely.geos_version,
        str(path),
        source_stat,
        _cell_ids_digest(cell_ids),
        grid.shape,
        grid.spacing,
        grid.origin,
        grid.scale,
        effective_policy,
    )
    key = hashlib.sha256(json.dumps(identity, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    index = LabelIndex(cache / f"{key}.sqlite3", key)

    build = None
    with ExitStack() as owners:
        if not index.path.is_file():
            # A SQLite transaction holds an OS lock during a cold build. Other
            # readers can use existing entries without acquiring this lock.
            try:
                lock = owners.enter_context(
                    closing(sqlite3.connect(cache / f".{key}.lock", timeout=_BUILD_TIMEOUT_SECONDS))
                )
                lock.execute("BEGIN IMMEDIATE")
                if index.path.is_file():
                    owners.close()
                else:
                    build = LabelIndexBuild(index, lock, path, source_stat, cell_ids, grid, effective_policy)
            except sqlite3.Error as error:
                add_reader_context(error, context=_CONTEXT, path=index.path)
                raise
        if build is None:
            with index.open():
                pass
        yield index, build


def _stage_index_batches(
    database: sqlite3.Connection, build: LabelIndexBuild, batches: Iterator[BoundaryBatch]
) -> Generator[BoundaryBatch]:
    """Check all cell-plane keys, index eligible WKB, and yield each batch to the shape consumer."""
    database.executescript(
        """
        CREATE TABLE polygons (
            id INTEGER PRIMARY KEY,
            z INTEGER NOT NULL,
            label INTEGER NOT NULL,
            wkb BLOB,
            UNIQUE (z, label)
        );
        CREATE VIRTUAL TABLE extents USING rtree(id, zmin, zmax, ymin, ymax, xmin, xmax);
        CREATE TABLE dropped (label INTEGER PRIMARY KEY);
        """
    )

    # Large depths use a bounded pruning range. Each tile still selects
    # exact native slabs when it executes.
    grid = build.grid
    depth = grid.shape[0]
    target_planes = (
        np.unique(np.floor(grid.centres(0, 0, depth)).astype(np.int64)) if depth <= _MAX_EXACT_DEPTH else None
    )
    zmin, zmax = np.floor(grid.extent(0)).astype(np.int64)
    ymin, ymax = grid.extent(1)
    xmin, xmax = grid.extent(2)

    dropped = np.zeros(len(build.cell_ids), dtype=bool)
    start = 1
    for batch in batches:
        invalid_codes = batch.invalid_codes
        if build.policy == "raise" and len(invalid_codes):
            examples = build.cell_ids.take(invalid_codes[:_INVALID_ID_EXAMPLES]).tolist()
            raise ReaderFormatError(
                context=BOUNDARY_CONTEXT,
                path=build.path,
                found=f"{len(invalid_codes)} invalid geometries (not shapely.is_valid), e.g. {examples!r}",
                expected="valid source polygons or invalid_geometries='drop' to remove affected cells",
            )
        dropped[invalid_codes] = True

        labels = batch.codes.astype(np.int64, copy=False) + 1
        stop = start + len(labels)
        bounds = shapely.bounds(batch.geometry)
        sampled = (
            (batch.planes >= zmin) & (batch.planes <= zmax)
            if target_planes is None
            else np.isin(batch.planes, target_planes)
        )
        eligible = (
            ~dropped[batch.codes]
            & sampled
            & (bounds[:, 0] <= xmax)
            & (bounds[:, 2] >= xmin)
            & (bounds[:, 1] <= ymax)
            & (bounds[:, 3] >= ymin)
        )

        # Keep every cell-plane key for duplicate detection. Only planes
        # with a chance of contributing voxels need their WKB and bounds.
        z_indices = batch.planes.tolist()
        changes = database.total_changes
        try:
            database.executemany(
                "INSERT INTO polygons VALUES (?, ?, ?, ?)",
                zip(
                    range(start, stop),
                    z_indices,
                    labels.tolist(),
                    (wkb if use else None for wkb, use in zip(batch.wkb, eligible, strict=True)),
                    strict=True,
                ),
            )
        except sqlite3.IntegrityError as error:
            row = database.total_changes - changes
            raise duplicate_plane(build.cell_ids[batch.codes[row]], int(batch.planes[row]), build.path) from error

        # The R*Tree rounds its float32 bounds outwards. Monotone clipping
        # in both indexing and querying preserves extreme candidates.
        selected = np.flatnonzero(eligible)
        indexed_bounds = np.clip(bounds[selected], -_RTREE_LIMIT, _RTREE_LIMIT)
        database.executemany(
            "INSERT INTO extents VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                (row + start, z_indices[row], z_indices[row], low_y, high_y, low_x, high_x)
                for row, (low_x, low_y, high_x, high_y) in zip(selected.tolist(), indexed_bounds.tolist(), strict=True)
            ),
        )
        start = stop
        yield batch

    # Late invalid planes can invalidate candidates inserted in earlier batches.
    database.executemany("INSERT INTO dropped VALUES (?)", ((int(code) + 1,) for code in np.flatnonzero(dropped)))


def label_candidates(
    database: sqlite3.Connection, plane: int, y: NDArray[np.float64], x: NDArray[np.float64]
) -> Iterator[list[tuple[int, bytes]]]:
    """Yield the eligible polygon records for one native XY tile in one slab."""
    # CROSS JOIN visits the bounded R*Tree selection before looking up WKB.
    # The integer comparison resolves rounding of large slabs in the R*Tree.
    extent = np.clip([y[0], y[-1], x[0], x[-1]], -_RTREE_LIMIT, _RTREE_LIMIT)
    with closing(
        database.execute(
            """
            SELECT p.label, p.wkb FROM extents AS e CROSS JOIN polygons AS p
            WHERE e.zmin <= ? AND e.zmax >= ?
              AND e.ymax >= ? AND e.ymin <= ?
              AND e.xmax >= ? AND e.xmin <= ?
              AND p.id = e.id AND p.z = ?
              AND NOT EXISTS (SELECT 1 FROM dropped AS d WHERE d.label = p.label)
            """,
            (plane, plane, *extent.tolist(), plane),
        )
    ) as cursor:
        while rows := cursor.fetchmany(_QUERY_ROWS):
            yield rows
