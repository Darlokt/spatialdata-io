"""Pack native Pyxa outlines for the lazy label tiles that can sample them.

A row of ``segmentation_geometries_v<N>.parquet`` gives a cell polygon in
segmentation pixels and a signed native Z slab. The selected mosaic level has
its own spacing and origin in micrometres. Map its voxel centres into native
coordinates using the centroid calibration. A polygon becomes a candidate
where its closed XY bounds and its half-open Z slab contain sample centres.

Group candidates by the range of output chunks they reach. Within each group,
compress the original WKB, native slab and positive uint32 label IDs together
in Arrow IPC buffers. Tiles on either side of a chunk boundary share the same
buffer. The buffers own their data when the Parquet file closes. A separate
cell mask records invalid outlines across the whole scan, including those on
unsampled slabs, so a late exclusion also applies to previously packed rows.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from hashlib import blake2b
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import shapely

from spatialdata_io.experimental.pyxa._schemas import BOUNDARY_CONTEXT
from spatialdata_io.readers._utils.errors import ReaderFormatError

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from spatialdata_io.experimental.pyxa._metadata import MosaicGrid
    from spatialdata_io.experimental.pyxa._schemas import BoundaryBatch
    from spatialdata_io.experimental.pyxa._transforms import SegmentationCalibration
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

type TileSpan = tuple[int, int, int, int, int, int]
type _Coordinates = NDArray[np.float64] | NDArray[np.int64]

_CENTRE_LOOKUP_LIMIT = 65_536
_BLOCK_BYTES = 512 * 1024
_PENDING_BYTES = 64 * 1024 * 1024
_PACKED_SCHEMA = pa.schema([("plane", pa.int64()), ("label", pa.uint32()), ("wkb", pa.binary())])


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


def _centres(grid: SamplingGrid, axis: int) -> _Coordinates | None:
    """Materialize modest axes, measuring Z centres by their native slab indices."""
    if grid.shape[axis] > _CENTRE_LOOKUP_LIMIT:
        return None
    centres = grid.centres(axis, 0, grid.shape[axis])
    return np.floor(centres).astype(np.int64) if axis == 0 else centres


def _bound(
    grid: SamplingGrid, axis: int, centres: _Coordinates | None, values: _Coordinates, *, right: bool
) -> NDArray[np.intp]:
    """Search the exact sampling coordinates with a bounded fallback for very long axes."""
    if centres is not None:
        return centres.searchsorted(values, side="right" if right else "left")

    size = grid.shape[axis]
    lo = np.zeros(len(values), dtype=np.int64)
    hi = np.full(len(values), size, dtype=np.int64)
    while (active := lo < hi).any():
        mid = lo + (hi - lo) // 2
        physical = grid.native(axis, np.minimum(mid, size - 1))
        coordinates = np.floor(physical).astype(np.int64) if axis == 0 else physical
        after = coordinates <= values if right else coordinates < values
        lo = np.where(active & after, mid + 1, lo)
        hi = np.where(active & ~after, mid, hi)
    return lo.astype(np.intp, copy=False)


@dataclass(slots=True)
class _PendingBlock:
    """Small raw record batches grouped by their common tile span."""

    parts: list[pa.RecordBatch] = field(default_factory=list)
    size: int = 0


class LabelTileBuilder:
    """Collect compressed candidate blocks without retaining source GEOS objects."""

    def __init__(self, grid: SamplingGrid, chunks: tuple[int, int, int], *, cell_count: int) -> None:
        """Prepare exact axis lookups and a shared mask for late whole-cell drops."""
        self.grid = grid
        self.chunks = chunks
        self.dropped = np.zeros(cell_count, dtype=bool)
        self.centres = tuple(_centres(grid, axis) for axis in range(3))
        self.blocks: dict[TileSpan, list[bytes]] = {}
        self._options = pa.ipc.IpcWriteOptions(compression=pa.Codec("zstd", compression_level=1), use_threads=False)
        self._pending: OrderedDict[TileSpan, _PendingBlock] = OrderedDict()
        self._pending_size = 0
        self._digest = blake2b(digest_size=16)

    def add(self, batch: BoundaryBatch) -> None:
        """Route eligible original WKB to all tiles that may sample its native polygon."""
        self.dropped[batch.invalid_codes] = True
        first_z = _bound(self.grid, 0, self.centres[0], batch.planes, right=False)
        stop_z = _bound(self.grid, 0, self.centres[0], batch.planes, right=True)
        rows = np.flatnonzero((first_z < stop_z) & ~self.dropped[batch.codes])
        if not len(rows):
            return

        bounds = shapely.bounds(batch.geometry[rows])
        starts = (
            first_z[rows],
            _bound(self.grid, 1, self.centres[1], bounds[:, 1], right=False),
            _bound(self.grid, 2, self.centres[2], bounds[:, 0], right=False),
        )
        stops = (
            stop_z[rows],
            _bound(self.grid, 1, self.centres[1], bounds[:, 3], right=True),
            _bound(self.grid, 2, self.centres[2], bounds[:, 2], right=True),
        )
        selected = np.logical_and.reduce([start < stop for start, stop in zip(starts, stops, strict=True)])
        if not selected.any():
            return

        # A polygon belongs to one span even when it crosses seams. Every tile
        # in that span refers to the same packed bytes.
        spans = np.column_stack(
            [
                edge
                for start, stop, chunk in zip(starts, stops, self.chunks, strict=True)
                for edge in (start[selected] // chunk, (stop[selected] - 1) // chunk)
            ]
        )
        order = np.lexsort(spans.T[::-1])
        spans = spans[order]
        rows = rows[selected][order]
        boundaries = np.flatnonzero(np.any(spans[1:] != spans[:-1], axis=1)) + 1
        wkb = batch.record.column("geometry")
        for start, stop in zip(np.r_[0, boundaries], np.r_[boundaries, len(rows)], strict=True):
            z0, z1, y0, y1, x0, x1 = map(int, spans[start])
            numbers = rows[start:stop]
            part = pa.record_batch(
                [batch.planes[numbers], (batch.codes[numbers] + 1).astype(np.uint32), wkb.take(numbers)],
                schema=_PACKED_SCHEMA,
            )
            self._buffer((z0, z1, y0, y1, x0, x1), part)

    def _buffer(self, span: TileSpan, part: pa.RecordBatch) -> None:
        """Accumulate small groups across source batches within the raw byte budget."""
        block = self._pending.get(span)
        if block is None:
            block = self._pending[span] = _PendingBlock()
        block.parts.append(part)
        block.size += part.nbytes
        self._pending_size += part.nbytes
        if block.size >= _BLOCK_BYTES:
            self._flush(span)
        else:
            self._pending.move_to_end(span)
        while self._pending_size > _PENDING_BYTES:
            self._flush(next(iter(self._pending)))

    def _flush(self, span: TileSpan) -> None:
        """Compress one whole group and release its raw buffers."""
        block = self._pending.pop(span)
        self._pending_size -= block.size
        with pa.BufferOutputStream() as stream:
            with pa.ipc.new_stream(stream, _PACKED_SCHEMA, options=self._options) as writer:
                # Coalescing tiny pieces also amortizes Arrow IPC headers and codec calls.
                table = pa.Table.from_batches(block.parts)
                writer.write_table(table if len(block.parts) == 1 else table.combine_chunks())
            payload = stream.getvalue().to_pybytes()
        self.blocks.setdefault(span, []).append(payload)
        self._digest.update(repr(span).encode())
        self._digest.update(payload)

    def finish(self) -> tuple[dict[TileSpan, list[bytes]], bytes, str]:
        """Flush the final blocks and freeze the whole-cell exclusion mask."""
        for span in tuple(self._pending):
            self._flush(span)
        dropped = self.dropped.tobytes()
        self._digest.update(dropped)
        return self.blocks, dropped, self._digest.hexdigest()
