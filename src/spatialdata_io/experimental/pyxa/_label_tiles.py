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

References
----------
https://huggingface.co/datasets/Stellaromics/demo
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from hashlib import blake2b
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import shapely

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from spatialdata_io.experimental.pyxa._transforms import SamplingGrid

type TileSpan = tuple[int, int, int, int, int, int]
type _Coordinates = NDArray[np.float64] | NDArray[np.int64]

_CENTRE_LOOKUP_LIMIT = 65_536
_BLOCK_BYTES = 512 * 1024
_PENDING_BYTES = 64 * 1024 * 1024
_PACKED_SCHEMA = pa.schema([("plane", pa.int64()), ("label", pa.uint32()), ("wkb", pa.binary())])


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
    """Collect candidate polygons for lazy sampling on a ZYX tile grid.

    Feed native slices to ``add`` in batches. Each polygon is stored once
    for its entire tile span. Call ``finish`` after all slices have been
    checked, since a later invalid slice can exclude an entire cell.
    """

    def __init__(self, grid: SamplingGrid, chunks: tuple[int, int, int], *, ranks: NDArray[np.uint32]) -> None:
        """Index sample centres and keep each cell rank aligned to its metadata row."""
        self.grid = grid
        self.chunks = chunks
        self.ranks = ranks
        self.centres = tuple(_centres(grid, axis) for axis in range(3))
        self.blocks: dict[TileSpan, list[bytes]] = {}
        self._options = pa.ipc.IpcWriteOptions(compression=pa.Codec("zstd", compression_level=1), use_threads=False)
        self._pending: OrderedDict[TileSpan, _PendingBlock] = OrderedDict()
        self._pending_size = 0
        self._digest = blake2b(digest_size=16)

    def add(
        self,
        codes: NDArray[np.intp],
        planes: NDArray[np.int64],
        geometry: NDArray[np.object_],
        wkb: pa.Array,
        excluded: NDArray[np.bool_],
    ) -> None:
        """Route eligible original WKB to all tiles that may sample its native polygon.

        Find sample centres in the native Z slab and the closed XY bounds.
        These bounds can admit false positives, so retain the original WKB
        for exact coverage tests when a tile is computed. Exclusions known
        at this point may grow as later batches arrive.
        """
        first_z = _bound(self.grid, 0, self.centres[0], planes, right=False)
        stop_z = _bound(self.grid, 0, self.centres[0], planes, right=True)
        rows = np.flatnonzero((first_z < stop_z) & ~excluded[codes])
        if not len(rows):
            return

        bounds = shapely.bounds(geometry[rows])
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

        for start, stop in zip(np.r_[0, boundaries], np.r_[boundaries, len(rows)], strict=True):
            z0, z1, y0, y1, x0, x1 = map(int, spans[start])
            numbers = rows[start:stop]
            part = pa.record_batch(
                [planes[numbers], self.ranks[codes[numbers]], wkb.take(numbers)],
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
        """Pack the candidates sharing a tile range into one compressed block."""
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

    def finish(self, excluded: NDArray[np.bool_]) -> tuple[dict[TileSpan, list[bytes]], bytes, str]:
        """Flush the final blocks and freeze the whole-cell exclusion mask.

        The returned bytes index exclusions by one-based label rank minus one.
        Include them in the digest so two graphs with identical candidates
        but different exclusions cannot share a tile result.
        """
        for span in tuple(self._pending):
            self._flush(span)

        by_rank = np.empty_like(excluded)
        by_rank[self.ranks - 1] = excluded
        dropped = by_rank.tobytes()
        self._digest.update(dropped)
        return self.blocks, dropped, self._digest.hexdigest()
