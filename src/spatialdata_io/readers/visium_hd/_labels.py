"""Build exact bin-grid label rasters in global micrometres.

With ``bin_geometry="labels"`` each bin size becomes one ``uint32`` label image
with one pixel per bin: pixel ``(row, col)`` holds the table-order
``instance_id`` (1..n) of bin ``s_<size>um_<row>_<col>-1`` and 0 marks bins
absent from the selected matrix. The transform ``grid_um_to_global @ Scale(size)``
maps pixel corners to the nominal bin corners, so pixel centres are the bin
centres of ``obsm["spatial"]`` without a half-bin shift. Each lazy task
scatters only its chunk's selected bins, or derives IDs from grid coordinates
for a complete matrix in row-major order.

References
----------
- `10x Genomics, Space Ranger spatial outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs>`_
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

import numpy as np
from dask.array.core import Array
from dask.base import tokenize
from numpy.typing import NDArray
from spatialdata.models import Labels2DModel
from spatialdata.transformations import Affine
from xarray import DataArray

if TYPE_CHECKING:
    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers.visium_hd._transforms import SlideFrame


_BATCH_SIZE = 131_072
type BinEntries = tuple[NDArray[np.uint8 | np.uint16 | np.uint32 | np.uint64], NDArray[np.uint32]]


def _scatter(shape: tuple[int, int], batches: list[BinEntries]) -> NDArray[np.uint32]:
    """Fill selected offsets of one chunk with table-order IDs and leave other pixels zero."""
    block = np.zeros(shape, dtype=np.uint32)
    pixels = block.reshape(-1)
    for offsets, ids in batches:
        pixels[offsets] = ids
    return block


def _ordered_chunk(shape: tuple[int, int], row: int, col: int, grid_width: int) -> NDArray[np.uint32]:
    """Compute one chunk of a complete row-major label grid directly from grid indices."""
    rows = np.arange(row, row + shape[0], dtype=np.uint32)
    cols = np.arange(col + 1, col + shape[1] + 1, dtype=np.uint32)
    return rows[:, None] * grid_width + cols


def _is_complete_row_major(
    rows: NDArray[np.uint32], cols: NDArray[np.uint32], ids: NDArray[np.uint32], shape: tuple[int, int]
) -> bool:
    """Check that matrix rows cover every grid site once in row-major order."""
    height, width = shape
    if ids.size != height * width:
        return False
    for start in range(0, ids.size, _BATCH_SIZE):
        stop = min(start + _BATCH_SIZE, ids.size)
        linear = np.arange(start, stop, dtype=np.uint32)
        expected_rows, expected_cols = divmod(linear, width)
        if (
            not np.array_equal(rows[start:stop], expected_rows)
            or not np.array_equal(cols[start:stop], expected_cols)
            or not np.array_equal(ids[start:stop], linear + 1)
        ):
            return False
    return True


def _chunk_entries(
    rows: NDArray[np.uint32],
    cols: NDArray[np.uint32],
    ids: NDArray[np.uint32],
    chunk_shape: tuple[int, int],
    widths: tuple[int, ...],
) -> dict[tuple[int, int], list[BinEntries]]:
    """Group table rows by output chunk, bounding the temporary sort by batch size."""
    chunk_y, chunk_x = chunk_shape
    offset_dtype = np.min_scalar_type(chunk_y * chunk_x - 1)
    entries: defaultdict[tuple[int, int], list[BinEntries]] = defaultdict(list)
    for start in range(0, ids.size, _BATCH_SIZE):
        batch = slice(start, start + _BATCH_SIZE)
        tiles = (rows[batch] // chunk_y).astype(np.intp) * len(widths) + cols[batch] // chunk_x
        order = np.argsort(tiles, kind="stable")
        ordered_tiles = tiles[order]
        ends = np.flatnonzero(ordered_tiles[1:] != ordered_tiles[:-1]) + 1
        for group in np.split(order, ends):
            y, x = divmod(int(tiles[group[0]]), len(widths))
            selected = start + group
            # The rightmost chunk can have a shorter row stride.
            offsets = (rows[selected].astype(np.intp) - y * chunk_y) * widths[x] + cols[selected] - x * chunk_x
            entries[y, x].append((offsets.astype(offset_dtype), ids[selected]))
    return entries


def _lazy_bin_grid(
    rows: NDArray[np.uint32],
    cols: NDArray[np.uint32],
    ids: NDArray[np.uint32],
    shape: tuple[int, int],
    chunk_shape: tuple[int, int],
) -> Array:
    """Build independent chunk tasks for a complete or sparse matrix of bins."""
    chunk_y, chunk_x = (min(size, chunk) for size, chunk in zip(shape, chunk_shape, strict=True))
    y_chunks = tuple(min(chunk_y, shape[0] - start) for start in range(0, shape[0], chunk_y))
    x_chunks = tuple(min(chunk_x, shape[1] - start) for start in range(0, shape[1], chunk_x))

    # A complete row-major grid is determined by its shape, so its graph can
    # skip the per-row chunk entries and their tokenization.
    if _is_complete_row_major(rows, cols, ids, shape):
        entries = None
        name = f"visium-hd-bin-labels-{tokenize(shape, y_chunks, x_chunks)}"
    else:
        entries = _chunk_entries(rows, cols, ids, (chunk_y, chunk_x), x_chunks)
        name = f"visium-hd-bin-labels-{tokenize(shape, y_chunks, x_chunks, rows, cols, ids)}"

    graph: dict[tuple[str, int, int], tuple[object, ...]] = {}
    for y, height in enumerate(y_chunks):
        for x, width in enumerate(x_chunks):
            if entries is None:
                graph[name, y, x] = (_ordered_chunk, (height, width), y * chunk_y, x * chunk_x, shape[1])
            else:
                graph[name, y, x] = (_scatter, (height, width), entries.get((y, x), []))
    return Array(graph, name, (y_chunks, x_chunks), dtype=np.uint32)


def make_bin_labels(  # noqa: PLR0913, RUF100 - Explicit grid, frame and raster inputs.
    frame: SlideFrame,
    rows: NDArray[np.uint32],
    cols: NDArray[np.uint32],
    shape: tuple[int, int],
    pitch: float,
    *,
    instance_ids: NDArray[np.uint32],
    options: RasterOptions,
) -> DataArray:
    """Build labels with table-order IDs, zero background and exact bin corners.

    Only sparse or reordered populations need eager grouping. Pixels are built only
    for the chunks a computation requests.
    Pixel centres and nominal square centres coincide without an added offset.
    """
    _, chunk_y, chunk_x = options.chunks
    labels = _lazy_bin_grid(rows, cols, instance_ids, shape, (chunk_y, chunk_x))

    matrix = frame.grid_um_to_global @ np.diag([pitch, pitch, 1.0])
    result = Labels2DModel.parse(
        labels,
        dims=("y", "x"),
        chunks=options.label_chunks(),
        transformations={"global": Affine(matrix, input_axes=("x", "y"), output_axes=("x", "y"))},
    )
    # Compatibility TODO (SpatialData)
    # Return parse() directly once the minimum version has the single-scale overload (0.9+).
    if not isinstance(result, DataArray):
        msg = "Expected a single-scale label array for the selected bin grid."
        raise TypeError(msg)
    return result
