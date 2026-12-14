"""Build lazy TIFF arrays with source tasks aligned to tiles or whole rows.

Each task holds a path and either a series/level selection or a physical page
index. It opens the TIFF when computed, reads the requested block and closes
the file and any Zarr store before returning a NumPy array.

Whole-width strips are grouped into bands targeting 16 MiB of decoded data.
Smaller planes use roughly four bands where storage boundaries permit.
Where inspection verified contiguous uncompressed rows, one file read can
span many short strips or cover part of a single large strip. Elsewhere the
decoder works in complete storage chunks, so a compressed strip can exceed
the band target. Narrow tiles retain their native geometry. Tasks confined to
one local YX or interleaved YXS tile can call tifffile's segment decoder
directly. Caller-requested output chunks can be applied to the result.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, prod
from typing import TYPE_CHECKING

import dask.array as da
import numpy as np
import tifffile
import zarr
from dask.base import tokenize

from spatialdata_io.readers._utils.errors import RasterFormatError, add_reader_context
from spatialdata_io.readers._utils.image.tiff._rows import check_strip_sizes, physical_page, read_contiguous_rows
from spatialdata_io.readers._utils.image.tiff._tiles import read_single_tile
from spatialdata_io.readers._utils.image.tiff.selection import TiffRaster

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from tifffile.zarr import ZarrTiffStore

    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers._utils.image.tiff.metadata import _TiffRasterMetadata
    from spatialdata_io.readers._utils.image.tiff.selection import TiffLevelSelection, TiffPageSelection
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

type ChunkSelection = tuple[slice, ...]

# Upper bound for the decoded bytes of one task that groups whole-row chunks.
# Every task opens its TIFF, so one task per small strip (often a single row)
# dominates read time. Measured on one-row-strip exports, 16 MiB bands match
# whole-plane conversion speed while keeping partial reads bounded.
STRIP_BAND_BYTES = 16 * 2**20


def _task_chunks(level: _TiffRasterMetadata, row_target: int | None = None) -> tuple[int, ...]:
    """Return the chunk geometry of one source task for a TIFF level.

    Levels whose native chunks span every axis after ``Y`` store whole rows:
    strips, or tiles as wide as the image. Consecutive chunks of such levels
    are grouped into row bands of at most ``STRIP_BAND_BYTES`` decoded bytes
    that start at chunk boundaries; a chunk larger than a band stays alone.
    Contiguous uncompressed rows can split a strip into smaller bands. Other
    tiled levels keep their native chunks.
    """
    chunks = level.native_chunks
    row_axis = level.row_axis
    if row_axis is None:
        return chunks

    trailing = range(row_axis + 1, len(chunks))
    if row_axis == len(chunks) - 1 or any(chunks[axis] != level.shape[axis] for axis in trailing):
        return chunks

    # Direct reads can start at any row. Decoded bands must start at native
    # strip or tile boundaries so adjacent tasks do not share storage chunks.
    native_rows = chunks[row_axis]
    rows_per_read = 1 if level.direct_row_axis is not None else native_rows
    row_bytes = prod(chunks) // native_rows * level.dtype.itemsize
    limit = STRIP_BAND_BYTES // row_bytes
    if row_target is not None and row_target < level.shape[row_axis]:
        limit = min(limit, row_target)
    band_rows = rows_per_read * max(1, limit // rows_per_read)

    # Keep a crop local even when a whole plane fits the byte budget.
    # Four bands amortize opens for short strips and retain strip alignment.
    height = level.shape[row_axis]
    if band_rows >= height:
        band_rows = rows_per_read * ceil(height / (4 * rows_per_read))
    rows = min(height, band_rows)
    return (*chunks[:row_axis], rows, *chunks[row_axis + 1 :])


def _check_ome_selection(
    level: tifffile.TiffPageSeries, shape: tuple[int, ...], location: str, selection: ChunkSelection
) -> None:
    """Reject missing OME planes that the requested chunk could otherwise zero-fill.

    The first and last selected samples bound a range of pages in storage
    order. Check that range before handing the selection to Zarr, which can
    interpret an absent linked page as a fill chunk.
    """
    first = np.ravel_multi_index(tuple(part.start for part in selection), shape)
    last = np.ravel_multi_index(tuple(part.stop - 1 for part in selection), shape)
    page_size = level.keyframe.size

    for index in range(int(first) // page_size, int(last) // page_size + 1):
        if index >= len(level.pages) or level.pages[index] is None:
            message = f"OME TIFF {location} has a missing image plane {index}."
            raise RasterFormatError(message)


def _read_store(store: ZarrTiffStore, selection: ChunkSelection) -> NDArray[np.generic]:
    """Read one TIFF-backed Zarr selection and close the temporary store."""
    try:
        return np.asarray(zarr.open_array(store=store, mode="r")[selection])
    finally:
        store.close()


def _decode_selection(
    tiff: tifffile.TiffFile, source: _TiffArray, selection: ChunkSelection, location: str
) -> NDArray[np.generic]:
    """Read one chunk from a physical page or a logical series level.

    The caller owns the open TIFF. Direct reads return ``None`` when the
    storage layout requires tifffile's Zarr decoder. An actual decoding
    failure must propagate, even when another route could supply pixels.
    """
    index = source.index
    if isinstance(index, int):
        page = physical_page(tiff.pages[index])
        decoder = read_contiguous_rows if source.direct_rows else read_single_tile
        result = decoder(tiff, page, source.shape, selection)
        if result is not None:
            return result
        check_strip_sizes(page, source.shape, selection)
        return _read_store(page.aszarr(), selection)

    series_index, level_index = index
    series = tiff.series[series_index]
    level = series.levels[level_index]
    if tiff.is_ome:
        _check_ome_selection(level, source.shape, location, selection)

    if source.direct_rows:
        result = read_contiguous_rows(tiff, level, source.shape, selection)
        if result is not None:
            return result

    # A single physical tile bypasses any transform attached to the series.
    if series.transform is None:
        result = read_single_tile(tiff, level, source.shape, selection)
        if result is not None:
            return result

    check_strip_sizes(level, source.shape, selection)
    # Match the singleton-axis policy used when inspecting this series.
    return _read_store(tiff.aszarr(series=series_index, level=level_index, squeeze=True), selection)


def _read_tiff_selection(source: _TiffArray, selection: ChunkSelection) -> NDArray[np.generic]:
    """Open the TIFF for one task and check the decoded block against the graph.

    A source can change between inspection and execution. Report the exact
    page or level and slice on failure, and close the file before returning.
    """
    index = source.index
    location = f"page={index}" if isinstance(index, int) else f"series={index[0]}, level={index[1]}"

    try:
        with tifffile.TiffFile(source.path) as tiff:
            result = _decode_selection(tiff, source, selection, location)
    except Exception as error:
        error.add_note(f"Failed TIFF selection path={source.path}, {location}, selection={selection}.")
        add_reader_context(error, context=source.context, path=source.path)
        raise

    expected_shape = tuple(part.stop - part.start for part in selection)
    if result.shape != expected_shape or result.dtype != source.dtype:
        message = (
            f"TIFF selection result does not match inspected metadata for {source.path}: "
            f"{location}, selection={selection}, "
            f"expected shape={expected_shape}, dtype={source.dtype}; "
            f"got shape={result.shape}, dtype={result.dtype}."
        )
        error = RasterFormatError(message)
        add_reader_context(error, context=source.context, path=source.path)
        raise error
    return result


@dataclass(frozen=True, slots=True)
class _TiffArray:
    """Path-backed array adapter used by Dask's compact blockwise layer.

    It holds only the canonical path and immutable selection state, so the
    graph never embeds an open file or store.
    """

    path: ArtifactFile
    # A physical page index or a (series, level) pair.
    index: int | tuple[int, int]
    shape: tuple[int, ...]
    dtype: np.dtype[np.generic]
    context: ReaderErrorContext
    direct_rows: bool = False

    @property
    def ndim(self) -> int:
        """Number of stored array dimensions."""
        return len(self.shape)

    def __getitem__(self, selection: ChunkSelection) -> NDArray[np.generic]:
        """Read a concrete slice, satisfying Dask's empty metadata probes without I/O."""
        selection_shape = tuple(
            (size if part.stop is None else part.stop) - (0 if part.start is None else part.start)
            for part, size in zip(selection, self.shape, strict=True)
        )
        if 0 in selection_shape:
            return np.empty(selection_shape, dtype=self.dtype)
        return _read_tiff_selection(self, selection)


def read_tiff(
    selection: TiffLevelSelection | TiffPageSelection,
    /,
    *,
    context: ReaderErrorContext,
    row_target: int | None = None,
) -> TiffRaster:
    """Construct a storage-aligned lazy TIFF array for a series level or physical page.

    The returned Dask graph stores paths and immutable scalar metadata only.
    Computing a slice executes only the source tasks that intersect it; every
    task owns and closes its TIFF and Zarr resources.

    Parameters
    ----------
    selection
        Validated series level from :func:`select_level` or physical top-level
        IFD from :func:`select_page`.
    context
        Reader and artifact identity added to delayed task failures.

    row_target
        Optional positive output chunk length along the physical row axis.
        Cap whole-row bands at this size, retaining at least one indivisible
        strip or tile. Narrow tiles keep their native chunks.

    Returns
    -------
    TiffRaster
        A Dask array in the selected level's declared axis order. Strips (and
        tiles as wide as the image) are grouped into row bands of at most
        ``STRIP_BAND_BYTES`` decoded bytes. Contiguous uncompressed storage
        can be read as individual rows or row bands. An encoded strip larger
        than a band or a single row larger than a band stays one chunk.
        Other tiled levels keep their native tiles. ``color`` is the level's
        declared samples colour model. The selection retains the source of
        semantic metadata outside the Dask graph.

    Raises
    ------
    tifffile.TiffFileError
        If a selected uncompressed strip declares too few bytes for its rows
        or the required bytes extend beyond the end of the file.
    RasterFormatError
        If a task result disagrees with the inspected shape or dtype.

    Notes
    -----
    Rechunking the result is lazy and does not change the source layer. Each
    source task opens the TIFF, reads its selection (contiguous rows, a single
    tile, or through a short-lived ``tifffile`` Zarr store) and closes every
    resource before returning. A computed selection
    decodes every tile or row band it intersects.
    """
    if row_target is not None:
        if isinstance(row_target, bool) or not isinstance(row_target, int):
            message = "row_target must be an integer."
            raise TypeError(message)
        if row_target <= 0:
            message = "row_target must be positive."
            raise ValueError(message)
    selected = selection.storage
    source = _TiffArray(
        selection.path, selection.index, selected.shape, selected.dtype, context, selected.direct_row_axis is not None
    )
    chunks = _task_chunks(selected, row_target)
    name = f"spatialdata-io-tiff-{tokenize(source, chunks)}"
    data = da.from_array(
        source,
        chunks=chunks,
        name=name,
        lock=False,
        asarray=False,
        fancy=False,
    )
    return TiffRaster(data=data, selection=selection)
