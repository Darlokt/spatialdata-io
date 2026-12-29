"""Build lazy XYZ molecule points from ``transcripts.zarr.zip``.

The ``grid`` attributes ``grid_keys`` and ``grid_number_objects`` declare tile
order and lengths. A tile such as ``grid/0,0`` contains ``location`` with
float32 XYZ in global ROI micrometres, ``codeword_identity``,
``quality_score``, ``cell_id`` and ``overlaps_nucleus``. Root
``codeword_gene_mapping`` maps codewords to indices in ``gene_names``. The
transcript vocabulary is independent of the count table's columns.

In the observed 6.0 archive, each ``gene_offset`` row is a half-open interval
for one feature index. Reconcile interval widths against optional
``gene_counts`` and mapped ``codeword_counts`` using the archive's raw
``number_rnas``. The manifest can report a different total. Projection
preserves the original row ordinal across tiles. Raw points include unassigned
molecules, control features and all qualities. The producer count matrix uses
the Q20 threshold.

Construction inspects headers and any selected feature offset tables. Every
delayed partition reopens the ZIP and validates the values it decodes. Small
ranges from multiple tiles may share a task within the row and chunk budgets.
Check each projected interval against its own decoded feature index, even when
adjacent reads are merged. Validate assignments against the complete
cell index from counts or segmentation when available, even if the table
contains only a subset.

References
----------
- `10x Genomics, Transcript Zarr output
  <https://www.10xgenomics.com/support/cn/software/atera-onboard-analysis/latest/analysis/output-zarr-tx>`_
- `10x Genomics, Cell-feature matrix Zarr output
  <https://www.10xgenomics.com/support/jp/software/atera-onboard-analysis/latest/analysis/output-zarr-cfmatrix>`_
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from itertools import chain
from typing import TYPE_CHECKING, cast

import dask
import dask.dataframe as dd
import numpy as np
import pandas as pd
import pyarrow as pa
from spatialdata.transformations import Identity

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, reading
from spatialdata_io.readers._utils.points import parse_transcript_points
from spatialdata_io.readers.atera._archive import array, group_at, open_group, reading_arrays
from spatialdata_io.readers.atera._schemas import (
    TRANSCRIPT_ARRAYS,
    pack_ids,
    transcript_annotation_types,
)

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator

    import zarr
    from numpy.typing import NDArray
    from zarr.core.common import JSON
    from zarr.core.metadata import ArrayMetadata

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_FEATURE_NAME = "feature_name"
_CELL_ID = "cell_id"
_MAX_ORDINAL = np.iinfo(np.int64).max
_MAX_WORD = np.iinfo(np.uint32).max
_TILE_KEY = re.compile(r"(?:0|-?[1-9][0-9]*),(?:0|-?[1-9][0-9]*)")
# One million rows keep the decoded columns, indices and point frame bounded
# while avoiding one ZIP central-directory parse per small native Zarr chunk.
_MAX_PARTITION_ROWS = 1 << 20
_PROJECTED_CHUNK_BYTES = 64 * 1024**2
_ANNOTATION_TYPES = transcript_annotation_types()


@dataclass(frozen=True, slots=True)
class _Archive:
    """Closed source identity retained by each molecule task."""

    path: ArtifactFile
    version: str


@dataclass(frozen=True, slots=True)
class _Vocabulary:
    """Preserve distinct source indices even when display symbols repeat."""

    categories: tuple[str, ...]
    feature_categories: tuple[int, ...]
    codeword_features: tuple[int, ...]
    selected: tuple[int, ...] | None


@dataclass(frozen=True, slots=True)
class _TileSlice:
    """Tile-local physical ranges and expected (length, feature index) pairs.

    Ranges are half-open offsets within one tile. Adding ``offset`` gives
    archive-wide row ordinals. Contiguous ranges can cover several
    features, so keep each expected feature span separately.
    """

    tile: str
    tile_rows: int
    offset: int
    ranges: tuple[tuple[int, int], ...]
    expected: tuple[tuple[int, int], ...]

    @property
    def first(self) -> int:
        """Return the first selected row's ordinal in the archive."""
        return self.offset + self.ranges[0][0]

    @property
    def last(self) -> int:
        """Return the last selected row's ordinal in the archive, inclusive."""
        return self.offset + self.ranges[-1][1] - 1

    @property
    def length(self) -> int:
        """Count selected rows, excluding gaps between the ranges."""
        return sum(stop - start for start, stop in self.ranges)


def _invalid_field(name: str, expected: str, value: object) -> str:
    """Limit the preview of a malformed transcript field."""
    return f"Expected {name} to contain {expected}. Found {repr(value)[:180]}."


def _strings(name: str, values: JSON) -> tuple[str, ...]:
    """Validate an ordered JSON list of nonempty text values."""
    if not isinstance(values, list):
        message = _invalid_field(name, "a list of nonempty strings", type(values).__name__)
        raise ReaderFormatError(message)
    checked: list[str] = []
    for item in values:
        if not isinstance(item, str) or not item:
            message = _invalid_field(name, "nonempty strings", item)
            raise ReaderFormatError(message)
        checked.append(item)
    return tuple(checked)


def _unsigned(name: str, value: JSON, maximum: int) -> int:
    """Read a JSON integer within the given nonnegative range."""
    if type(value) is not int or not 0 <= value <= maximum:
        message = _invalid_field(name, f"an integer from 0 to {maximum}", value)
        raise ReaderFormatError(message)
    return value


def _integers(name: str, values: JSON, length: int, maximum: int) -> tuple[int, ...]:
    """Validate a fixed-length JSON sequence of bounded nonnegative integers."""
    if not isinstance(values, list) or len(values) != length:
        message = _invalid_field(name, f"a list of {length} nonnegative integers", values)
        raise ReaderFormatError(message)
    return tuple(_unsigned(name, value, maximum) for value in values)


def _read_vocabulary(root: zarr.Group, features: tuple[str, ...] | None) -> _Vocabulary:
    """Validate the molecule coordinate frame and map codewords to source feature categories.

    Multiple source indices may have the same display name, but an
    explicit name selection must resolve to one index. Keep categories
    in first-occurrence order across the full source vocabulary.
    """
    attrs = root.attrs
    for name, value in (
        ("name", "RnaDataset"),
        ("spatial_units", "micron"),
        ("coordinate_space", "refined-final_global_micron"),
    ):
        found = attrs.get(name)
        if found != value:
            message = _invalid_field(name, repr(value), found)
            raise ReaderFormatError(message)

    names = _strings("gene_names", attrs.get("gene_names"))
    if _unsigned("number_genes", attrs.get("number_genes"), _MAX_WORD) != len(names):
        message = _invalid_field("number_genes", f"the gene_names length {len(names)}", attrs.get("number_genes"))
        raise ReaderFormatError(message)
    words = _unsigned("codeword_count", attrs.get("codeword_count"), _MAX_WORD)
    mapping = _integers("codeword_gene_mapping", attrs.get("codeword_gene_mapping"), words, len(names) - 1)

    if "codeword_gene_names" in attrs:
        declared = _strings("codeword_gene_names", attrs["codeword_gene_names"])
        if declared != tuple(names[index] for index in mapping):
            message = _invalid_field("codeword_gene_names", "names matching codeword_gene_mapping", declared)
            raise ReaderFormatError(message)

    selected: tuple[int, ...] | None = None
    if features is not None:
        counts = Counter(names)
        missing = [feature for feature in features if feature not in counts]
        ambiguous = [feature for feature in features if counts[feature] > 1]
        if missing or ambiguous:
            message = _invalid_field(
                "transcript_feature_names",
                "unique known source feature names",
                f"unknown {missing}, ambiguous {ambiguous}",
            )
            raise ReaderFormatError(message)
        requested = frozenset(features)
        selected = tuple(index for index, name in enumerate(names) if name in requested)

    # Keep one categorical label for repeated names while retaining every native feature index.
    categories = {name: index for index, name in enumerate(dict.fromkeys(names))}
    return _Vocabulary(tuple(categories), tuple(categories[name] for name in names), mapping, selected)


def _tile_directory(root: zarr.Group, grid: zarr.Group) -> tuple[tuple[str, int], ...]:
    """Read the tile directory in source order and reconcile its sizes with the total molecule count."""
    keys = _strings("grid_keys", grid.attrs.get("grid_keys"))
    if len(set(keys)) != len(keys) or any(_TILE_KEY.fullmatch(key) is None for key in keys):
        message = _invalid_field("grid_keys", "unique signed 'x,y' keys", keys)
        raise ReaderFormatError(message)
    sizes = _integers("grid_number_objects", grid.attrs.get("grid_number_objects"), len(keys), _MAX_WORD)
    expected = _unsigned("number_rnas", root.attrs.get("number_rnas"), _MAX_ORDINAL)
    total = sum(sizes)
    if total != expected:
        message = _invalid_field("grid_number_objects", f"tile sizes summing to number_rnas={expected}", total)
        raise ReaderFormatError(message)
    return tuple(zip(keys, sizes, strict=True))


def _feature_totals(grid: zarr.Group, vocabulary: _Vocabulary, total: int) -> tuple[int, ...] | None:
    """Compare optional counts in the archive's raw molecule domain using wide sums."""
    size = len(vocabulary.feature_categories)
    totals = None
    if "codeword_counts" in grid.attrs:
        words = _integers("codeword_counts", grid.attrs["codeword_counts"], len(vocabulary.codeword_features), total)
        if sum(words) != total:
            message = _invalid_field("codeword_counts", f"counts summing to {total}", sum(words))
            raise ReaderFormatError(message)
        aggregated = [0] * size
        for index, count in zip(vocabulary.codeword_features, words, strict=True):
            aggregated[index] += count
        totals = tuple(aggregated)
    if "gene_counts" in grid.attrs:
        genes = _integers("gene_counts", grid.attrs["gene_counts"], size, total)
        if sum(genes) != total or (totals is not None and genes != totals):
            message = _invalid_field("gene_counts", f"counts consistent with codeword_counts and total {total}", genes)
            raise ReaderFormatError(message)
        totals = genes
    return totals


def _check_array(source: zarr.Array[ArrayMetadata], shape: tuple[int, int], dtype: np.dtype[np.generic]) -> None:
    """Check one array header against its expected native shape and dtype."""
    if source.shape != shape or source.dtype != dtype:
        message = _invalid_field(source.path, f"shape {shape} and dtype {dtype}", (source.shape, source.dtype))
        raise ReaderFormatError(message)


def _tile_arrays(tile: zarr.Group, rows: int) -> dict[str, zarr.Array[ArrayMetadata]]:
    """Open the projected arrays and check that they follow the tile's row count."""
    result: dict[str, zarr.Array[ArrayMetadata]] = {}
    for name, dtype, width in TRANSCRIPT_ARRAYS:
        source = array(tile, name)
        _check_array(source, (rows, width), dtype)
        result[name] = source
    return result


def _selected_ranges(
    tile: zarr.Group, rows: int, widths: NDArray[np.int64], selected: tuple[int, ...]
) -> Iterator[tuple[int, int, int]]:
    """Yield nonempty feature intervals after validating the tile's full row offset index."""
    source = array(tile, "gene_offset")
    _check_array(source, (len(widths), 2), np.dtype(np.uint32))

    offsets = np.asarray(source[:], dtype=np.uint32)
    starts, stops = offsets.T
    if (
        int(starts[0]) != 0
        or int(stops[-1]) != rows
        or (starts > stops).any()
        or not np.array_equal(stops[:-1], starts[1:])
    ):
        message = _invalid_field(source.path, f"contiguous half-open intervals covering {rows} rows", offsets)
        raise ReaderFormatError(message)

    # Each partial sum is bounded by the validated signed archive total.
    widths += stops - starts
    for feature in selected:
        start, stop = int(starts[feature]), int(stops[feature])
        if start < stop:
            yield start, stop, feature


def _chunk_layout(sources: dict[str, zarr.Array[ArrayMetadata]]) -> tuple[tuple[int, int], ...]:
    """Describe each array's row chunk height and padded bytes per row."""
    layout: list[tuple[int, int]] = []
    for source in sources.values():
        rows, columns = source.chunks
        padded_width = ((source.shape[1] + columns - 1) // columns) * columns
        layout.append((rows, padded_width * source.dtype.itemsize))
    return tuple(layout)


def _decoded_bytes(ranges: tuple[tuple[int, int], ...], chunks: tuple[tuple[int, int], ...]) -> int:
    """Count the capacity of distinct native chunks touched by each selected array."""
    bytes_read = 0
    for height, bytes_per_row in chunks:
        chunk_end = 0
        for start, stop in ranges:
            first, end = start // height, (stop - 1) // height + 1
            bytes_read += max(0, end - max(first, chunk_end)) * height * bytes_per_row
            chunk_end = end
    return bytes_read


def _window_end(start: int, rows: int, chunks: tuple[tuple[int, int], ...]) -> int:
    """Limit the window by row count and decoded chunk capacity, allowing one oversized chunk set."""
    end = min(rows, start + _MAX_PARTITION_ROWS)
    if _decoded_bytes(((start, end),), chunks) <= _PROJECTED_CHUNK_BYTES:
        return end
    # Even one row can require an oversized set. Use it up to the first changed chunk.
    low = min(end, *((start // height + 1) * height for height, _ in chunks))
    high = end
    while low < high:
        middle = (low + high + 1) // 2
        if _decoded_bytes(((start, middle),), chunks) <= _PROJECTED_CHUNK_BYTES:
            low = middle
        else:
            high = middle - 1
    return low


def _batches(
    ranges: Iterator[tuple[int, int, int]], rows: int, chunks: tuple[tuple[int, int], ...]
) -> Iterator[tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]]:
    """Merge contiguous reads but keep each logical interval's width and feature."""
    spans: list[tuple[int, int]] = []
    expected: list[tuple[int, int]] = []
    boundary = 0
    for first, stop, index in ranges:
        start = first
        while start < stop:
            if start >= boundary:
                if spans:
                    yield tuple(spans), tuple(expected)
                    spans.clear()
                    expected.clear()
                boundary = _window_end(start, rows, chunks)
            end = min(stop, boundary)
            if spans and spans[-1][1] == start:
                spans[-1] = (spans[-1][0], end)
            else:
                spans.append((start, end))
            expected.append((end - start, index))
            start = end
    if spans:
        yield tuple(spans), tuple(expected)


def _tile_slices(
    grid: zarr.Group, directory: tuple[tuple[str, int], ...], vocabulary: _Vocabulary
) -> Iterator[tuple[_TileSlice, int]]:
    """Yield row selections and decoded chunk costs while preserving archive-wide molecule offsets."""
    totals = _feature_totals(grid, vocabulary, sum(rows for _, rows in directory))
    widths = np.zeros(len(vocabulary.feature_categories), dtype=np.int64)
    offset = 0
    for key, rows in directory:
        if rows == 0:
            continue
        tile = group_at(grid, key)
        sources = _tile_arrays(tile, rows)

        if vocabulary.selected is None:
            native = sources["location"].chunks[0]
            size = (_MAX_PARTITION_ROWS // native) * native or _MAX_PARTITION_ROWS
            for first in range(0, rows, size):
                yield _TileSlice(key, rows, offset, ((first, min(rows, first + size)),), ()), 0
        else:
            chunks = _chunk_layout(sources)
            intervals = _selected_ranges(tile, rows, widths, vocabulary.selected)
            for batch, expected in _batches(intervals, rows, chunks):
                yield _TileSlice(key, rows, offset, batch, expected), _decoded_bytes(batch, chunks)
        offset += rows
    if vocabulary.selected is not None and totals is not None and not np.array_equal(widths, totals):
        message = _invalid_field("gene_offset", "widths matching declared feature counts", widths)
        raise ReaderFormatError(message)


def _plan(
    grid: zarr.Group, directory: tuple[tuple[str, int], ...], vocabulary: _Vocabulary
) -> list[tuple[_TileSlice, ...]]:
    """Group projected tile ranges by row count and estimated decoded bytes."""
    partitions: list[tuple[_TileSlice, ...]] = []
    pending: list[_TileSlice] = []
    decoded_total = row_total = 0
    for selection, decoded in _tile_slices(grid, directory, vocabulary):
        if vocabulary.selected is None:
            partitions.append((selection,))
            continue

        rows = selection.length
        if pending and (decoded_total + decoded > _PROJECTED_CHUNK_BYTES or row_total + rows > _MAX_PARTITION_ROWS):
            partitions.append(tuple(pending))
            pending = []
            decoded_total = row_total = 0
        pending.append(selection)
        decoded_total += decoded
        row_total += rows

    if pending:
        partitions.append(tuple(pending))
    return partitions


def _frame(  # noqa: PLR0913, PLR0917, RUF100 - One buffer per value column or coordinate group.
    vocabulary: _Vocabulary,
    coordinates: NDArray[np.float32],
    qv: NDArray[np.float32],
    codewords: NDArray[np.uint32],
    features: NDArray[np.uint32],
    cell_ids: NDArray[np.int64],
    cell_missing: NDArray[np.bool_],
    overlaps: NDArray[np.bool_],
    index: pd.Index,
) -> pd.DataFrame:
    """Build the typed molecule frame with categorical features and nullable packed cell IDs."""
    category_codes = np.asarray(vocabulary.feature_categories, dtype=np.intp)[features]
    return pd.DataFrame(
        {
            "x": coordinates[:, 0],
            "y": coordinates[:, 1],
            "z": coordinates[:, 2],
            "qv": pd.arrays.ArrowExtensionArray(pa.array(qv, type=_ANNOTATION_TYPES["qv"])),
            "codeword": pd.arrays.ArrowExtensionArray(pa.array(codewords, type=_ANNOTATION_TYPES["codeword"])),
            "feature_index": pd.arrays.ArrowExtensionArray(pa.array(features, type=_ANNOTATION_TYPES["feature_index"])),
            _FEATURE_NAME: pd.Categorical.from_codes(category_codes, categories=pd.Index(vocabulary.categories)),
            _CELL_ID: pd.arrays.ArrowExtensionArray(
                pa.array(cell_ids, mask=cell_missing, type=_ANNOTATION_TYPES[_CELL_ID])
            ),
            "overlaps_nucleus": pd.arrays.ArrowExtensionArray(
                pa.array(overlaps, type=_ANNOTATION_TYPES["overlaps_nucleus"])
            ),
        },
        index=index,
        copy=False,
    )


def _empty(vocabulary: _Vocabulary) -> pd.DataFrame:
    """Build the typed empty point frame used as Dask metadata or an empty result."""
    return _frame(
        vocabulary,
        np.empty((0, 3), dtype=np.float32),
        np.empty(0, dtype=np.float32),
        np.empty(0, dtype=np.uint32),
        np.empty(0, dtype=np.uint32),
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.bool_),
        np.empty(0, dtype=np.bool_),
        pd.RangeIndex(0),
    )


def _read_rows[T: np.generic](
    source: zarr.Array[ArrayMetadata], rows: slice | NDArray[np.intp], length: int, dtype: type[T]
) -> NDArray[T]:
    """Read contiguous or indexed tile rows and verify the decoded buffer metadata."""
    values = np.asarray(
        source[rows, :] if isinstance(rows, slice) else source.get_orthogonal_selection((rows, slice(None)))
    )
    if values.shape != (length, source.shape[1]) or values.dtype != dtype:
        message = _invalid_field(
            source.path, f"{length} selected rows of dtype {np.dtype(dtype)}", (values.shape, values.dtype)
        )
        raise ReaderFormatError(message)
    # The decoded dtype check establishes T, which Zarr does not carry in its array type.
    return cast("NDArray[T]", values)


def _read_tile(
    tile: zarr.Group, partition: _TileSlice, vocabulary: _Vocabulary, cell_ids: pd.Index | None
) -> pd.DataFrame:
    """Decode and validate selected molecules, retaining their original row ordinals.

    Within a borrowed tile, check feature intervals against decoded
    codewords and assigned IDs against the complete population when
    available. Unassigned molecules keep their rows with a missing cell
    ID. Return an in-memory frame independent of the archive.
    """
    # Select tile-local rows while retaining archive-wide ordinals as the point index.
    rows: slice | NDArray[np.intp]
    index: pd.Index
    length = partition.length
    if len(partition.ranges) == 1:
        start, stop = partition.ranges[0]
        rows = slice(start, stop)
        index = pd.RangeIndex(partition.offset + start, partition.offset + stop)
    else:
        positions = chain.from_iterable(range(start, stop) for start, stop in partition.ranges)
        rows = np.fromiter(positions, dtype=np.intp, count=length)
        index = pd.Index(rows.astype(np.int64, copy=False) + partition.offset)

    sources = _tile_arrays(tile, partition.tile_rows)
    coordinates = _read_rows(sources["location"], rows, length, np.float32)
    qv = np.asarray(_read_rows(sources["quality_score"], rows, length, np.float16)[:, 0], dtype=np.float32)
    codewords = _read_rows(sources["codeword_identity"], rows, length, np.uint32)[:, 0]
    cells = _read_rows(sources[_CELL_ID], rows, length, np.uint32)
    overlaps = _read_rows(sources["overlaps_nucleus"], rows, length, np.uint8)[:, 0]

    for name, values in (("location", coordinates), ("quality_score", qv)):
        if not np.isfinite(values).all():
            message = _invalid_field(f"grid/{partition.tile}/{name}", "finite values", "a nonfinite value")
            raise ReaderFormatError(message)
    if (overlaps > 1).any():
        message = _invalid_field(
            f"grid/{partition.tile}/overlaps_nucleus", "flags 0 or 1", "a flag outside that domain"
        )
        raise ReaderFormatError(message)

    if (codewords >= len(vocabulary.codeword_features)).any():
        message = _invalid_field(
            f"grid/{partition.tile}/codeword_identity", "known codes", "a code outside the vocabulary"
        )
        raise ReaderFormatError(message)

    features = np.asarray(vocabulary.codeword_features, dtype=np.uint32)[codewords]
    first = 0
    for width, feature in partition.expected:
        if (features[first : first + width] != feature).any():
            message = _invalid_field(
                f"grid/{partition.tile}/gene_offset",
                f"feature index {feature} in its interval",
                "inconsistent codeword",
            )
            raise ReaderFormatError(message)
        first += width

    packed = pack_ids(cells)
    unassigned = packed == -1
    if cell_ids is not None:
        assigned = packed[~unassigned]
        unknown = cell_ids.get_indexer(assigned) < 0
        if unknown.any():
            message = _invalid_field(
                f"grid/{partition.tile}/cell_id", "assigned cells in the complete population", assigned[unknown][:5]
            )
            raise ReaderFormatError(message)

    return _frame(vocabulary, coordinates, qv, codewords, features, packed, unassigned, overlaps != 0, index)


def _read_partition(
    archive: _Archive, slices: tuple[_TileSlice, ...], vocabulary: _Vocabulary, cell_ids: pd.Index | None
) -> pd.DataFrame:
    """Reopen the ZIP once for a planned partition and close it after decoding its tile slices."""
    identity = SourceIdentity("atera", "transcripts", archive.version)
    if len(slices) == 1:
        selection = slices[0]
        with (
            open_group(archive.path, version=archive.version, path=f"grid/{selection.tile}") as (tile, _),
            reading_arrays(identity, archive.path),
        ):
            return _read_tile(tile, selection, vocabulary, cell_ids)
    with (
        open_group(archive.path, version=archive.version, path="grid") as (grid, _),
        reading_arrays(identity, archive.path),
    ):
        frames = [_read_tile(group_at(grid, part.tile), part, vocabulary, cell_ids) for part in slices]
    return pd.concat(frames)


def read_transcripts(
    artifact: ArtifactFile, *, features: tuple[str, ...] | None, cell_ids: pd.Index | None = None
) -> tuple[dd.DataFrame, str]:
    """Return lazy points in global micrometres and the archive version.

    Parameters
    ----------
    artifact
        Validated path to the native Atera transcript ZIP.
    features
        Exact source feature names, or ``None`` for every decoded row.
    cell_ids
        Complete independent cell population when counts or segmentation participate.

    Returns
    -------
    dask.dataframe.DataFrame
        Points with float32 XYZ, float32 quality score, uint32 codeword and
        feature index, categorical feature name, nullable packed int64 cell ID
        and boolean nucleus overlap. The index is the ordinal in the archive's
        tile order and stays stable under feature projection.
    str
        Format version declared by the transcript archive.

    Notes
    -----
    Construction reads headers and, for selected features, small per-tile
    offset tables. Every delayed read opens and closes its own ZIP and decodes
    bounded row spans. For feature projections, small ranges can share
    a task across tiles. Decoded bytes are a target because even one
    row can require larger source chunks. Codes, coordinates, quality,
    assignments and overlap flags are checked when the rows are computed.
    """
    with (
        open_group(artifact) as (root, version),
        reading_arrays(SourceIdentity("atera", "transcripts", version), artifact),
    ):
        archive = _Archive(artifact, version)
        vocabulary = _read_vocabulary(root, features)
        grid = group_at(root, "grid")
        partitions = _plan(grid, _tile_directory(root, grid), vocabulary)

    meta = _empty(vocabulary)
    if partitions:
        shared_vocabulary = dask.delayed(vocabulary, pure=True)
        population = dask.delayed(cell_ids, pure=True) if cell_ids is not None else None
        parts = [dask.delayed(_read_partition)(archive, part, shared_vocabulary, population) for part in partitions]
        divisions = (*(part[0].first for part in partitions), partitions[-1][-1].last)
        frame = dd.from_delayed(parts, meta=meta, divisions=divisions)
    else:
        frame = dd.from_pandas(meta, npartitions=1)

    with reading(SourceIdentity("atera", "transcripts", version), artifact):
        points = parse_transcript_points(
            frame,
            axes="xyz",
            feature_key=_FEATURE_NAME,
            instance_key=_CELL_ID,
            transformations={"global": Identity()},
        )
    return points, version


def transcript_batches(artifact: ArtifactFile) -> Generator[tuple[str, pd.DataFrame]]:
    """Stream complete tile ranges for export, using one ID convention throughout the ROI.

    Native bundles can omit molecule IDs. Use archive-wide ordinals unless
    every populated tile declares the optional uint64 ID array.
    """
    with (
        open_group(artifact) as (root, version),
        reading_arrays(SourceIdentity("atera", "transcripts", version), artifact),
    ):
        vocabulary = _read_vocabulary(root, None)
        grid = group_at(root, "grid")
        directory = _tile_directory(root, grid)
        stored_ids = all("id" in group_at(grid, key) for key, size in directory if size)
        for part, _ in _tile_slices(grid, directory, vocabulary):
            tile = group_at(grid, part.tile)
            frame = _read_tile(tile, part, vocabulary, None)
            if stored_ids:
                ids = array(tile, "id")
                _check_array(ids, (part.tile_rows, 1), np.dtype(np.uint64))
                start, stop = part.ranges[0]
                frame.index = pd.Index(_read_rows(ids, slice(start, stop), part.length, np.uint64)[:, 0])
            yield part.tile, frame
