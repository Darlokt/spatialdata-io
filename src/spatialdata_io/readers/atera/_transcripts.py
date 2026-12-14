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
from spatialdata.models import PointsModel
from spatialdata.transformations import Identity

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.points import require_known_categories, suppress_points_index_warning
from spatialdata_io.readers.atera._archive import array, group_at, open_group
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

_AXES = ("x", "y", "z")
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

    def error(self, name: str, *, expected: str, value: object) -> ReaderFormatError:
        """Build a schema error naming the member, the native format and the archive."""
        return ReaderFormatError(
            context=ReaderErrorContext("atera", "transcripts", self.version),
            path=self.path,
            expected=f"{name} to contain {expected}",
            found=repr(value)[:180],
        )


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


def _strings(archive: _Archive, name: str, values: JSON) -> tuple[str, ...]:
    """Validate an ordered JSON list of nonempty text values."""
    if not isinstance(values, list):
        raise archive.error(name, expected="a list of nonempty strings", value=type(values).__name__)
    checked: list[str] = []
    for item in values:
        if not isinstance(item, str) or not item:
            raise archive.error(name, expected="nonempty strings", value=item)
        checked.append(item)
    return tuple(checked)


def _unsigned(archive: _Archive, name: str, value: JSON, maximum: int) -> int:
    """Read a JSON integer within the given nonnegative range."""
    if type(value) is not int or not 0 <= value <= maximum:
        raise archive.error(name, expected=f"an integer from 0 to {maximum}", value=value)
    return value


def _integers(archive: _Archive, name: str, values: JSON, length: int, maximum: int) -> tuple[int, ...]:
    """Validate a fixed-length JSON sequence of bounded nonnegative integers."""
    if not isinstance(values, list) or len(values) != length:
        raise archive.error(name, expected=f"a list of {length} nonnegative integers", value=values)
    return tuple(_unsigned(archive, name, value, maximum) for value in values)


def _read_vocabulary(root: zarr.Group, archive: _Archive, features: tuple[str, ...] | None) -> _Vocabulary:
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
            raise archive.error(name, expected=repr(value), value=found)

    names = _strings(archive, "gene_names", attrs.get("gene_names"))
    if _unsigned(archive, "number_genes", attrs.get("number_genes"), _MAX_WORD) != len(names):
        raise archive.error(
            name="number_genes", expected=f"the gene_names length {len(names)}", value=attrs.get("number_genes")
        )
    words = _unsigned(archive, "codeword_count", attrs.get("codeword_count"), _MAX_WORD)
    mapping = _integers(archive, "codeword_gene_mapping", attrs.get("codeword_gene_mapping"), words, len(names) - 1)

    if "codeword_gene_names" in attrs:
        declared = _strings(archive, "codeword_gene_names", attrs["codeword_gene_names"])
        if declared != tuple(names[index] for index in mapping):
            raise archive.error(
                name="codeword_gene_names", expected="names matching codeword_gene_mapping", value=declared
            )

    selected: tuple[int, ...] | None = None
    if features is not None:
        counts = Counter(names)
        missing = [feature for feature in features if feature not in counts]
        ambiguous = [feature for feature in features if counts[feature] > 1]
        if missing or ambiguous:
            raise archive.error(
                name="transcript_feature_names",
                expected="unique known source feature names",
                value=f"unknown {missing}, ambiguous {ambiguous}",
            )
        requested = frozenset(features)
        selected = tuple(index for index, name in enumerate(names) if name in requested)

    # Keep one categorical label for repeated names while retaining every native feature index.
    categories = {name: index for index, name in enumerate(dict.fromkeys(names))}
    return _Vocabulary(tuple(categories), tuple(categories[name] for name in names), mapping, selected)


def _tile_directory(root: zarr.Group, grid: zarr.Group, archive: _Archive) -> tuple[tuple[str, int], ...]:
    """Read the tile directory in source order and reconcile its sizes with the total molecule count."""
    keys = _strings(archive, "grid_keys", grid.attrs.get("grid_keys"))
    if len(set(keys)) != len(keys) or any(_TILE_KEY.fullmatch(key) is None for key in keys):
        raise archive.error(name="grid_keys", expected="unique signed 'x,y' keys", value=keys)
    sizes = _integers(archive, "grid_number_objects", grid.attrs.get("grid_number_objects"), len(keys), _MAX_WORD)
    expected = _unsigned(archive, "number_rnas", root.attrs.get("number_rnas"), _MAX_ORDINAL)
    total = sum(sizes)
    if total != expected:
        raise archive.error(
            name="grid_number_objects", expected=f"tile sizes summing to number_rnas={expected}", value=total
        )
    return tuple(zip(keys, sizes, strict=True))


def _feature_totals(grid: zarr.Group, archive: _Archive, vocabulary: _Vocabulary, total: int) -> tuple[int, ...] | None:
    """Compare optional counts in the archive's raw molecule domain using wide sums."""
    size = len(vocabulary.feature_categories)
    totals = None
    if "codeword_counts" in grid.attrs:
        words = _integers(
            archive, "codeword_counts", grid.attrs["codeword_counts"], len(vocabulary.codeword_features), total
        )
        if sum(words) != total:
            raise archive.error(name="codeword_counts", expected=f"counts summing to {total}", value=sum(words))
        aggregated = [0] * size
        for index, count in zip(vocabulary.codeword_features, words, strict=True):
            aggregated[index] += count
        totals = tuple(aggregated)
    if "gene_counts" in grid.attrs:
        genes = _integers(archive, "gene_counts", grid.attrs["gene_counts"], size, total)
        if sum(genes) != total or (totals is not None and genes != totals):
            raise archive.error(
                name="gene_counts", expected=f"counts consistent with codeword_counts and total {total}", value=genes
            )
        totals = genes
    return totals


def _check_array(
    source: zarr.Array[ArrayMetadata], archive: _Archive, shape: tuple[int, int], dtype: np.dtype[np.generic]
) -> None:
    """Check one array header against its expected native shape and dtype."""
    if source.shape != shape or source.dtype != dtype:
        raise archive.error(
            source.path, expected=f"shape {shape} and dtype {dtype}", value=(source.shape, source.dtype)
        )


def _tile_arrays(tile: zarr.Group, rows: int, archive: _Archive) -> dict[str, zarr.Array[ArrayMetadata]]:
    """Open the projected arrays and check that they follow the tile's row count."""
    result: dict[str, zarr.Array[ArrayMetadata]] = {}
    for name, dtype, width in TRANSCRIPT_ARRAYS:
        source = array(tile, name)
        _check_array(source, archive, (rows, width), dtype)
        result[name] = source
    return result


def _selected_ranges(
    tile: zarr.Group, rows: int, widths: NDArray[np.int64], selected: tuple[int, ...], archive: _Archive
) -> Iterator[tuple[int, int, int]]:
    """Yield nonempty feature intervals after validating the tile's full row offset index."""
    source = array(tile, "gene_offset")
    _check_array(source, archive, (len(widths), 2), np.dtype(np.uint32))

    offsets = np.asarray(source[:], dtype=np.uint32)
    starts, stops = offsets.T
    if (
        int(starts[0]) != 0
        or int(stops[-1]) != rows
        or (starts > stops).any()
        or not np.array_equal(stops[:-1], starts[1:])
    ):
        raise archive.error(source.path, expected=f"contiguous half-open intervals covering {rows} rows", value=offsets)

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
    grid: zarr.Group, directory: tuple[tuple[str, int], ...], vocabulary: _Vocabulary, archive: _Archive
) -> Iterator[tuple[_TileSlice, int]]:
    """Yield row selections and decoded chunk costs while preserving archive-wide molecule offsets."""
    totals = _feature_totals(grid, archive, vocabulary, sum(rows for _, rows in directory))
    widths = np.zeros(len(vocabulary.feature_categories), dtype=np.int64)
    offset = 0
    for key, rows in directory:
        if rows == 0:
            continue
        tile = group_at(grid, key)
        sources = _tile_arrays(tile, rows, archive)

        if vocabulary.selected is None:
            native = sources["location"].chunks[0]
            size = (_MAX_PARTITION_ROWS // native) * native or _MAX_PARTITION_ROWS
            for first in range(0, rows, size):
                yield _TileSlice(key, rows, offset, ((first, min(rows, first + size)),), ()), 0
        else:
            chunks = _chunk_layout(sources)
            intervals = _selected_ranges(tile, rows, widths, vocabulary.selected, archive)
            for batch, expected in _batches(intervals, rows, chunks):
                yield _TileSlice(key, rows, offset, batch, expected), _decoded_bytes(batch, chunks)
        offset += rows
    if vocabulary.selected is not None and totals is not None and not np.array_equal(widths, totals):
        raise archive.error(name="gene_offset", expected="widths matching declared feature counts", value=widths)


def _plan(
    grid: zarr.Group, directory: tuple[tuple[str, int], ...], vocabulary: _Vocabulary, archive: _Archive
) -> list[tuple[_TileSlice, ...]]:
    """Group projected tile ranges by row count and estimated decoded bytes."""
    partitions: list[tuple[_TileSlice, ...]] = []
    pending: list[_TileSlice] = []
    decoded_total = row_total = 0
    for selection, decoded in _tile_slices(grid, directory, vocabulary, archive):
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
    source: zarr.Array[ArrayMetadata], rows: slice | NDArray[np.intp], length: int, archive: _Archive, dtype: type[T]
) -> NDArray[T]:
    """Read contiguous or indexed tile rows and verify the decoded buffer metadata."""
    values = np.asarray(
        source[rows, :] if isinstance(rows, slice) else source.get_orthogonal_selection((rows, slice(None)))
    )
    if values.shape != (length, source.shape[1]) or values.dtype != dtype:
        raise archive.error(
            source.path,
            expected=f"{length} selected rows of dtype {np.dtype(dtype)}",
            value=(values.shape, values.dtype),
        )
    # The decoded dtype check establishes T, which Zarr does not carry in its array type.
    return cast("NDArray[T]", values)


def _read_tile(
    archive: _Archive, tile: zarr.Group, partition: _TileSlice, vocabulary: _Vocabulary, cell_ids: pd.Index | None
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

    sources = _tile_arrays(tile, partition.tile_rows, archive)
    coordinates = _read_rows(sources["location"], rows, length, archive, np.float32)
    qv = np.asarray(_read_rows(sources["quality_score"], rows, length, archive, np.float16)[:, 0], dtype=np.float32)
    codewords = _read_rows(sources["codeword_identity"], rows, length, archive, np.uint32)[:, 0]
    cells = _read_rows(sources[_CELL_ID], rows, length, archive, np.uint32)
    overlaps = _read_rows(sources["overlaps_nucleus"], rows, length, archive, np.uint8)[:, 0]

    for name, values in (("location", coordinates), ("quality_score", qv)):
        if not np.isfinite(values).all():
            raise archive.error(
                name=f"grid/{partition.tile}/{name}", expected="finite values", value="a nonfinite value"
            )
    if (overlaps > 1).any():
        raise archive.error(
            name=f"grid/{partition.tile}/overlaps_nucleus", expected="flags 0 or 1", value="a flag outside that domain"
        )

    if (codewords >= len(vocabulary.codeword_features)).any():
        raise archive.error(
            name=f"grid/{partition.tile}/codeword_identity",
            expected="known codes",
            value="a code outside the vocabulary",
        )

    features = np.asarray(vocabulary.codeword_features, dtype=np.uint32)[codewords]
    first = 0
    for width, feature in partition.expected:
        if (features[first : first + width] != feature).any():
            raise archive.error(
                name=f"grid/{partition.tile}/gene_offset",
                expected=f"feature index {feature} in its interval",
                value="inconsistent codeword",
            )
        first += width

    packed = pack_ids(cells)
    unassigned = packed == -1
    if cell_ids is not None:
        assigned = packed[~unassigned]
        unknown = cell_ids.get_indexer(assigned) < 0
        if unknown.any():
            raise archive.error(
                name=f"grid/{partition.tile}/cell_id",
                expected="assigned cells in the complete population",
                value=assigned[unknown][:5],
            )

    return _frame(vocabulary, coordinates, qv, codewords, features, packed, unassigned, overlaps != 0, index)


def _read_partition(
    archive: _Archive, slices: tuple[_TileSlice, ...], vocabulary: _Vocabulary, cell_ids: pd.Index | None
) -> pd.DataFrame:
    """Reopen the ZIP once for a planned partition and close it after decoding its tile slices."""
    if len(slices) == 1:
        selection = slices[0]
        with open_group(archive.path, version=archive.version, path=f"grid/{selection.tile}") as (tile, _):
            return _read_tile(archive, tile, selection, vocabulary, cell_ids)
    with open_group(archive.path, version=archive.version, path="grid") as (grid, _):
        frames = [_read_tile(archive, group_at(grid, part.tile), part, vocabulary, cell_ids) for part in slices]
    return pd.concat(frames)


def read_transcripts(
    artifact: ArtifactFile, *, features: tuple[str, ...] | None, cell_ids: pd.Index | None = None
) -> dd.DataFrame:
    """Return lazy points in global micrometres with source-order row ordinals.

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

    Notes
    -----
    Construction reads headers and, for selected features, small per-tile
    offset tables. Every delayed read opens and closes its own ZIP and decodes
    bounded row spans. For feature projections, small ranges can share
    a task across tiles. Decoded bytes are a target because even one
    row can require larger source chunks. Codes, coordinates, quality,
    assignments and overlap flags are checked when the rows are computed.
    """
    with open_group(artifact) as (root, version):
        archive = _Archive(artifact, version)
        vocabulary = _read_vocabulary(root, archive, features)
        grid = group_at(root, "grid")
        partitions = _plan(grid, _tile_directory(root, grid, archive), vocabulary, archive)

    meta = _empty(vocabulary)
    if partitions:
        shared_vocabulary = dask.delayed(vocabulary, pure=True)
        population = dask.delayed(cell_ids, pure=True) if cell_ids is not None else None
        parts = [dask.delayed(_read_partition)(archive, part, shared_vocabulary, population) for part in partitions]
        divisions = (*(part[0].first for part in partitions), partitions[-1][-1].last)
        frame = dd.from_delayed(parts, meta=meta, divisions=divisions)
    else:
        frame = dd.from_pandas(meta, npartitions=1)

    require_known_categories(
        frame[_FEATURE_NAME], context=ReaderErrorContext("atera", "transcripts", version), path=artifact
    )
    with suppress_points_index_warning():
        return PointsModel.parse(
            frame,
            coordinates={axis: axis for axis in _AXES},
            feature_key=_FEATURE_NAME,
            instance_key=_CELL_ID,
            transformations={"global": Identity()},
            sort=False,
        )


def transcript_batches(artifact: ArtifactFile) -> Generator[tuple[str, pd.DataFrame]]:
    """Stream complete tile ranges for export, using one ID convention throughout the ROI.

    Native bundles can omit molecule IDs. Use archive-wide ordinals unless
    every populated tile declares the optional uint64 ID array.
    """
    with open_group(artifact) as (root, version):
        archive = _Archive(artifact, version)
        vocabulary = _read_vocabulary(root, archive, None)
        grid = group_at(root, "grid")
        directory = _tile_directory(root, grid, archive)
        stored_ids = all("id" in group_at(grid, key) for key, size in directory if size)
        for part, _ in _tile_slices(grid, directory, vocabulary, archive):
            tile = group_at(grid, part.tile)
            frame = _read_tile(archive, tile, part, vocabulary, None)
            if stored_ids:
                ids = array(tile, "id")
                _check_array(ids, archive, (part.tile_rows, 1), np.dtype(np.uint64))
                start, stop = part.ranges[0]
                frame.index = pd.Index(_read_rows(ids, slice(start, stop), part.length, archive, np.uint64)[:, 0])
            yield part.tile, frame
