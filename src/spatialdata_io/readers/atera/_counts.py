"""Read Atera cell-by-feature expression from compressed sparse AnnData slots.

``cell_feature_matrix.zarr.zip`` declares ``matrix_properties.major_axis`` as
``cell``. Its CSR ``X/indptr`` indexes cell-row spans of ``X/data`` and
``X/indices``. ``csc_cell_feature_matrix.zarr.zip`` declares ``feature`` and
its CSC pointers index feature columns. Both store the same ``X`` shape,
``(num_cells, num_features)``, which must agree with their axis annotations.

In the observed 0.1 archives the axes retain the same logical order in both
encodings. Validate ordered barcodes, signed packed cell IDs, feature IDs,
compressed orientation and count dtype before reading CSC. Only explicit ID
and control-type projections without a row query use the optional column
index. The primary ZIP stays open while the reader reconciles cells and
gathers selected annotations.

A full CSR read fills the result in bounded batches. For projections, count
retained entries before allocating the final buffers. Use slices for dense
runs and gather scattered entries in one request per batch. Check every
selected CSR row for duplicate coordinates before filtering its columns. The owned
canonical CSR array keeps native integer values and source axis order after
both stores close.

References
----------
- `10x Genomics, Cell-feature matrix Zarr output
  <https://www.10xgenomics.com/support/jp/software/atera-onboard-analysis/latest/analysis/output-zarr-cfmatrix>`_
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import zarr
from scipy.sparse import csc_array, csr_array

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.table.sparse import as_csr_array
from spatialdata_io.readers.atera._archive import array, array_values, checked_array, group_at, matrix_error, open_group
from spatialdata_io.readers.atera._schemas import (
    ANNDATA_ENCODING,
    ARRAY_ENCODING,
    CATEGORICAL_ENCODING,
    CSC_ENCODING,
    CSR_ENCODING,
    STRING_ARRAY_ENCODING,
    TABLE_OBS_REQUIRED,
    TABLE_VAR_REQUIRED,
    FrameSource,
    anndata_encoding,
    category_arrays,
    cell_index,
    frame_source,
    validate_strings,
)
from spatialdata_io.readers.atera._version import matrix_version

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator
    from typing import Literal

    from numpy.typing import NDArray
    from zarr.core.metadata import ArrayMetadata

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.atera._layout import CountSource, TableQuery

type _Index = np.int32 | np.int64
_NNZ_BATCH = 1_048_576
_ROW_BATCH = 65_536


@dataclass(frozen=True, slots=True)
class MatrixSource:
    """The validated buffers scoped to an open matrix archive."""

    artifact: ArtifactFile
    shape: tuple[int, int]
    data: zarr.Array[ArrayMetadata]
    indices: zarr.Array[ArrayMetadata]
    pointers: NDArray[np.int64]
    axis: Literal["cell", "feature"]

    @property
    def dtype(self) -> np.dtype[np.integer]:
        """Native-endian count dtype."""
        # read_matrix_source validates the declared integer dtype.
        return cast("np.dtype[np.integer]", self.data.dtype.newbyteorder("="))

    @property
    def minor_size(self) -> int:
        """Number of minor-axis positions in storage order."""
        return self.shape[1] if self.axis == "cell" else self.shape[0]


def read_matrix_source(
    root: zarr.Group, artifact: ArtifactFile, shape: tuple[int, int], *, axis: Literal["cell", "feature"]
) -> MatrixSource:
    """Check matrix encoding, exact shape, integer metadata and pointer bounds.

    The shape always follows cell and feature order. A CSC archive
    indexes features through its pointers, while CSR indexes cells.
    Materialize the pointer array and borrow the values and index arrays
    until the caller closes the archive.
    """
    properties = root.attrs.get("matrix_properties")
    if not _matches_matrix_properties(properties, axis, shape):
        raise matrix_error(
            artifact,
            found="matrix_properties inconsistent with matrix axes",
            expected=f"major axis {axis!r}, shape {shape}",
        )

    group = group_at(root, "X")
    encoding = CSR_ENCODING if axis == "cell" else CSC_ENCODING
    stored_encoding = anndata_encoding(group)
    array_shape = group.attrs.get("shape")
    if (
        stored_encoding != encoding
        or not isinstance(array_shape, list)
        or any(type(value) is not int for value in array_shape)
        or array_shape != list(shape)
    ):
        raise matrix_error(
            artifact,
            found=f"X encoding {stored_encoding!r} and shape {array_shape!r}",
            expected=f"{encoding!r} with shape {shape}",
        )

    data, indices, indptr = (array(group, name) for name in ("data", "indices", "indptr"))
    for node in (data, indices, indptr):
        stored_encoding = anndata_encoding(node)
        if stored_encoding != ARRAY_ENCODING or node.ndim != 1 or node.dtype.kind not in "iu":
            raise matrix_error(
                artifact,
                found=f"{node.path} with shape {node.shape}, dtype {node.dtype} and encoding {stored_encoding!r}",
                expected="a one-dimensional integer AnnData array (0.2.0)",
            )

    major_size, minor_size = shape if axis == "cell" else shape[::-1]
    if data.shape != indices.shape or indptr.shape != (major_size + 1,):
        raise matrix_error(
            artifact,
            found=f"X/data {data.shape}, X/indices {indices.shape}, and X/indptr {indptr.shape}",
            expected=f"equal data and index lengths and {major_size + 1} indptr entries",
        )

    pointers = np.asarray(indptr[:])
    if pointers[0] != 0 or pointers[-1] != data.shape[0] or np.any(pointers[1:] < pointers[:-1]):
        raise matrix_error(
            artifact, found="invalid X/indptr", expected=f"nondecreasing pointers from 0 to {data.shape[0]}"
        )
    if np.any(np.diff(pointers) > minor_size):
        raise matrix_error(
            artifact,
            found="X/indptr span would contain duplicate coordinates",
            expected=f"at most {minor_size} distinct entries per compressed slice",
        )
    return MatrixSource(artifact, shape, data, indices, pointers.astype(np.int64, copy=False), axis)


def _matches_matrix_properties(properties: object, axis: Literal["cell", "feature"], shape: tuple[int, int]) -> bool:
    """Compare the declared major axis and integer dimensions with the annotation axes."""
    if not isinstance(properties, dict) or properties.get("major_axis") != axis:
        return False
    counts = properties.get("num_cells"), properties.get("num_features")
    return all(type(value) is int for value in counts) and counts == shape


def _indices(source: MatrixSource, entries: slice | NDArray[np.int64]) -> NDArray[np.integer]:
    """Read a compressed span and check its minor-axis indices before any narrowing cast."""
    values = np.asarray(source.indices.oindex[entries])
    if values.size and (values.min() < 0 or values.max() >= source.minor_size):
        raise matrix_error(
            source.artifact, found="out-of-range X/indices", expected=f"indices in [0, {source.minor_size})"
        )
    return values


def _counts(source: MatrixSource, entries: slice | NDArray[np.int64]) -> NDArray[np.integer]:
    """Read a count span at its native integer width and reject negative entries."""
    values = np.asarray(source.data.oindex[entries])
    if values.min(initial=0) < 0:
        raise matrix_error(source.artifact, found="negative X/data", expected="nonnegative integer counts")
    return values


def _index_dtype(shape: tuple[int, int], nnz: int) -> np.dtype[_Index]:
    """Choose the smallest SciPy index width that can represent the shape and nonzero count."""
    return np.dtype(np.int32 if max(*shape, nnz) <= np.iinfo(np.int32).max else np.int64)


def _check_unique(matrix: csr_array | csc_array, source: MatrixSource) -> None:
    """Sort compressed slices in place and reject duplicate cell-feature coordinates."""
    matrix.sort_indices()
    if not matrix.has_canonical_format:
        raise matrix_error(source.artifact, found="duplicate X coordinates", expected="one entry per cell-feature pair")


def _row_batches(pointers: NDArray[np.int64]) -> Iterator[tuple[int, int]]:
    """Yield complete CSR row spans within the row and entry limits, allowing one oversized row."""
    start = 0
    while start < len(pointers) - 1:
        limit = int(np.searchsorted(pointers, int(pointers[start]) + _NNZ_BATCH, side="right")) - 1
        stop = min(start + _ROW_BATCH, max(start + 1, limit))
        yield start, stop
        start = stop


def _check_batch_indices(indices: NDArray[np.integer], pointers: NDArray[np.int64], source: MatrixSource) -> None:
    """Check all source coordinates before projection can hide duplicates."""
    compare = indices[1:] <= indices[:-1]
    interior = pointers[1:-1] - 1
    compare[interior[(interior >= 0) & (interior < len(compare))]] = False
    # Native matrices usually already sort within each compressed slice. A
    # differently ordered valid slice is accepted, but repetition still fails.
    if np.any(compare):
        rows = np.unique(np.searchsorted(pointers, np.flatnonzero(compare), side="right") - 1)
        for row in rows:
            start, stop = pointers[row], pointers[row + 1]
            if np.unique(indices[start:stop]).size != stop - start:
                raise matrix_error(
                    source.artifact, found="duplicate X coordinates", expected="one entry per cell-feature pair"
                )


def _read_csr(source: MatrixSource) -> csr_array:
    """Fill the full CSR buffers in bounded reads and check that all coordinates are unique."""
    nnz = int(source.pointers[-1])
    dtype = _index_dtype(source.shape, nnz)
    indices = np.empty(nnz, dtype=dtype)
    values = np.empty(nnz, dtype=source.dtype)
    for start in range(0, nnz, _NNZ_BATCH):
        stop = min(start + _NNZ_BATCH, nnz)
        indices[start:stop] = _indices(source, slice(start, stop))
        values[start:stop] = _counts(source, slice(start, stop))

    result = csr_array((values, indices, source.pointers.astype(dtype, copy=False)), shape=source.shape, copy=False)
    _check_unique(result, source)
    return result


def _row_entries(
    pointers: NDArray[np.int64], rows: NDArray[np.intp] | None, start: int, stop: int
) -> slice | NDArray[np.int64]:
    """Return a slice for contiguous CSR rows or the stored entry indices for scattered rows."""
    if rows is None:
        return slice(int(pointers[start]), int(pointers[stop]))
    batch = rows[start:stop]
    if batch[-1] - batch[0] == len(batch) - 1:
        return slice(int(pointers[batch[0]]), int(pointers[batch[-1] + 1]))
    starts = pointers[batch]
    sizes = pointers[batch + 1] - starts
    # Within each packed row the distance to the native entry index is constant.
    offsets = starts - (np.cumsum(sizes) - sizes)
    entries = np.repeat(offsets, sizes)
    entries += np.arange(len(entries), dtype=np.int64)
    return entries


def _project_csr(source: MatrixSource, selected: NDArray[np.intp] | None, rows: NDArray[np.intp] | None) -> csr_array:
    """Project selected rows and features through the native CSR in two bounded passes.

    Row and column positions refer to the original axes. Validate all
    entries of each selected row before counting retained columns, so a
    feature projection cannot hide duplicate source coordinates. Return
    an owned, sorted CSR array in the selected axis order.
    """
    pointers = source.pointers
    if rows is not None:
        pointers = np.concatenate(([0], np.cumsum(pointers[rows + 1] - pointers[rows])))

    column_map = None
    if selected is not None:
        column_map = np.full(source.shape[1], -1, dtype=np.intp)
        column_map[selected] = np.arange(len(selected), dtype=np.intp)
    shape = (source.shape[0] if rows is None else len(rows), source.shape[1] if selected is None else len(selected))

    # Count retained entries per row before allocating exact-size output buffers.
    output_pointers = np.empty(shape[0] + 1, dtype=np.int64)
    output_pointers[0] = 0
    for start, stop in _row_batches(pointers):
        entries = _row_entries(source.pointers, rows, start, stop)
        indices = _indices(source, entries)
        local_pointers = pointers[start : stop + 1] - pointers[start]
        _check_batch_indices(indices, local_pointers, source)
        if column_map is None:
            output_pointers[start + 1 : stop + 1] = output_pointers[start] + local_pointers[1:]
            continue
        kept = np.empty(len(indices) + 1, dtype=np.int64)
        kept[0] = 0
        np.cumsum(column_map[indices] >= 0, out=kept[1:])
        output_pointers[start + 1 : stop + 1] = output_pointers[start] + kept[local_pointers[1:]]

    nnz = int(output_pointers[-1])
    dtype = _index_dtype(shape, nnz)
    values = np.empty(nnz, dtype=source.dtype)
    indices = np.empty(nnz, dtype=dtype)
    for start, stop in _row_batches(pointers):
        entries = _row_entries(source.pointers, rows, start, stop)
        destination = slice(int(output_pointers[start]), int(output_pointers[stop]))
        native = np.asarray(source.indices.oindex[entries])
        if column_map is None:
            indices[destination] = native
            values[destination] = _counts(source, entries)
            continue
        columns = column_map[native]
        keep = columns >= 0
        indices[destination] = columns[keep]
        values[destination] = _counts(source, entries)[keep]

    result = csr_array((values, indices, output_pointers.astype(dtype, copy=False)), shape=shape, copy=False)
    result.sort_indices()
    return result


def _project_csc(source: MatrixSource, selected: NDArray[np.intp] | None) -> csr_array:
    """Read contiguous runs of selected feature columns and convert the result to CSR."""
    if selected is None:
        source_starts, source_stops = source.pointers[:-1], source.pointers[1:]
    else:
        source_starts, source_stops = source.pointers[selected], source.pointers[selected + 1]

    pointers = np.empty(len(source_starts) + 1, dtype=np.int64)
    pointers[0] = 0
    np.cumsum(source_stops - source_starts, out=pointers[1:])
    nnz = int(pointers[-1])
    shape = (source.shape[0], len(source_starts))
    dtype = _index_dtype(shape, nnz)
    values = np.empty(nnz, dtype=source.dtype)
    indices = np.empty(nnz, dtype=dtype)

    # Coalesce column spans when their stored entries touch, including across empty columns.
    starts = np.concatenate(([0], np.flatnonzero(source_starts[1:] != source_stops[:-1]) + 1))
    stops = np.concatenate((starts[1:], [len(source_starts)]))
    for first_col, last_col in zip(starts, stops, strict=True):
        begin, end = int(source_starts[first_col]), int(source_stops[last_col - 1])
        for start in range(begin, end, _NNZ_BATCH):
            stop = min(start + _NNZ_BATCH, end)
            target = int(pointers[first_col]) + start - begin
            destination = slice(target, target + stop - start)
            indices[destination] = _indices(source, slice(start, stop))
            values[destination] = _counts(source, slice(start, stop))

    result = csc_array((values, indices, pointers.astype(dtype, copy=False)), shape=shape, copy=False)
    _check_unique(result, source)
    return result.tocsr()


def read_expression(
    source: MatrixSource, selected: NDArray[np.intp] | None, *, rows: NDArray[np.intp] | None = None
) -> csr_array:
    """Read counts in source feature order as finite, owned canonical CSR."""
    if source.axis == "feature":
        result = _project_csc(source, selected)
    elif rows is None and (selected is None or len(selected) == source.shape[1]):
        result = _read_csr(source)
    else:
        result = _project_csr(source, selected, rows)
    return as_csr_array(result)


@contextmanager
def _open_matrix(artifact: ArtifactFile) -> Generator[tuple[zarr.Group, ReaderErrorContext]]:
    """Own the matrix ZIP while checking AnnData encoding and adding artifact context."""
    with open_group(artifact, version=matrix_version) as (root, version):
        context = ReaderErrorContext("atera", artifact.name, version)
        encoding = anndata_encoding(root)
        if encoding != ANNDATA_ENCODING:
            raise ReaderFormatError(
                context=context,
                path=artifact,
                found=f"matrix encoding {encoding!r}",
                expected=f"AnnData encoding {ANNDATA_ENCODING!r}",
            )
        yield root, context


def read_column(
    source: FrameSource, name: str, *, size: int | None = None, selected: NDArray[np.intp] | None = None
) -> NDArray[np.generic] | pd.Categorical:
    """Read an annotation in source order, preserving the full categorical vocabulary.

    Validate the declared length before selecting values. Numeric values
    and category codes support indexed reads. Text arrays are decoded in
    full before subsetting to handle short final UTF-8 chunks.
    """
    node = source.group.get(name)
    if isinstance(node, zarr.Group) and anndata_encoding(node) == CATEGORICAL_ENCODING:
        codes, categories, ordered = category_arrays(node, source.artifact)
        if size is not None and codes.shape != (size,):
            raise matrix_error(source.artifact, found=f"unequal lengths at {codes.path}", expected=f"{size} codes")

        # The schema checks the integer family before passing codes to pandas.
        raw = cast(
            "NDArray[np.integer]",
            array_values(codes, source.artifact) if selected is None else np.asarray(codes.oindex[selected]),
        )
        values = array_values(categories, source.artifact)
        try:
            return pd.Categorical.from_codes(raw, categories=pd.Index(values), ordered=ordered)
        except ValueError as error:
            raise matrix_error(
                source.artifact, found=f"{node.path}: {error}", expected="valid categorical codes and unique categories"
            ) from error

    if (
        isinstance(node, zarr.Array)
        and node.ndim == 1
        and anndata_encoding(node) in (ARRAY_ENCODING, STRING_ARRAY_ENCODING)
    ):
        node = checked_array(node)
        if size is not None and node.shape != (size,):
            raise matrix_error(source.artifact, found=f"unequal lengths at {node.path}", expected=f"{size} values")

        if selected is not None and node.dtype.kind in "biuf":
            return np.asarray(node.oindex[selected])
        values = array_values(node, source.artifact)
        return values if selected is None else values[selected]

    raise matrix_error(
        source.artifact,
        found=f"missing or unsupported annotation {source.group.path}/{name}",
        expected="a native one-dimensional AnnData annotation array or categorical",
    )


@dataclass(frozen=True, slots=True)
class Axis:
    """One validated native frame with its required columns in original order."""

    source: FrameSource
    required: pd.DataFrame


def _axis(root: zarr.Group, artifact: ArtifactFile, name: str, required: tuple[str, ...]) -> Axis:
    """Read the identity and required columns once, keeping the remaining slots on disk."""
    source = frame_source(root, artifact, name, required)
    index = pd.Index(read_column(source, source.identifier))
    validate_strings(index, artifact, source.identifier)
    values = {column: read_column(source, column, size=len(index)) for column in required[1:]}
    return Axis(source, pd.DataFrame({source.identifier: index.array, **values}, index=index))


@dataclass(frozen=True, slots=True)
class Counts:
    """Primary axes and sparse buffers valid only inside the matrix ZIP scope."""

    root: zarr.Group
    context: ReaderErrorContext
    obs: Axis
    var: Axis
    cells: pd.Index
    columns: NDArray[np.intp] | None
    csr: MatrixSource
    csc: ArtifactFile | None
    query: TableQuery


def _select_features(
    var: pd.DataFrame, *, feature_types: tuple[str, ...] | Literal["all"] | None, feature_ids: tuple[str, ...] | None
) -> NDArray[np.intp] | None:
    """Resolve the feature selection to positions in the original matrix order."""
    if feature_types == "all":
        return None
    values, requested, option = (
        (var.index, feature_ids, "feature_ids")
        if feature_ids is not None
        else (var["feature_type"], ("Gene Expression",) if feature_types is None else feature_types, "feature_types")
    )
    present = set(values)
    missing = tuple(value for value in requested if value not in present)
    if missing:
        message = f"Unknown Atera {option}: {missing!r}."
        raise ValueError(message)
    keep = values.isin(requested)
    return None if keep.all() else np.flatnonzero(keep)


@contextmanager
def open_counts(source: CountSource) -> Generator[Counts]:
    """Bind the primary axes before consulting segmentation or decoding count values.

    The yielded annotations, matrix sources and analysis metadata share
    the primary ZIP. Finish table construction within this context. The
    complete cell index can be retained for later transcript validation.
    """
    query = source.query
    with _open_matrix(source.csr) as (root, context):
        obs = _axis(root, source.csr, "obs", TABLE_OBS_REQUIRED)
        var = _axis(root, source.csr, "var", TABLE_VAR_REQUIRED)
        cells = cell_index(obs.required["cell_id"], source.csr)
        for name in ("feature_name", "feature_type"):
            validate_strings(pd.Index(var.required[name]), source.csr, name, unique=False)
        columns = _select_features(var.required, feature_types=query.feature_types, feature_ids=query.feature_ids)
        csr = read_matrix_source(root, source.csr, (len(cells), len(var.required)), axis="cell")
        yield Counts(root, context, obs, var, cells, columns, csr, source.csc, query)


def project_counts(counts: Counts, rows: NDArray[np.intp] | None) -> csr_array:
    """Read selected counts, requiring the optional CSC to match the primary axes and dtype."""
    artifact = counts.csc
    if artifact is None:
        return read_expression(counts.csr, counts.columns, rows=rows)

    with _open_matrix(artifact) as (root, context):
        obs = _axis(root, artifact, "obs", TABLE_OBS_REQUIRED)
        var = _axis(root, artifact, "var", ("feature_id",))
        for name, actual, expected in (
            ("barcode", obs.required.index, counts.obs.required.index),
            ("cell_id", cell_index(obs.required["cell_id"], artifact), counts.cells),
            ("feature_id", var.required.index, counts.var.required.index),
        ):
            if not actual.equals(expected):
                raise ReaderFormatError(
                    context=context,
                    path=artifact,
                    found=f"CSC {name} axis differs from CSR",
                    expected=f"identical IDs and order to {counts.csr.artifact}",
                )

        source = read_matrix_source(root, artifact, counts.csr.shape, axis="feature")
        if source.dtype != counts.csr.dtype:
            raise matrix_error(
                artifact, found=f"CSC count dtype {source.dtype}", expected=f"the CSR count dtype {counts.csr.dtype}"
            )
        result = read_expression(source, counts.columns)
        return result if rows is None else result[rows, :]
