"""Read Atera cell-by-feature expression from compressed sparse AnnData slots.

``cell_feature_matrix.zarr.zip`` declares ``matrix_properties.major_axis``
as ``cell``. Its CSR ``X/indptr`` indexes cell-row spans of ``X/data`` and
``X/indices``. ``csc_cell_feature_matrix.zarr.zip`` declares ``feature`` and
its CSC pointers index feature columns. Both store the same ``X`` shape,
``(num_cells, num_features)``, which must agree with their axis annotations.

A full CSR read fills the final count and index buffers in bounded batches.
For a feature-only projection, the CSC supplies the requested column spans
when present. A CSR projection coalesces consecutive selected rows and reads
only their native spans. It counts retained entries before allocating the
destination. Each path keeps source axis order and integer count dtype and
validates decoded coordinates and values. The result is an owned canonical
SciPy CSR array, detached from the matrix store.

See the `10x cell-feature matrix specification
<https://www.10xgenomics.com/support/software/atera-onboard-analysis/latest/analysis/output-zarr-cfmatrix>`_.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
from scipy.sparse import csc_array, csr_array

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.table.sparse import as_csr_array
from spatialdata_io.readers.atera._schemas import (
    ARRAY_ENCODING,
    CSC_ENCODING,
    CSR_ENCODING,
    anndata_encoding,
    array,
    group_at,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Literal

    import zarr
    from numpy.typing import NDArray
    from zarr.core.metadata import ArrayMetadata

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

type _Index = np.int32 | np.int64
_NNZ_BATCH = 1_048_576
_ROW_BATCH = 65_536


def matrix_error(artifact: ArtifactFile, *, found: str, expected: str) -> ReaderFormatError:
    """Describe a failed matrix artifact contract."""
    return ReaderFormatError(
        context=ReaderErrorContext("atera", artifact.name), path=artifact, found=found, expected=expected
    )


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
    """Check matrix encoding, exact shape, integer metadata and pointer bounds."""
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


def _indices(source: MatrixSource, start: int, stop: int) -> NDArray[np.integer]:
    """Read a compressed span and check its minor-axis indices before any narrowing cast."""
    values = np.asarray(source.indices[start:stop])
    if values.size and (values.min() < 0 or values.max() >= source.minor_size):
        raise matrix_error(
            source.artifact, found="out-of-range X/indices", expected=f"indices in [0, {source.minor_size})"
        )
    return values


def _counts(source: MatrixSource, start: int, stop: int) -> NDArray[np.integer]:
    """Read a count span at its native integer width and reject negative entries."""
    values = np.asarray(source.data[start:stop])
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
        indices[start:stop] = _indices(source, start, stop)
        values[start:stop] = _counts(source, start, stop)

    result = csr_array((values, indices, source.pointers.astype(dtype, copy=False)), shape=source.shape, copy=False)
    _check_unique(result, source)
    return result


def _selection_batches(
    pointers: NDArray[np.int64],
    rows: NDArray[np.intp] | None,
) -> Iterator[tuple[int, int, int, int]]:
    """Yield source and output intervals for runs of selected CSR rows."""
    if rows is None:
        for start, stop in _row_batches(pointers):
            yield start, stop, start, stop
        return
    if not len(rows):
        return
    offset = 0
    for run in np.split(rows, np.flatnonzero(np.diff(rows) != 1) + 1):
        first = int(run[0])
        for start, stop in _row_batches(pointers[first : int(run[-1]) + 2]):
            yield first + start, first + stop, offset + start, offset + stop
        offset += len(run)


def _project_csr(source: MatrixSource, selected: NDArray[np.intp], rows: NDArray[np.intp] | None) -> csr_array:
    """Project selected rows and features through the native CSR in two bounded passes."""
    pointers = source.pointers
    column_map = np.full(source.shape[1], -1, dtype=np.intp)
    column_map[selected] = np.arange(len(selected), dtype=np.intp)
    shape = (source.shape[0] if rows is None else len(rows), len(selected))
    batches = list(_selection_batches(pointers, rows))

    # Count retained entries per row before allocating exact-size output buffers.
    output_pointers = np.empty(shape[0] + 1, dtype=np.int64)
    output_pointers[0] = 0
    for start, stop, output_start, output_stop in batches:
        first, last = int(pointers[start]), int(pointers[stop])
        indices = _indices(source, first, last)
        local_pointers = pointers[start : stop + 1] - first
        _check_batch_indices(indices, local_pointers, source)
        kept = np.empty(len(indices) + 1, dtype=np.int64)
        kept[0] = 0
        np.cumsum(column_map[indices] >= 0, out=kept[1:])
        output_pointers[output_start + 1 : output_stop + 1] = output_pointers[output_start] + kept[local_pointers[1:]]

    nnz = int(output_pointers[-1])
    dtype = _index_dtype(shape, nnz)
    values = np.empty(nnz, dtype=source.dtype)
    indices = np.empty(nnz, dtype=dtype)
    for start, stop, output_start, output_stop in batches:
        first, last = int(pointers[start]), int(pointers[stop])
        destination = slice(int(output_pointers[output_start]), int(output_pointers[output_stop]))
        columns = column_map[np.asarray(source.indices[first:last])]
        keep = columns >= 0
        indices[destination] = columns[keep]
        values[destination] = _counts(source, first, last)[keep]

    result = csr_array((values, indices, output_pointers.astype(dtype, copy=False)), shape=shape, copy=False)
    result.sort_indices()
    return result


def _project_csc(source: MatrixSource, selected: NDArray[np.intp]) -> csr_array:
    """Read contiguous runs of selected feature columns and convert the result to CSR."""
    source_starts, source_stops = source.pointers[selected], source.pointers[selected + 1]
    pointers = np.empty(len(selected) + 1, dtype=np.int64)
    pointers[0] = 0
    np.cumsum(source_stops - source_starts, out=pointers[1:])
    nnz = int(pointers[-1])
    shape = (source.shape[0], len(selected))
    dtype = _index_dtype(shape, nnz)
    values = np.empty(nnz, dtype=source.dtype)
    indices = np.empty(nnz, dtype=dtype)

    # Coalesce column spans when their stored entries touch, including across empty columns.
    starts = np.concatenate(([0], np.flatnonzero(source_starts[1:] != source_stops[:-1]) + 1))
    stops = np.concatenate((starts[1:], [len(selected)]))
    for first_col, last_col in zip(starts, stops, strict=True):
        begin, end = int(source_starts[first_col]), int(source_stops[last_col - 1])
        for start in range(begin, end, _NNZ_BATCH):
            stop = min(start + _NNZ_BATCH, end)
            target = int(pointers[first_col]) + start - begin
            destination = slice(target, target + stop - start)
            indices[destination] = _indices(source, start, stop)
            values[destination] = _counts(source, start, stop)

    result = csc_array((values, indices, pointers.astype(dtype, copy=False)), shape=shape, copy=False)
    _check_unique(result, source)
    return result.tocsr()


def read_expression(
    source: MatrixSource, selected: NDArray[np.intp], *, rows: NDArray[np.intp] | None = None
) -> csr_array:
    """Read counts in source feature order as finite, owned canonical CSR."""
    if source.axis == "feature":
        result = _project_csc(source, selected)
    elif rows is None and len(selected) == source.shape[1]:
        result = _read_csr(source)
    else:
        result = _project_csr(source, selected, rows)
    return as_csr_array(result)
