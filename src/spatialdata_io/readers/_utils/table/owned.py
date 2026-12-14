"""Normalization of explicitly reader-owned in-memory AnnData objects."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeGuard, cast

import numpy as np
from scipy import sparse

from spatialdata_io.readers._utils.errors import add_reader_context
from spatialdata_io.readers._utils.table.sparse import as_csr_array

if TYPE_CHECKING:
    from pathlib import Path

    from anndata import AnnData
    from numpy.typing import NDArray

    from spatialdata_io.readers._utils.errors import ReaderErrorContext

type _ExpressionData = np.ndarray[tuple[int, ...], np.dtype[np.generic]] | sparse.sparray | sparse.spmatrix


@dataclass(frozen=True, slots=True)
class SparseDuplicateSummary:
    """Describe combined storage entries for a reader-owned warning summary.

    Parameters
    ----------
    slot
        Reader-visible expression slot, optionally qualified by table/artifact.
    combined_entries
        Number of redundant stored entries combined into existing coordinates.
    source_dtype
        Original stored-value dtype.
    result_dtype
        Canonical result dtype, promoted only when required for exact sums.
    """

    slot: str
    combined_entries: int
    source_dtype: np.dtype[np.generic]
    result_dtype: np.dtype[np.generic]

    def __str__(self) -> str:
        """Describe normalization without exposing expression values or IDs."""
        noun = "entry" if self.combined_entries == 1 else "entries"
        message = f"combined {self.combined_entries} duplicate sparse {noun} in {self.slot}"
        if self.source_dtype != self.result_dtype:
            message += f"; promoted {self.source_dtype} to {self.result_dtype} to preserve exact sums"
        return message


# Compatibility TODO (Pyrefly)
# Inline isinstance checks once Pyrefly retains NumPy's dtype when narrowing
# AnnData's array API protocol to ndarray.
def is_numpy_array(value: object, /) -> TypeGuard[NDArray[np.generic]]:
    """Narrow an AnnData slot to NumPy storage without reading or converting it."""
    return isinstance(value, np.ndarray)


def require_owned_in_memory_anndata(adata: AnnData, /) -> None:
    """Reject AnnData storage that cannot be safely mutated in place."""
    if adata.is_view:
        message = "Table normalization requires an owned AnnData, not a view."
        raise ValueError(message)
    if adata.isbacked:
        message = "Table normalization requires an in-memory AnnData, not a backed table."
        raise TypeError(message)


def _normalized_expression(
    data: object, *, location: str, duplicate_sums: list[SparseDuplicateSummary] | None
) -> sparse.csr_array:
    """Return one expression value as canonical CSR, naming ``location`` in any failure.

    Combined duplicate entries of sparse input are recorded in ``duplicate_sums`` when given.
    """
    compressed = (
        data if isinstance(data, (sparse.csr_array, sparse.csc_array, sparse.csr_matrix, sparse.csc_matrix)) else None
    )
    if compressed is None and sparse.issparse(data):
        error = TypeError("Owned sparse expression must use CSR or CSC storage.")
        error.add_note(f"while normalizing {location}")
        raise error
    try:
        # AnnData's slot types include backed and lazy containers. as_csr_array
        # validates the actual storage before invoking any conversion.
        result = as_csr_array(cast("_ExpressionData", data))
    except (TypeError, ValueError) as error:
        error.add_note(f"while normalizing {location}")
        raise
    if duplicate_sums is not None and compressed is not None and (combined := compressed.nnz - result.nnz):
        duplicate_sums.append(
            SparseDuplicateSummary(location.removeprefix("adata."), combined, compressed.dtype, result.dtype)
        )
    return result


def _validate_expression_layers(adata: AnnData, expression_layers: tuple[str, ...]) -> None:
    """Reject duplicate or missing expression layer names before any mutation."""
    duplicates = tuple(name for name, count in Counter(expression_layers).items() if count > 1)
    if duplicates:
        message = f"expression_layers must not contain duplicates; found {duplicates!r}."
        raise ValueError(message)

    missing = tuple(name for name in expression_layers if name not in adata.layers)
    if missing:
        message = f"Expression layers are missing from adata.layers: {missing!r}."
        raise KeyError(message)


def normalize_owned_anndata(
    adata: AnnData,
    /,
    *,
    context: ReaderErrorContext | None = None,
    path: Path | None = None,
    expression_layers: tuple[str, ...] = (),
    duplicate_sums: list[SparseDuplicateSummary] | None = None,
) -> AnnData:
    """Normalize expression storage in a reader-owned in-memory AnnData.

    ``adata`` must be a fully owned, in-memory object rather than a view or a
    backed table. Its ``X`` value, when present, and each explicitly named
    expression layer are replaced by canonical finite
    :class:`scipy.sparse.csr_array` values. Other aligned mappings, arbitrary
    layers, ``raw``, annotations, identifiers, and ordering remain unchanged.

    The function mutates and returns the same object. It validates all layer
    names before changing expression storage, then processes ``X`` and the
    requested layers sequentially to bound peak memory. Conversion is not
    transactional: if a later value is invalid, earlier values can already be
    normalized and the caller must discard the failed owned table.

    Parameters
    ----------
    adata
        A reader-created or freshly read, exclusively owned in-memory table.
    context, path
        Optional reader and source identity for normalization failures.
    expression_layers
        Names of layers whose documented meaning is expression or counts.
        Unnamed layers and ``raw.X`` are deliberately not normalized.
    duplicate_sums
        Optional reader-owned destination for duplicate summaries. Collecting
        summaries does not change numerical behavior or accepted storage.
        CSR/CSC integer duplicate sums exceeding their source dtype use
        lossless floating promotion after checked int64 or uint64 arithmetic.
        A partial-sum bound exceeding that 64-bit dtype raises.
        Promoted arrays use float32 when exact, otherwise float64; an inexact
        floating result raises. Sufficient source dtypes and existing
        floating/boolean semantics are retained. The reader emits one warning
        from the accumulated summaries only after successful assembly.

    Returns
    -------
    anndata.AnnData
        The identical, mutated ``adata`` object.

    Raises
    ------
    ValueError
        If ``adata`` is a view, ``expression_layers`` contains duplicates, or
        selected expression values are malformed.
    TypeError
        If ``adata`` is backed or selected expression values use unsupported,
        lazy, otherwise non-memory storage, or a sparse format other than
        CSR/CSC. Dense numerical NumPy storage remains supported.
    KeyError
        If a requested expression layer does not exist.

    Notes
    -----
    This is an eager representation boundary. It never computes or loads lazy
    or backed storage and never copies the complete :class:`~anndata.AnnData`.
    """
    try:
        require_owned_in_memory_anndata(adata)
        _validate_expression_layers(adata, expression_layers)

        expression = adata.X
        if expression is not None:
            adata.X = _normalized_expression(expression, location="adata.X", duplicate_sums=duplicate_sums)
        for name in expression_layers:
            adata.layers[name] = _normalized_expression(
                adata.layers[name],
                location=f"adata.layers[{name!r}]",
                duplicate_sums=duplicate_sums,
            )
    except (KeyError, TypeError, ValueError) as error:
        if context is not None:
            add_reader_context(error, context=context, path=path)
        raise
    return adata
