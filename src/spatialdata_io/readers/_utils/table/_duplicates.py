"""Lossless normalization of imported compressed sparse duplicate entries."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterator

    from scipy import sparse

_BOUND_BATCH_SIZE = 1_048_576


def _row_lengths(source: sparse.csr_array) -> Iterator[tuple[int, np.ndarray[tuple[int], np.dtype[np.integer]]]]:
    """Yield the first row and stored entry counts without a full pointer-sized allocation."""
    for start in range(0, len(source.indptr) - 1, _BOUND_BATCH_SIZE):
        yield start, np.diff(source.indptr[start : start + _BOUND_BATCH_SIZE + 1])


def _exact_integer_cast(
    values: np.ndarray[tuple[int], np.dtype[np.integer]], dtype: np.dtype[np.float32 | np.float64]
) -> bool:
    """Check floating representability without rounding integers during comparison."""
    limits = np.iinfo(values.dtype)
    for start in range(0, values.size, _BOUND_BATCH_SIZE):
        batch = values[start : start + _BOUND_BATCH_SIZE]
        converted = batch.astype(dtype)
        # The exclusive upper bound is a power of two, exactly representable
        # in both float widths. Casting that bound back to integers overflows.
        if np.any(converted >= limits.max + 1) or np.any(converted < limits.min):
            return False
        if not np.array_equal(converted.astype(values.dtype), batch):
            return False
    return True


def _check_duplicate_groups(source: sparse.csr_array, wide: np.dtype[np.integer]) -> None:
    """Resolve an inconclusive global bound on the sorted coordinates that repeat."""
    limits = np.iinfo(wide)
    for start, lengths in _row_lengths(source):
        for row in start + np.flatnonzero(lengths > 1):
            begin, end = source.indptr[row : row + 2]
            indices = source.indices[begin:end]
            repeated = np.flatnonzero(indices[1:] == indices[:-1])
            if repeated.size == 0:
                continue
            for run in np.split(repeated, np.flatnonzero(np.diff(repeated) != 1) + 1):
                values = source.data[begin + run[0] : begin + run[-1] + 2]
                positive = sum(int(value) for value in values if value > 0)
                negative = sum(int(value) for value in values if value < 0)
                if negative < limits.min or positive > limits.max:
                    message = f"Integer duplicate sums can exceed {wide} arithmetic."
                    raise ValueError(message)


def _integer_accumulator(source: sparse.csr_array) -> np.dtype[np.integer]:
    """Bound every partial sum, checking individual groups only when 64 bits may be insufficient."""
    span = max(int(lengths.max()) for _, lengths in _row_lengths(source))
    lower = int(source.data.min(initial=0)) * span
    upper = int(source.data.max(initial=0)) * span
    limits = np.iinfo(source.dtype)
    if limits.min <= lower and upper <= limits.max:
        return source.dtype

    wide = np.dtype(np.int64 if source.dtype.kind == "i" else np.uint64)
    limits = np.iinfo(wide)
    if lower < limits.min or upper > limits.max:
        _check_duplicate_groups(source, wide)
    return wide


def _completed_dtype(
    values: np.ndarray[tuple[int], np.dtype[np.integer]], original: np.dtype[np.integer]
) -> np.dtype[np.integer | np.float32 | np.float64]:
    """Restore the original integer dtype when possible, otherwise promote all values exactly."""
    limits = np.iinfo(original)
    if limits.min <= int(values.min(initial=0)) and int(values.max(initial=0)) <= limits.max:
        return original
    for dtype in (np.dtype(np.float32), np.dtype(np.float64)):
        if _exact_integer_cast(values, dtype):
            return dtype
    message = "Integer duplicate sums have no supported lossless float32 or float64 representation."
    raise ValueError(message)


def reduce_duplicates(compressed: sparse.csr_array | sparse.csc_array) -> sparse.csr_array:
    """Reduce a structurally validated compressed array without mutating borrowed buffers."""
    # CSR copies and CSC-to-CSR conversions preserve duplicate entries. Work
    # on owned buffers so that sorting and summation never modify the source.
    result = compressed.tocsr(copy=True)
    result.sort_indices()
    if result.has_canonical_format:
        return result

    # Sparse astype can sum duplicates itself. Cast only the values so the
    # checked accumulation below is the sole reduction.
    if result.dtype.kind in "iu":
        result.data = result.data.astype(_integer_accumulator(result), copy=False)
    result.sum_duplicates()
    if result.dtype != compressed.dtype:
        result.data = result.data.astype(_completed_dtype(result.data, compressed.dtype))
    return result
