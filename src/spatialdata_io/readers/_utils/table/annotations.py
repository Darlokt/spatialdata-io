"""Validate Arrow text and prepare reader-owned annotation frames for AnnData storage."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from spatialdata_io.readers._utils.errors import ReaderFormatError

if TYPE_CHECKING:
    from pandas.api.extensions import ExtensionArray


def contains_nul(values: pa.Array, /) -> bool:
    """Check a string or large_string array for NUL within its visible values."""
    if values.null_count:
        # A null may cover arbitrary bytes. Only inspect valid strings.
        matches = pc.call_function("match_substring", [values], options=pc.MatchSubstringOptions("\0"))
        return bool(pc.call_function("any", [matches]).as_py())

    # Only NUL encodes a zero byte in UTF-8. Scan the selected bytes once
    # instead of running a substring search on millions of short barcodes.
    _, offsets, utf8 = values.buffers()
    width = np.int64 if pa.types.is_large_string(values.type) else np.int32
    bounds = np.frombuffer(offsets, dtype=width, count=values.offset + len(values) + 1)
    return not np.frombuffer(utf8, dtype=np.uint8)[bounds[values.offset] : bounds[-1]].all()


def reject_nul(column: pa.Array | pa.ChunkedArray, name: str, /) -> None:
    """Reject NUL before string conversion can truncate a value or H5AD storage fails."""
    chunks = column.iterchunks() if isinstance(column, pa.ChunkedArray) else (column,)
    if any(contains_nul(chunk) for chunk in chunks):
        message = f"Expected text without embedded NUL. Found NUL in {name!r}."
        raise ReaderFormatError(message)


def constant_categorical(value: str, size: int) -> pd.Categorical[str]:
    """Repeat one string category using a single stored value and one byte per row."""
    return pd.Categorical.from_codes(np.zeros(size, dtype=np.int8), categories=pd.Index([value]))


def prepare_anndata_dataframe(
    frame: pd.DataFrame,
    /,
    *,
    allow_float_nulls: bool = False,
) -> pd.DataFrame:
    """Convert supported Arrow annotation storage in a reader-owned frame.

    Parameters
    ----------
    frame
        Owned eager annotation frame after final reader mutations. The caller
        must not pass a borrowed frame. Column order, labels, index names, and
        values are preserved; only general Arrow extension storage is replaced.
    allow_float_nulls
        Whether the reader's semantic schema explicitly equates floating nulls
        with NaN. Defaults to rejecting Arrow floating columns containing nulls.
        When enabled, nulls become NaN and valid NaNs remain NaN.

    Returns
    -------
    pandas.DataFrame
        The same frame, with matching NumPy integer, boolean, and float32/64
        storage for nonnullable Arrow columns. Nullable integers and booleans
        use matching pandas extension types. General Arrow strings use pandas
        ArrowStringArray storage. Existing StringDtype, categorical, and non-Arrow
        arrays are retained. Arrow index storage follows the same rules.

    Raises
    ------
    ReaderFormatError
        If Arrow storage has no supported lossless mapping, or contains floating
        nulls without explicit authorization to equate them with NaN.

    Notes
    -----
    The function does not inspect AnnData, expression, or nested annotations,
    perform I/O, or change global settings. Compatible arrays are not converted
    or copied. Conversion is sequential; discard the owned frame after failure.
    The supported AnnData and pandas minimum versions persist nullable strings
    without writer opt-in under their default settings.
    """
    for position, dtype in enumerate(frame.dtypes):
        if isinstance(dtype, pd.ArrowDtype):
            values = _convert_arrow_values(
                frame.iloc[:, position],
                dtype,
                location=f"column {frame.columns[position]!r}",
                allow_float_nulls=allow_float_nulls,
            )
            frame.isetitem(position, values)

    index = frame.index
    if isinstance(index, pd.MultiIndex):
        levels = [_prepare_index(level, allow_float_nulls=allow_float_nulls) for level in index.levels]
        if any(new is not old for new, old in zip(levels, index.levels, strict=True)):
            # pandas accepts Index levels; pandas-stubs models them as nested sequences.
            frame.index = index.set_levels(levels)  # pyrefly: ignore[bad-argument-type]
    else:
        prepared = _prepare_index(index, allow_float_nulls=allow_float_nulls)
        if prepared is not index:
            frame.index = prepared

    return frame


def _prepare_index(
    index: pd.Index,
    *,
    allow_float_nulls: bool,
) -> pd.Index:
    """Replace general Arrow index storage while retaining its name and order."""
    dtype = index.dtype
    if not isinstance(dtype, pd.ArrowDtype):
        return index

    values = _convert_arrow_values(
        index,
        dtype,
        location=f"index {index.name!r}",
        allow_float_nulls=allow_float_nulls,
    )
    return pd.Index(values, name=index.name)


def _convert_arrow_values(
    values: pd.Series | pd.Index,
    dtype: pd.ArrowDtype,
    *,
    location: str,
    allow_float_nulls: bool,
) -> ExtensionArray | np.ndarray:
    """Convert one Arrow annotation to a dtype that AnnData can persist.

    Nullable integers and booleans retain their missing values. Floating
    storage cannot distinguish null from NaN, so callers must opt in to
    that conversion when nulls occur. Keep text in Arrow-backed strings.
    """
    arrow_type = dtype.pyarrow_dtype

    if pa.types.is_integer(arrow_type):
        if values.hasnans:
            prefix = "UInt" if pa.types.is_unsigned_integer(arrow_type) else "Int"
            return values.array.astype(f"{prefix}{arrow_type.bit_width}")
        return values.to_numpy(dtype=f"{arrow_type}", copy=False)

    if pa.types.is_boolean(arrow_type):
        if values.hasnans:
            return values.array.astype(pd.BooleanDtype())
        return values.to_numpy(dtype=np.bool_, copy=False)

    if pa.types.is_float32(arrow_type) or pa.types.is_float64(arrow_type):
        if not values.hasnans or allow_float_nulls:
            return values.to_numpy(dtype=f"float{arrow_type.bit_width}", na_value=np.nan, copy=False)
        expected = "floating storage without Arrow nulls, or explicit schema authorization to equate nulls with NaN"
    elif pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type):
        return values.array.astype(pd.StringDtype(storage="pyarrow"))
    else:
        expected = "Arrow integers, booleans, strings, or float32/64 with supported missingness semantics"

    message = f"Expected {expected}. Found {location} with dtype {dtype}."
    raise ReaderFormatError(message)
