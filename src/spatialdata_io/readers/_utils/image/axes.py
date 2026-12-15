"""Validate caller axis overrides and select, insert and reorder named raster axes lazily."""

from __future__ import annotations

from typing import TYPE_CHECKING

import dask.array as da

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers._utils.image.raster import LazyRaster
    from spatialdata_io.readers._utils.image.tiff.selection import TiffRaster


def validate_data_axes(data_axes: object, /) -> str | None:
    """Validate a caller's ``data_axes`` override before any I/O and return it lowercase.

    ``data_axes`` names every axis of a 2D raster's stored array, one letter
    per dimension in any letter case, for example ``"CYX"`` or ``"YXS"``. ``S``
    (interleaved samples) and ``C`` both become the channel axis, so at most
    one of them may appear. Whether the letters match the file's rank is
    checked when the file is read.

    Parameters
    ----------
    data_axes
        Borrowed caller value, or ``None`` to keep the file's declared axes.

    Returns
    -------
    str or None
        The lowercase axes, or ``None``.

    Raises
    ------
    TypeError
        If ``data_axes`` is neither a string nor ``None``; the message names
        the type found.
    ValueError
        If the string is not ASCII letters, repeats an axis (counting ``S`` as
        ``C``), or lacks ``X`` or ``Y``.
    """
    if data_axes is None:
        return None
    if not isinstance(data_axes, str):
        message = f"data_axes must be a string such as 'CYX', or None; found {type(data_axes).__name__}."
        raise TypeError(message)

    axes = data_axes.lower()
    letters = axes.replace("s", "c")
    if (
        not (data_axes.isascii() and data_axes.isalpha())
        or len(set(letters)) != len(letters)
        or not {"x", "y"}.issubset(letters)
    ):
        message = (
            "data_axes must contain distinct single-letter axes including X and Y, "
            f"with S (samples) counting as C; found {data_axes!r}."
        )
        raise ValueError(message)
    return axes


def _normalize_axes(axes: Sequence[str]) -> tuple[str, ...]:
    """Return lowercased source axis names, requiring unique single alphabetic letters."""
    normalized = tuple(axis.lower() for axis in axes)
    if any(len(axis) != 1 or not axis.isalpha() for axis in normalized):
        message = f"source_axes must contain single alphabetic axis names; found {tuple(axes)!r}."
        raise ValueError(message)
    if len(set(normalized)) != len(normalized):
        message = f"source_axes contains duplicate axes: {tuple(axes)!r}."
        raise ValueError(message)
    return normalized


def _validate_source_axes(data: da.Array, source: tuple[str, ...]) -> None:
    """Require the source rank to match ``data`` and the source axes to contain ``x`` and ``y``."""
    if len(source) != data.ndim:
        message = (
            f"source_axes rank {len(source)} does not match array rank {data.ndim}; "
            f"shape={data.shape}, axes={source!r}."
        )
        raise ValueError(message)
    if not {"x", "y"}.issubset(source):
        message = f"Raster source axes must contain 'x' and 'y'; found {source!r}."
        raise ValueError(message)


def normalize_raster_axes(
    data: da.Array,
    source_axes: Sequence[str],
    *,
    target_axes: tuple[str, ...],
    add_missing: Collection[str] = (),
) -> da.Array:
    """Drop, add, and transpose explicitly named raster axes without computing pixels.

    Source names are case-insensitive single letters. Readers may use a
    format's declared axis labels or an explicit reader-owned override; this
    helper does not assign semantics to unfamiliar labels. Singleton source
    axes absent from the target are dropped; a non-singleton one is an error,
    so no plane is ever selected implicitly. Missing target axes are added only
    when named in ``add_missing``. The source must contain the spatial axes
    ``x`` and ``y``.

    Parameters
    ----------
    data
        Lazy source array. Its rank must equal the number of ``source_axes``.
    source_axes
        File-declared or caller-overridden axes in current array order.
    target_axes
        Reader-owned distinct lowercase axes, including ``x`` and ``y``, in
        their returned order.
    add_missing
        Reader-owned lowercase subset of ``target_axes`` that may be inserted
        as length-one dimensions.

    Returns
    -------
    dask.array.Array
        A lazy view built only from singleton removal and insertion, and
        transposition.

    Raises
    ------
    ValueError
        If axes are invalid, ambiguous or incomplete, or a non-singleton source
        axis is absent from the target.
    """
    source = _normalize_axes(source_axes)
    _validate_source_axes(data, source)
    indexer: list[slice | int] = []
    remaining: list[str] = []
    for axis, size in zip(source, data.shape, strict=True):
        if axis in target_axes:
            indexer.append(slice(None))
            remaining.append(axis)
        elif size == 1:
            indexer.append(0)
        else:
            message = f"Axis {axis!r} has length {size} and is absent from target_axes."
            raise ValueError(message)
    result = data[tuple(indexer)]
    for axis in target_axes:
        if axis in remaining:
            continue
        if axis not in add_missing:
            message = f"Target axis {axis!r} is absent from source_axes and was not listed in add_missing."
            raise ValueError(message)
        result = da.expand_dims(result, axis=result.ndim)
        remaining.append(axis)
    return result.transpose(tuple(remaining.index(axis) for axis in target_axes))


def normalize_yx_plane(raster: LazyRaster | TiffRaster, /, *, context: ReaderErrorContext) -> da.Array:
    """Return one lazy YX plane, dropping only named singleton nonspatial axes.

    Report incompatible file axes against the source artifact. The reader
    owns pixel type, channel selection and registration.
    """
    try:
        return normalize_raster_axes(raster.data, raster.axes, target_axes=("y", "x"))
    except ValueError as error:
        raise context.error(
            raster.path, found=str(error), expected="one YX plane with only singleton nonspatial axes"
        ) from error
