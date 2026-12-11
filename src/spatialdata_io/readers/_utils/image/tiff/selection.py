"""Validate caller TIFF indexes and resolve the series a reader reads.

A TIFF can hold several image series (for example a stack and its label, or
unrelated acquisitions), and each series several pyramid levels. Readers never
pick the first of several series silently: without an explicit selection a
file must hold exactly one series. The selectors raise ``IndexError`` with
the reader's context when an explicit index is out of range.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from spatialdata_io.readers._utils.errors import ReaderFormatError, add_reader_context

if TYPE_CHECKING:
    import dask.array as da

    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers._utils.image.raster import SampleColor
    from spatialdata_io.readers._utils.image.tiff.metadata import TiffLevelMetadata, TiffMetadata, TiffPageMetadata
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile


@dataclass(frozen=True, slots=True)
class TiffLevelSelection:
    """One inspected series level, tied to the source of its OME declarations."""

    metadata: TiffMetadata
    series: int
    level: int
    storage: TiffLevelMetadata

    @property
    def path(self) -> ArtifactFile:
        """Return the inspected source file."""
        return self.metadata.path

    @property
    def index(self) -> tuple[int, int]:
        """Return the series and level indices in decoder order."""
        return self.series, self.level


@dataclass(frozen=True, slots=True)
class TiffPageSelection:
    """One inspected top-level physical page, independent of OME interpretation."""

    path: ArtifactFile
    storage: TiffPageMetadata

    @property
    def index(self) -> int:
        """Return the physical page index in file order."""
        return self.storage.index


@dataclass(frozen=True, slots=True)
class TiffRaster:
    """A lazy TIFF array with the exact source selection that produced it."""

    data: da.Array
    selection: TiffLevelSelection | TiffPageSelection

    @property
    def path(self) -> ArtifactFile:
        """Return the inspected source file."""
        return self.selection.path

    @property
    def axes(self) -> tuple[str, ...]:
        """Return the selected decoder axes in array order."""
        return self.selection.storage.axes

    @property
    def color(self) -> SampleColor | None:
        """Return the declared sample colour of the selected array."""
        return self.selection.storage.color


def validate_tiff_index(value: object, /, *, parameter: str, optional: bool) -> None:
    """Validate a caller's TIFF series or level index before any I/O.

    Parameters
    ----------
    value
        Borrowed caller value.
    parameter
        Public option name used in messages, such as ``"tiff_series"``.
    optional
        Whether ``None`` (no selection) is accepted.

    Raises
    ------
    TypeError
        If ``value`` is not an integer (booleans are rejected), or ``None``
        for a required index; the message names the type found.
    ValueError
        If ``value`` is negative.
    """
    if value is None and optional:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        kind = "an integer or None" if optional else "an integer"
        message = f"{parameter} must be {kind}; found {type(value).__name__}."
        raise TypeError(message)
    if value < 0:
        message = f"{parameter} must be nonnegative; found {value}."
        raise ValueError(message)


def select_level(
    metadata: TiffMetadata,
    series: int | None,
    level: int,
    /,
    *,
    context: ReaderErrorContext,
    option: str | None = None,
) -> TiffLevelSelection:
    """Select a series and level from the closed TIFF inspection records.

    Parameters
    ----------
    metadata
        Borrowed metadata of the inspected TIFF.
    series
        A validated caller selection, or ``None`` for the file's only series.
    level
        Validated zero-based pyramid level within the resolved series.
    context
        Owning reader and artifact for ambiguity and range errors.
    option
        Public option that selects a series, named in the error; ``None`` for
        readers without one.

    Returns
    -------
    TiffLevelSelection
        The inspected source, resolved indices and storage facts of the level.

    Raises
    ------
    ReaderFormatError
        If ``series`` is ``None`` and the file has several series (or none).
    IndexError
        If the series or level index is out of range.
    """
    if series is None:
        if len(metadata.series) != 1:
            expected = "one TIFF series" if option is None else f"one TIFF series or an explicit {option} selection"
            raise ReaderFormatError(
                context=context, path=metadata.path, found=f"{len(metadata.series)} TIFF series", expected=expected
            )
        series = 0
    if not 0 <= series < len(metadata.series):
        error = IndexError(f"TIFF series index {series} is outside [0, {len(metadata.series)}).")
        add_reader_context(error, context=context, path=metadata.path)
        raise error
    levels = metadata.series[series].levels
    if not 0 <= level < len(levels):
        error = IndexError(f"TIFF level index {level} is outside [0, {len(levels)}) for series {series}.")
        add_reader_context(error, context=context, path=metadata.path)
        raise error
    return TiffLevelSelection(metadata, series, level, levels[level])


def select_page(metadata: TiffMetadata, page: int, /, *, context: ReaderErrorContext) -> TiffPageSelection:
    """Select a zero-based top-level IFD from a TIFF inspected with physical pages.

    The page index follows file order, independently of logical series and
    pyramid levels. An absent physical inspection raises ``ValueError`` and an
    index outside the range raises ``IndexError``, both with source context.
    """
    if metadata.pages is None:
        error = ValueError("A TIFF page selection needs metadata inspected with include_pages=True.")
        add_reader_context(error, context=context, path=metadata.path)
        raise error
    if not 0 <= page < len(metadata.pages):
        error = IndexError(f"TIFF page index {page} is outside [0, {len(metadata.pages)}).")
        add_reader_context(error, context=context, path=metadata.path)
        raise error
    return TiffPageSelection(metadata.path, metadata.pages[page])
