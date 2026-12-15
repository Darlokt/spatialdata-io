"""Model-independent reader provenance mutation."""

from __future__ import annotations

from typing import Protocol

from spatialdata_io import __version__


class _ProvenanceAttrs(Protocol):
    """Write strings and remove stale keys without assuming other values' types."""

    def __setitem__(self, key: str, value: str, /) -> None:
        """Store or replace a string-valued attribute."""
        ...

    def pop(self, key: str, default: None, /) -> object:
        """Remove and return the attribute, or return None for an absent key."""
        ...


_FORMAT_VERSION_KEY = "spatialdata_io_format_version"
_READER_KEY = "spatialdata_io_reader"
_SOFTWARE_VERSION_KEY = "spatialdata_io_software_version"


def set_reader_provenance(
    attrs: _ProvenanceAttrs,
    /,
    *,
    reader: str,
    format_version: str | None = None,
) -> None:
    """Record the reader and software versions in an attribute mapping.

    Parameters
    ----------
    attrs
        Borrowed mutable attributes of a newly assembled reader result. The
        mapping is updated in place; unrelated entries are preserved.
    reader
        Already-normalized reader name authored by the calling reader.
    format_version
        Version declared by the source for its on-disk format. Pass ``None``
        when the version is unknown, which removes a stale format-version
        entry. Producer release labels belong in reader-owned metadata.

    Notes
    -----
    This function performs no artifact access or external-data validation.
    Reader-owned parsing and layout code is responsible for normalizing the
    supplied strings.
    """
    attrs[_SOFTWARE_VERSION_KEY] = __version__
    attrs[_READER_KEY] = reader
    if format_version is None:
        attrs.pop(_FORMAT_VERSION_KEY, None)
    else:
        attrs[_FORMAT_VERSION_KEY] = format_version
