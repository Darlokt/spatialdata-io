"""Publish shared import metadata on a newly assembled reader result."""

from __future__ import annotations

from typing import TYPE_CHECKING

from spatialdata_io import __version__

if TYPE_CHECKING:
    from collections.abc import MutableMapping

    from spatialdata_io.readers._utils.metadata.json import JsonValue


def set_reader_provenance(
    attrs: MutableMapping[str, JsonValue],
    /,
    *,
    reader: str,
    format_version: str | None = None,
) -> dict[str, JsonValue]:
    """Replace the import record while preserving unrelated attributes.

    Parameters
    ----------
    attrs
        Mutable attributes of the new result. Only the ``spatialdata_io``
        entry is replaced.
    reader
        Public name of the reader that assembled the result.
    format_version
        Dataset format version established by the reader. Omit when unknown.
        Producer releases belong with their respective sources.

    Returns
    -------
    dict
        The new ``spatialdata_io`` record with the reader name, installed
        ``package_version`` and optional ``format_version``.
    """
    record: dict[str, JsonValue] = {"reader": reader, "package_version": __version__}
    if format_version is not None:
        record["format_version"] = format_version
    attrs["spatialdata_io"] = record
    return record
