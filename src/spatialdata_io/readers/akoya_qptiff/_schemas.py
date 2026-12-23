"""Define the named Arrow fields of QPI channel annotation files.

The HuBMAP PhenoCycler template has four required columns. The string
``channel id`` preserves submitted identifiers such as ``Channel:0:13``.
The other three fields record Yes/No answers for nuclei segmentation, cell
segmentation and antibody status. Each measured channel requires one row
with a distinct, nonempty identifier and all three flags. The output keeps
submission order. A row's position cannot establish its QPI biomarker.

Marker-list exports instead supply a ``Marker`` column for comparison with
the scan's marker set. Both schemas project fields by name, ignore extra
columns and reject ambiguous spellings of a required name after trimming
whitespace and folding case.

HuBMAP channel IDs must be portable text. Empty strings, paths and URIs
are invalid.

References
----------
- `HuBMAP, PhenoCycler-Fusion file organization
  <https://docs.hubmapconsortium.org/doi-pages/phenocycler>`_
- `HuBMAP, PhenoCycler channel fields
  <https://docs.google.com/spreadsheets/d/1JikzRNyDErspgPSel4P9Y6gx6N_mrAGIMDcJZd8TucA/edit#gid=0>`_
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import pyarrow as pa

from spatialdata_io.readers._akoya._metadata import portable_text
from spatialdata_io.readers._utils.errors import ReaderFormatError

if TYPE_CHECKING:
    from spatialdata_io.readers._utils.metadata.json import JsonValue

HUBMAP_CHANNEL_FIELDS = pa.schema(
    [
        ("channel id", pa.string()),
        ("is channel used for nuclei segmentation", pa.bool_()),
        ("is channel used for cell segmentation", pa.bool_()),
        ("is antibody", pa.bool_()),
    ]
)


def channel_schema(header: tuple[str, ...]) -> tuple[Literal["hubmap", "markers"], pa.Schema]:
    """Return a panel dialect and an Arrow projection using the source field names.

    Match required fields after trimming whitespace and folding case.
    Multiple matches for one field make the header ambiguous.
    """
    names = {column.strip().casefold() for column in header}
    hubmap = bool(names.intersection(HUBMAP_CHANNEL_FIELDS.names[1:])) or (
        "channel id" in names and "marker" not in names
    )
    required = HUBMAP_CHANNEL_FIELDS if hubmap else pa.schema([("marker", pa.string())])
    fields = []
    for field in required:
        matches = [column for column in header if column.strip().casefold() == field.name]
        if len(matches) != 1:
            expected = (
                "one named Marker column or the four HuBMAP channel fields"
                if not hubmap
                else f"one of each HuBMAP field {required.names!r}"
            )
            message = f"Expected {expected}. Found {len(matches)} fields matching {field.name!r}."
            raise ReaderFormatError(message)
        fields.append((matches[0], field.type))
    return ("hubmap" if hubmap else "markers"), pa.schema(fields)


def hubmap_annotations(rows: pa.Table, channel_count: int) -> list[JsonValue]:
    """Validate one annotation per measured channel and preserve the submitter's IDs.

    The submitted channel IDs may use a different convention from QPI biomarker
    names. Keep the source rows and their order as independent metadata.
    """
    if len(rows) != channel_count:
        message = f"Expected one row for each of the {channel_count} QPI channels. Found {len(rows)} channel rows."
        raise ReaderFormatError(message)
    if any(column.null_count for column in rows.columns):
        message = "Expected a channel identifier and three Yes/No values in every row. Found null channel annotations."
        raise ReaderFormatError(message)

    identifiers = rows.column(0).to_pylist()
    if len(set(identifiers)) != channel_count or any(portable_text(name) is None for name in identifiers):
        message = "Expected distinct nonempty channel identifiers. Found empty, repeated or invalid channel IDs."
        raise ReaderFormatError(message)
    return rows.rename_columns(HUBMAP_CHANNEL_FIELDS.names).to_pylist()
