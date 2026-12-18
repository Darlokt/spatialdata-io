"""Read optional experiment and channel annotations for one QPI scan.

A Fusion XPD is a UTF-8 JSON protocol. It contributes its cycle count,
available format version and distinct marker count. A marker-list CSV also
contributes marker counts. Both record how many distinct names occur in the
measured scan and warn if a nonempty list disagrees. A HuBMAP channel CSV
instead contributes its validated identifiers and segmentation and antibody
flags in submission order. These annotations leave the image channels intact.

Each sidecar is read once with a 4 MiB limit and closed before parsing.
The result contains only the selected protocol summaries or annotation fields.

Label-free and repeated measurements each require a HuBMAP row. Only
distinct measured marker names count towards marker agreement. The Fusion
JSON interpretation follows the observed well and item structure.

References
----------
- `HuBMAP, PhenoCycler-Fusion file organization
  <https://docs.hubmapconsortium.org/doi-pages/phenocycler>`_
"""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.csv as pacsv

from spatialdata_io.readers._akoya._metadata import fusion_protocol, marker_name
from spatialdata_io.readers._utils.csv.header import csv_header
from spatialdata_io.readers._utils.csv.streams import csv_errors, open_csv_stream
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, reading, warn_user
from spatialdata_io.readers._utils.metadata.json import parse_json_object
from spatialdata_io.readers.phenocycler._schemas import channel_schema, hubmap_annotations

if TYPE_CHECKING:
    from spatialdata_io.readers._utils.metadata.json import JsonValue
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_SIDECAR_BYTES = 4 * 1024 * 1024


def _check_size(data: bytes) -> None:
    """Enforce the byte limit before decoding a sidecar."""
    if len(data) > _SIDECAR_BYTES:
        message = (
            f"Expected a sidecar at most {_SIDECAR_BYTES} bytes long. Found metadata exceeding {_SIDECAR_BYTES} bytes."
        )
        raise ReaderFormatError(message)


def _xpd(path: ArtifactFile) -> tuple[dict[str, JsonValue], set[str]]:
    """Read a bounded Fusion protocol and return its cycle summary and distinct markers."""
    with path.open("rb") as source:
        data = source.read(_SIDECAR_BYTES + 1)
    _check_size(data)

    try:
        decoded = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        message = "Expected a UTF-8 XPD protocol JSON object. Found invalid UTF-8."
        raise ReaderFormatError(message) from error
    content = parse_json_object(decoded)
    protocol = fusion_protocol(content)
    if "wells" in content and not isinstance(content["wells"], list):
        message = "Expected an array of Fusion protocol wells. Found a non-array wells field."
        raise ReaderFormatError(message)

    details: dict[str, JsonValue] = {"cycle_count": protocol.cycles}
    if protocol.version is not None:
        details["format_version"] = protocol.version
    return details, {channel.marker for channel in protocol.channels}


def _channels_csv(path: ArtifactFile, names: set[str], channel_count: int) -> dict[str, JsonValue]:
    """Read one bounded panel and preserve its meaning.

    HuBMAP rows describe individual measured channels, including repeats.
    A marker list instead describes a set of names for comparison with the
    scan, so repeated names count only once.
    """
    with open_csv_stream(path) as source:
        data = source.read(_SIDECAR_BYTES + 1)
    _check_size(data)

    header = csv_header(io.BytesIO(data))
    dialect, schema = channel_schema(header)
    with csv_errors():
        rows = pacsv.read_csv(
            pa.py_buffer(data),
            read_options=pacsv.ReadOptions(use_threads=False, block_size=_SIDECAR_BYTES),
            parse_options=pacsv.ParseOptions(newlines_in_values=True),
            convert_options=pacsv.ConvertOptions(
                column_types=schema,
                include_columns=schema.names,
                null_values=[],
                strings_can_be_null=False,
                true_values=["Yes", "YES", "yes"],
                false_values=["No", "NO", "no"],
            ),
        )

    if dialect == "hubmap":
        return {"annotations": hubmap_annotations(rows, channel_count)}
    markers: set[str] = set()
    for value in rows.column(0):
        if (name := marker_name(value.as_py())) is not None:
            markers.add(name)
    return _summary(markers, names, path)


def _summary(markers: set[str], scan_markers: set[str], path: ArtifactFile) -> dict[str, JsonValue]:
    """Count marker agreement and warn when the sidecar and measured vocabularies differ."""
    matching = markers & scan_markers
    if markers and markers != scan_markers:
        warn_user(
            f"{path} contains {len(markers)} distinct markers, of which "
            f"{len(matching)} match the {len(scan_markers)} QPI marker names."
        )
    return {"marker_count": len(markers), "matching_marker_count": len(matching)}


def read_sidecars(
    xpd: ArtifactFile | None,
    channels_csv: ArtifactFile | None,
    *,
    names: set[str],
    channel_count: int,
    detected_version: str | None,
) -> dict[str, JsonValue]:
    """Compare distinct biological names independently of the measured sample count."""
    result: dict[str, JsonValue] = {}
    if xpd is not None:
        with reading(SourceIdentity("phenocycler", "XPD protocol", detected_version), xpd):
            details, markers = _xpd(xpd)
        result["xpd"] = details | _summary(markers, names, xpd)
    if channels_csv is not None:
        with reading(SourceIdentity("phenocycler", "channels.csv", detected_version), channels_csv):
            result["channels_csv"] = _channels_csv(channels_csv, names, channel_count)
    return result
