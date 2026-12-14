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
from spatialdata_io.readers._utils.csv.header import csv_errors, csv_header
from spatialdata_io.readers._utils.csv.streams import open_csv_stream
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError, add_reader_context, warn_user
from spatialdata_io.readers._utils.metadata.json import parse_json_object
from spatialdata_io.readers.phenocycler._schemas import channel_schema, hubmap_annotations

if TYPE_CHECKING:
    from spatialdata_io.readers._utils.metadata.json import JsonValue
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_SIDECAR_BYTES = 4 * 1024 * 1024


def _check_size(data: bytes, path: ArtifactFile, context: ReaderErrorContext) -> None:
    """Enforce the byte limit before decoding a sidecar."""
    if len(data) > _SIDECAR_BYTES:
        raise ReaderFormatError(
            context=context,
            path=path,
            found=f"metadata exceeding {_SIDECAR_BYTES} bytes",
            expected=f"a sidecar at most {_SIDECAR_BYTES} bytes long",
        )


def _xpd(path: ArtifactFile, context: ReaderErrorContext) -> tuple[dict[str, JsonValue], set[str]]:
    """Read a bounded Fusion protocol and return its cycle summary and distinct markers."""
    try:
        with path.open("rb") as source:
            data = source.read(_SIDECAR_BYTES + 1)
    except OSError as error:
        add_reader_context(error, context=context, path=path)
        raise
    _check_size(data, path, context)

    try:
        decoded = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ReaderFormatError(
            context=context, path=path, found="invalid UTF-8", expected="a UTF-8 XPD protocol JSON object"
        ) from error
    content = parse_json_object(decoded, context=context, path=path)
    protocol = fusion_protocol(content)
    if "wells" in content and not isinstance(content["wells"], list):
        raise ReaderFormatError(
            context=context, path=path, found="a non-array wells field", expected="an array of Fusion protocol wells"
        )

    details: dict[str, JsonValue] = {"cycle_count": protocol.cycles}
    if protocol.version is not None:
        details["format_version"] = protocol.version
    return details, {channel.marker for channel in protocol.channels}


def _channels_csv(
    path: ArtifactFile, context: ReaderErrorContext, names: set[str], channel_count: int
) -> dict[str, JsonValue]:
    """Read one bounded panel and preserve its meaning.

    HuBMAP rows describe individual measured channels, including repeats.
    A marker list instead describes a set of names for comparison with the
    scan, so repeated names count only once.
    """
    with open_csv_stream(path, context=context, compressed=False) as source:
        data = source.read(_SIDECAR_BYTES + 1)
    _check_size(data, path, context)

    header = csv_header(path, source=io.BytesIO(data), context=context)
    dialect, schema = channel_schema(header, context=context, path=path)
    with csv_errors(context=context, path=path):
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
        return {"annotations": hubmap_annotations(rows, channel_count, context=context, path=path)}
    markers: set[str] = set()
    for value in rows.column(0):
        if (name := marker_name(value.as_py())) is not None:
            markers.add(name)
    return _summary(markers, names, context, path)


def _summary(
    markers: set[str], scan_markers: set[str], context: ReaderErrorContext, path: ArtifactFile
) -> dict[str, JsonValue]:
    """Count marker agreement and warn when the sidecar and measured vocabularies differ."""
    matching = markers & scan_markers
    if markers and markers != scan_markers:
        warn_user(
            f"{context.artifact} {path} contains {len(markers)} distinct markers, of which "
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
        context = ReaderErrorContext("phenocycler", "XPD protocol", detected_version)
        details, markers = _xpd(xpd, context)
        result["xpd"] = details | _summary(markers, names, context, xpd)
    if channels_csv is not None:
        context = ReaderErrorContext("phenocycler", "channels.csv", detected_version)
        result["channels_csv"] = _channels_csv(channels_csv, context, names, channel_count)
    return result
