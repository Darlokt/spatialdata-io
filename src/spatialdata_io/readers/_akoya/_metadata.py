"""Interpret QPI page descriptions and acquisition profiles.

The PerkinElmer-QPI-ImageDescription XML gives each physical TIFF page its
image type. Each measured page can declare an XML description
version independently of the acquisition software release. Reconcile
producer declarations across measured pages before interpreting cycles.
Read the acquisition profile from the first measured page. CODEX Instrument
Manager (CIM) stores cycle and channel indices in ExperimentV4 XML. Fusion
stores an experiment description as JSON in ScanProfile, with one-based
positions in its well and item lists.

Protocol order can differ from measured page order. Matching uses marker
names and, for repeated CIM markers, the measured cycle when known.
Occurrence order resolves remaining groups of equal multiplicity. A spelling
difference caused by punctuation is accepted only for an unambiguous match.
Unmatched channels retain their measured page metadata.

Fusion profiles can identify the clone, reporter, reagent barcode and dye.
CIM profiles can identify the dye and marker class.

Page exposure is recorded in microseconds and protocol exposure in
milliseconds. Signal units and normalization factors describe the stored
values. The nominal pixel size from XML is recorded separately from the
TIFF calibration used to place the image.

Akoya defines ImagingCycle as zero-based for CODEX. The one-based XML
profile index is an observation from the published CIM tonsil scan. Of its
43 channels, 42 declare both values and agree after subtracting one. Fusion
well positions have no such inferred relationship. Reject unsafe identifiers
where required and omit optional descriptive text resembling paths or URLs.

References
----------
- `Akoya, Phenochart 2.2.0, Appendix B, QPTIFF specification
  <https://www.quanterix.com/wp-content/uploads/2026/01/Phenochart-User-Guide-for-version-2.2.0.pdf#page=55>`_
- `Instrument Manager tonsil QPTIFF
  <https://zenodo.org/records/22107401>`_
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.metadata.json import parse_json_object

if TYPE_CHECKING:
    from collections.abc import Sequence


_XML_DECLARATION = re.compile(r"^\s*<\?xml\b[^>]*\?>")
_XML_DTD = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
_XML_ROOT = "PerkinElmer-QPI-ImageDescription"
_FUSION_VERSION = re.compile(r"Fusion\s+([0-9]+)(?:\.[0-9]+)*(?=$|\s)", re.IGNORECASE)
_IMAGE_TYPES = {"FullResolution", "ReducedResolution", "Thumbnail", "Overview", "Label"}
_PATH_LIKE_TEXT = re.compile(r"^(?:[/\\~]|[A-Z]:[/\\]|file:)|(?:^|[/\\\s])\.{1,2}[/\\]|\s/", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class ProfileChannel:
    """One nonblank cycle/channel record from a source acquisition profile."""

    marker: str
    cycle: int | None
    channel: int | None
    exposure_ms: float | None
    wavelength_nm: float | None = None
    clone: str | None = None
    reporter: str | None = None
    reagent_barcode: str | None = None
    dye: str | None = None
    marker_class: str | None = None


@dataclass(frozen=True, slots=True)
class FusionProtocol:
    """Experiment structure normalized from a Fusion profile or XPD object."""

    version: int | None
    cycles: int
    channels: tuple[ProfileChannel, ...]


type PageQuantity = int | float | bool | tuple[int | float, ...]


def _field(element: ET.Element, tag: str) -> ET.Element | None:
    """Read an optional singleton without silently accepting the first of several declarations."""
    fields = element.findall(tag)
    if len(fields) > 1:
        message = f"Expected one QPI field. Found repeated {tag} in {element.tag}."
        raise ReaderFormatError(message)
    return fields[0] if fields else None


def text(element: ET.Element, tag: str) -> str | None:
    """Return stripped nonempty text for a single XML field."""
    field = _field(element, tag)
    if field is None or not field.text:
        return None
    return field.text.strip() or None


def portable_text(value: str | None) -> str | None:
    """Return printable source text while excluding path-like values and URLs."""
    if not value or not value.strip() or not value.isprintable():
        return None
    if "://" in value or _PATH_LIKE_TEXT.search(value.strip()) or "\\" in value:
        return None
    return value


def _nonnegative_integer(value: str | None, *, maximum: int | None = None) -> int | None:
    """Parse a bounded decimal metadata value, treating unsupported text as absent."""
    if value is None or re.fullmatch(r"[0-9]{1,18}", value) is None:
        return None
    number = int(value)
    return number if maximum is None or number <= maximum else None


def _number(value: str | None) -> float | None:
    """Parse a finite floating-point value from optional metadata text."""
    if value is None:
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def _positive(value: str | None) -> float | None:
    """Retain only finite, strictly positive physical quantities."""
    number = _number(value)
    return number if number is not None and number > 0 else None


def _bool(value: str | None) -> bool | None:
    """Parse the case-insensitive XML flag spellings true and false."""
    if value is None:
        return None
    return {"true": True, "false": False}.get(value.lower())


def _integers(value: str | None, *, maximum: int | None = None) -> tuple[int, ...] | None:
    """Parse a comma- or whitespace-delimited integer list only when every item is valid."""
    if value is None:
        return None
    numbers = [_nonnegative_integer(item, maximum=maximum) for item in re.split(r"[,\s]+", value)]
    return tuple(number for number in numbers if number is not None) if None not in numbers else None


def parse_description(description: str, *, page_index: int) -> tuple[ET.Element, str]:
    """Parse one bounded description from a physical QPI page."""
    if _XML_DTD.search(description) is not None:
        message = (
            f"Expected QPI ImageDescription XML without DTDs or entity declarations. "
            f"Found an XML document type in IFD {page_index}."
        )
        raise ReaderFormatError(message)
    try:
        # Some Akoya tags declare UTF-16 even though TIFF stores the XML as ASCII.
        root = ET.fromstring(_XML_DECLARATION.sub("", description, count=1))  # noqa: S314 - DTDs are rejected above.
    except ET.ParseError as error:
        message = (
            f"Expected an XML document with the {_XML_ROOT} root. "
            f"Found malformed ImageDescription XML in IFD {page_index}."
        )
        raise ReaderFormatError(message) from error
    if root.tag != _XML_ROOT or (image_type := text(root, "ImageType")) is None or image_type not in _IMAGE_TYPES:
        message = (
            f"Expected a {_XML_ROOT} root and a supported ImageType. "
            f"Found an unrecognized QPI ImageDescription root or ImageType in IFD {page_index}."
        )
        raise ReaderFormatError(message)
    return root, image_type


type ScanFamily = Literal["cim", "fusion", "other"]


def scan_acquisition(descriptions: Sequence[ET.Element]) -> tuple[ScanFamily, str, str | None]:
    """Reconcile software and CIM profile evidence across measured pages.

    A producer may be missing on some pages. Keep the release with its
    producer and classify Fusion by major generation, independently of the
    XML description version. A CIM profile also identifies a scan on its own.
    """
    producers: set[str] = set()
    cim = False
    for root in descriptions:
        if software := portable_text(text(root, "AcquisitionSoftware")):
            producers.add(software)
        cim = cim or root.find("ScanProfile/ExperimentV4") is not None

    if len(producers) > 1:
        message = "Expected one AcquisitionSoftware declaration. Found conflicting acquisition generations or releases."
        raise ReaderFormatError(message)
    software = next(iter(producers), None)
    if match := _FUSION_VERSION.match(software or ""):
        if cim:
            message = "Found conflicting acquisition families from Fusion software and a CIM ExperimentV4 profile."
            raise ReaderFormatError(message)
        return "fusion", f"fusion{match[1]}", software
    if cim or (software and "instrument manager" in software.casefold()):
        return "cim", "cim_qptiff", software
    return "other", "qpi_other", software


def nominal_pixel_size_um(root: ET.Element) -> float | None:
    """Retrieve the explicitly named Opal/Vectra/inForm or CIM pixel size."""
    size = _positive(text(root, "PixelSizeMicrons") or text(root, "ScanProfile/.//ScanResolution/PixelSizeMicrons"))
    if size is None:
        nanometres = _positive(text(root, "ScanProfile/ExperimentV4/Resolution_nm"))
        size = None if nanometres is None else nanometres / 1000
    return size if size is not None and size > 0 else None


def _object(value: object) -> dict[str, object]:
    """Use a decoded JSON object or return an empty mapping for other optional values."""
    # The shared JSON decoder recursively builds dictionaries with string keys.
    return cast("dict[str, object]", value) if isinstance(value, dict) else {}


def _items(record: dict[str, object], field: str) -> Sequence[object]:
    """Preserve positions in Fusion arrays and distinguish a missing list from a malformed one."""
    value = record.get(field, [])
    if not isinstance(value, list):
        message = f"Expected an array in the Fusion protocol. Found a non-array {field} field."
        raise ReaderFormatError(message)
    return value


def marker_name(value: object) -> str | None:
    """Keep portable marker text and omit placeholders for empty channels."""
    if not isinstance(value, str):
        return None
    marker = value.strip()
    return portable_text(marker) if marker.casefold() not in {"--", "blank", "empty"} else None


def _reagent_text(value: object) -> str | None:
    """Keep portable reagent text, omitting the Fusion sentinel for unused fields."""
    if not isinstance(value, str):
        return None
    label = value.strip()
    # Fusion writes "None" when a reagent field does not apply.
    return portable_text(label) if label.casefold() != "none" else None


def fusion_protocol(experiment: dict[str, object]) -> FusionProtocol:
    """Extract named reagents at their original one-based well and item positions.

    Skip blank markers without compressing the numbering. Retain the total
    well count, including wells with no named channels.
    """
    wells = _items(experiment, "wells")
    version = experiment.get("formatVersion")
    channels = []

    for cycle_index, well in enumerate(wells, start=1):
        for channel_index, item in enumerate(_items(_object(well), "items"), start=1):
            record = _object(item)
            marker = marker_name(record.get("markerName"))
            if marker is None:
                continue

            exposure = record.get("exposure")
            # The shared JSON boundary checks that decoded integers and floats
            # are representable as finite float64.
            exposure_ms = (
                float(exposure)
                if isinstance(exposure, int | float) and not isinstance(exposure, bool) and exposure >= 0
                else None
            )

            channels.append(
                ProfileChannel(
                    marker,
                    cycle_index,
                    channel_index,
                    exposure_ms,
                    clone=_reagent_text(record.get("clone")),
                    reporter=_reagent_text(record.get("reporter")),
                    reagent_barcode=_reagent_text(record.get("barcode")),
                    dye=_reagent_text(record.get("dye")),
                )
            )

    return FusionProtocol(version if type(version) is int and version >= 0 else None, len(wells), tuple(channels))


def declared_index(root: ET.Element, field: str, *, minimum: int = 0) -> int | None:
    """Distinguish a missing XML integer from an invalid declaration."""
    declaration = _field(root, field)
    if declaration is None:
        return None
    number = _nonnegative_integer((declaration.text or "").strip())
    if number is None or number < minimum:
        message = f"Expected a single integer >= {minimum}. Found invalid or repeated {field}."
        raise ReaderFormatError(message)
    return number


def profile_channels(root: ET.Element) -> tuple[ProfileChannel, ...]:
    """Extract the supported Fusion or CIM metadata from the first full-resolution page."""
    profile = _field(root, "ScanProfile")
    if profile is None:
        return ()
    if (experiment := _field(profile, "ExperimentV4")) is not None:
        channels = []
        slots = set()
        for cycle in experiment.iterfind("Cycles/Cycle"):
            number = declared_index(cycle, "Index", minimum=1)
            for channel in cycle.iterfind("Channels/Channel"):
                marker = marker_name(text(channel, "MarkerName"))
                role = text(channel, "MarkerClass")
                if marker is None or role == "Blank":
                    continue
                index = declared_index(channel, "Index", minimum=1)
                if number is not None and index is not None:
                    if (number, index) in slots:
                        message = f"Found duplicate CIM measurement at cycle {number}, channel {index}."
                        raise ReaderFormatError(message)
                    slots.add((number, index))
                channels.append(
                    ProfileChannel(
                        marker,
                        number,
                        index,
                        _number(text(channel, "ExposureTime_ms")),
                        _positive(text(channel, "Wavelength_nm")),
                        dye=_reagent_text(text(channel, "DyeName")),
                        marker_class=_reagent_text(role),
                    )
                )
        return tuple(channels)

    content = (profile.text or "").strip()
    if not content.startswith("{"):
        return ()
    decoded = parse_json_object(content)
    return fusion_protocol(_object(decoded.get("experimentDescription"))).channels


def _marker_key(name: str) -> str:
    """Build a case-insensitive punctuation-free key for matching IFD and profile marker names."""
    # Some CIM releases sanitize punctuation when the marker is written to an IFD.
    return "".join(character for character in name.casefold() if character.isalnum()) or name


def match_profile(
    names: Sequence[str | None], channels: Sequence[ProfileChannel], *, cim_cycles: Sequence[int | None] | None = None
) -> tuple[ProfileChannel | None, ...]:
    """Align profile records with measured names, leaving uncertain matches empty.

    Group by punctuation-insensitive marker, then by exact case-insensitive
    spelling. For repeated CIM markers, match known cycles first. Otherwise
    pair occurrences only when both sides have the same number of entries.
    The return order always follows the measured pages.
    """
    profile: dict[str, dict[str, list[ProfileChannel]]] = defaultdict(lambda: defaultdict(list))
    for channel in channels:
        profile[_marker_key(channel.marker)][channel.marker.casefold()].append(channel)

    pages: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for index, name in enumerate(names):
        if name is not None:
            pages[_marker_key(name)][name.casefold()].append(index)

    result: list[ProfileChannel | None] = [None] * len(names)
    for key, page_names in pages.items():
        profile_names = profile.get(key, {})
        for name, indices in page_names.items():
            records = profile_names.get(name, ())

            # Use punctuation-normalized matching only for an unambiguous spelling pair.
            if not records and len(page_names) == len(profile_names) == 1:
                records = next(iter(profile_names.values()))

            if cim_cycles is not None and len(records) > 1:
                _assign_cycles(result, indices, records, cim_cycles)
            elif len(indices) == len(records):
                for index, record in zip(indices, records, strict=True):
                    result[index] = record

    return tuple(result)


def _assign_cycles(
    result: list[ProfileChannel | None],
    indices: list[int],
    records: Sequence[ProfileChannel],
    cycles: Sequence[int | None],
) -> None:
    """Resolve repeated CIM markers by cycle before using occurrence order."""
    remaining = list(records)
    pending = list(indices)

    for cycle in {cycles[i] for i in indices} - {None}:
        matches = [record for record in records if record.cycle is not None and record.cycle - 1 == cycle]
        pages = [i for i in indices if cycles[i] == cycle]
        if len(pages) == len(matches):
            for page, match in zip(pages, matches, strict=True):
                result[page] = match
                pending.remove(page)
                remaining.remove(match)

    if len(remaining) == len(pending):
        for page, record in zip(pending, remaining, strict=True):
            result[page] = record


def page_quantities(root: ET.Element) -> dict[str, PageQuantity]:
    """Return recognized numeric and flag fields with units in their names."""
    result: dict[str, PageQuantity | None] = {
        "exposure_us": _nonnegative_integer(text(root, "ExposureTime")),
        "exposure_times_us": _integers(text(root, "ExposureTimeArray")),
        "signal_units_code": _nonnegative_integer(text(root, "SignalUnits"), maximum=255),
        "scale_factor": _positive(text(root, "ScaleFactor")),
        "normalized_units_factor": _positive(text(root, "NormalizedUnitsFactor")),
        "is_unmixed_component": _bool(text(root, "IsUnmixedComponent")),
        "autofluorescence_subtracted": _bool(text(root, "AutofluorescenceSubtracted")),
        "camera_gain": _positive(text(root, "CameraSettings/Gain")),
        "camera_binning": _nonnegative_integer(text(root, "CameraSettings/Binning")) or None,
        "camera_offset_counts": _nonnegative_integer(text(root, "CameraSettings/OffsetCounts")),
        "camera_bit_depth": _nonnegative_integer(text(root, "CameraSettings/BitDepth")) or None,
    }
    color = _integers(text(root, "Color"), maximum=255)
    if color is not None and len(color) == len("rgb"):
        result["color_rgb"] = color
    return {name: value for name, value in result.items() if value is not None}
