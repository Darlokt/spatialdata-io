"""Reconcile acquisition identities and order MACSima channels within one region.

Every known experiment, plate, well and ROI declaration constrains its whole
region. Within requested cycles, cycle number, marker (including the bleach
suffix) and logical path determine channel order. This deterministic tie
break carries no claim about acquisition time. Repeated labels are numbered
once in the full order before discovery selects any nuclear subset.
This is reader policy for processed planes. The vendor describes cycles
and acquisition types for raw fields, without assigning a chronological
order to tied processed planes.

References
----------
- `Miltenyi Biotec, MACSima Imaging System software manual, section 3.1.3
  <https://static.miltenyibiotec.com/asset/150655405641/document_1himiastl16uff4a1hnierro6n?content-disposition=inline#page=26>`_
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Literal

from spatialdata_io.readers._utils.errors import ReaderFormatError, reading
from spatialdata_io.readers.macsima._metadata import Acquisition

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path
    from uuid import UUID

    from spatialdata_io.readers.macsima._metadata import Header
    from spatialdata_io.readers.macsima._schemas import AnnotationProfile, ImageType


@dataclass(frozen=True, slots=True)
class Channel:
    """Bind the final label and biological marker to the original measurement."""

    source: Header
    marker: str
    image_type: ImageType | None
    name: str


@dataclass(frozen=True, slots=True)
class RegionAnnotations:
    """Declarations shared by every measurement before cycle or stain selection."""

    profile: AnnotationProfile
    well: str | None
    roi_id: int | None


def reconcile_identity(headers: Sequence[Header]) -> RegionAnnotations:
    """Check all acquisition identities and file UUIDs, then return the shared annotations."""
    documents: dict[str, Path] = {}
    known: dict[str, tuple[str | int | UUID, Path]] = {}
    missing: set[str] = set()
    for source in headers:
        with reading(source.context, source.path):
            if source.file_uuid is not None:
                uuid = source.file_uuid.lower()
                if uuid in documents:
                    message = f"Expected distinct channel files. Found duplicate UUID {uuid} from {documents[uuid]}."
                    raise ReaderFormatError(message)
                documents[uuid] = source.path

            for field in fields(Acquisition):
                value = getattr(source.acquisition, field.name)
                if value is None:
                    missing.add(field.name)
                    continue
                previous, path = known.setdefault(field.name, (value, source.path))
                if value != previous:
                    message = f"Expected one {field.name} per region. Found {value!r} versus {previous!r} from {path}."
                    raise ReaderFormatError(message)

    first = headers[0].acquisition
    return RegionAnnotations(
        profile=first.profile,
        well=None if "well" in missing else first.well,
        roi_id=None if "roi_id" in missing else first.roi_id,
    )


def select_channels(
    headers: Sequence[Header], *, cycles: frozenset[int] | None, channel_names: Literal["marker", "cycle_marker"]
) -> tuple[Channel, ...]:
    """Order and number the selected cycles before nuclear selection."""
    if cycles and (missing := cycles.difference(h.cycle for h in headers)):
        message = f"macsima: cycles {sorted(missing)} missing in region containing {headers[0].path}."
        raise ValueError(message)

    selected = []
    for source in headers:
        if cycles is not None and source.cycle not in cycles:
            continue
        marker, image_type = source.marker_and_image_type()
        base = f"{marker}_background" if image_type == "bleach" else marker
        if channel_names == "cycle_marker":
            base = f"R{source.cycle} {base}"
        selected.append(Channel(source, marker, image_type, base))

    # Discovery already supplies logical path order. A stable sort preserves it for ties.
    selected.sort(key=lambda c: (c.source.cycle, c.name))
    return _number_repeats(selected)


def _number_repeats(selected: Sequence[Channel]) -> tuple[Channel, ...]:
    """Add ordinal suffixes to all repeated labels before selecting the nuclear subset."""
    counts = Counter(c.name for c in selected)
    seen: Counter[str] = Counter()
    channels: dict[str, Channel] = {}
    for channel in selected:
        base = channel.name
        seen[base] += 1
        name = f"{base} ({seen[base]})" if counts[base] > 1 else base
        if name in channels:
            with reading(channel.source.context, channel.source.path):
                message = f"Expected unique channel names. Found {name!r} already used by {channels[name].source.path}."
                raise ReaderFormatError(message)
        channels[name] = channel if name == base else replace(channel, name=name)
    return tuple(channels.values())
