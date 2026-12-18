"""Order MACSima channels and identify nuclear stains within a single region.

Every known experiment, plate, well and ROI declaration constrains its whole
region. Within requested cycles, cycle number, marker (including the bleach
suffix) and logical path determine channel order. This deterministic tie
break carries no claim about acquisition time. Only matching stains enter
the nuclear subset. Repeated labels are numbered once in the full order.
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

from spatialdata_io.readers._utils.errors import ReaderFormatError, add_source_note
from spatialdata_io.readers.macsima._metadata import Acquisition

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from spatialdata_io.readers.macsima._metadata import Header
    from spatialdata_io.readers.macsima._schemas import ImageType


@dataclass(frozen=True, slots=True)
class Channel:
    """Bind the final label and biological marker to the original measurement."""

    source: Header
    marker: str
    image_type: ImageType | None
    name: str


def _reconcile(headers: Sequence[Header]) -> None:
    """Reject reused file UUIDs and inconsistent region identities even in omitted cycles."""
    documents: dict[str, Path] = {}
    for source in headers:
        if source.file_uuid is not None:
            uuid = source.file_uuid.lower()
            if uuid in documents:
                message = f"Expected distinct channel files. Found duplicate UUID {uuid} from {documents[uuid]}."
                failure = ReaderFormatError(message)
                add_source_note(failure, source.context, source.path)
                raise failure
            documents[uuid] = source.path

    for field in fields(Acquisition):
        known = {}
        for source in headers:
            value = getattr(source.acquisition, field.name)
            if value is not None:
                known.setdefault(value, source.path)
                if len(known) > 1:
                    message = f"Expected one {field.name} per region. Found conflicting {field.name} values {known}."
                    failure = ReaderFormatError(message)
                    add_source_note(failure, source.context, source.path)
                    raise failure


def select_channels(
    headers: Sequence[Header],
    *,
    cycles: frozenset[int] | None,
    channel_names: Literal["marker", "cycle_marker"],
    nuclei_marker: str | None,
    optional_marker: bool = False,
) -> tuple[tuple[Channel, ...], tuple[int, ...]]:
    """Order measurements and return indices of the selected nuclear stains.

    Region identity spans all cycles. Within the selected cycles, break
    ties by display label and logical path before numbering repeats. The
    nuclear subset retains that numbering even when emitted alone.
    """
    _reconcile(headers)
    if cycles and (missing := cycles.difference(h.cycle for h in headers)):
        message = f"macsima: cycles {sorted(missing)} missing in region containing {headers[0].path}."
        raise ValueError(message)

    selected = []
    for source in headers:
        if cycles is not None and source.cycle not in cycles:
            continue
        marker, kind = source.measurement()
        base = f"{marker}_background" if kind == "bleach" else marker
        if channel_names == "cycle_marker":
            base = f"R{source.cycle} {base}"
        selected.append(Channel(source, marker, kind, base))

    selected.sort(key=lambda c: (c.source.cycle, c.name, c.source.path.as_posix()))
    channels = _number_repeats(selected)
    nuclear = tuple(i for i, c in enumerate(channels) if c.image_type == "stain" and c.marker == nuclei_marker)
    if nuclei_marker and not nuclear and not optional_marker:
        message = f"macsima: no stain for nuclei_marker={nuclei_marker!r} in region containing {headers[0].path}."
        raise ValueError(message)
    return channels, nuclear


def _number_repeats(selected: Sequence[Channel]) -> tuple[Channel, ...]:
    """Add ordinal suffixes to all repeated labels before selecting the nuclear subset."""
    counts = Counter(c.name for c in selected)
    seen: Counter[str] = Counter()
    channels = []
    for c in selected:
        seen[c.name] += 1
        name = f"{c.name} ({seen[c.name]})" if counts[c.name] > 1 else c.name
        channels.append(c if name == c.name else replace(c, name=name))

    if len({c.name for c in channels}) != len(channels):
        message = f"Expected unique channel names after numbering. Found channel names {[c.name for c in channels]}."
        failure = ReaderFormatError(message)
        add_source_note(failure, selected[0].source.context, selected[0].source.path)
        raise failure
    return tuple(channels)
