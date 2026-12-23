"""Resolve the acquisition annotations for one self-contained MACSima OME-TIFF plane.

MACS iQ View emits some IDs that ome-types repairs. Project the original
references from the bounded page description, keeping the parsed model for
the values. Only the Image, Channel, Reagent and Instrument maps observed
in the two releases supply scientific fields. An Image discriminator
selects the profile. MICS uses the screen reagent name. ScanType uses
the reagent Biomarker or Channel Dye. A TiffData reference may name a
renamed source only when its UUID identifies this same document.

Inspection closes every source. Reconcile cycle and region identity
before filtering, then resolve names for selected cycles. Exposure,
clone and fluorophore are interpreted once per emitted measurement.

References
----------
- `OMAP-10 MICS exports <https://doi.org/10.5281/zenodo.7875938>`_
- `OMAP-23 ScanType exports <https://doi.org/10.5281/zenodo.14008816>`_
- `OME-TIFF plane mappings <https://ome-model.readthedocs.io/en/stable/ome-tiff/specification.html#the-tiffdata-element>`_
"""

from __future__ import annotations

import re
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING
from uuid import UUID
from xml.etree import ElementTree as ET

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading, warn_user
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level
from spatialdata_io.readers.macsima._schemas import exposure_ms, identifier, normalize_image_type

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from ome_types import OME
    from ome_types.model import Map

    from spatialdata_io.readers._utils.image.tiff.selection import TiffLevelSelection
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.macsima._schemas import AnnotationProfile, ImageType

type Declaration = tuple[str, str]
type Fields = defaultdict[str, list[Declaration]]
_CONTEXT = SourceIdentity("macsima", "channel image")


def _value(entries: Sequence[Declaration]) -> str | None:
    """Check a consumed field for conflicts, retaining its original name for diagnostics."""
    if not entries:
        return None
    key, first = entries[0]
    for _, value in entries:
        if value != first:
            message = f"Expected one {key}. Found {first!r} and {value!r}."
            raise ReaderFormatError(message)
    return first


@dataclass(frozen=True, slots=True)
class Acquisition:
    """Profile and acquisition identifiers declared by one plane."""

    profile: AnnotationProfile
    experiment: UUID | None
    plate: UUID | None
    well_id: UUID | None
    row: int | None
    column: int | None
    well: str | None
    roi_id: int | None


@dataclass(frozen=True, slots=True)
class ChannelAnnotations:
    """Optional reagent and exposure annotations for one emitted plane."""

    fluorophore: str | None
    clone: str | None
    exposure_ms: float | None


@dataclass(frozen=True, slots=True)
class Header:
    """One inspected YX plane with its acquisition identity and source annotations.

    The profile determines the source of each field during inspection.
    Resolve the marker and image type for selected cycles. Validate reagent
    and exposure annotations only for emitted planes.
    """

    path: Path
    metadata_version: str | None
    level: TiffLevelSelection
    acquisition: Acquisition
    file_uuid: str | None
    cycle: int
    scan_code: str
    markers: tuple[Declaration, ...]
    clones: tuple[Declaration, ...]
    fluorophores: tuple[Declaration, ...]
    exposures: tuple[Declaration, ...]
    exposure_units: tuple[Declaration, ...]
    software_version: str | None
    preprocessor: str | None
    preprocessor_version: str | None

    @property
    def context(self) -> SourceIdentity:
        """Identify this measurement when reporting a channel failure."""
        return SourceIdentity("macsima", "channel image", self.metadata_version)

    def marker_and_image_type(self) -> tuple[str, ImageType | None]:
        """Resolve the biological marker and type for a selected cycle."""
        image_type = normalize_image_type(self.scan_code)
        if image_type is None:
            version = f" ({self.metadata_version})" if self.metadata_version else ""
            warn_user(
                f"macsima channel image{version} {self.path} has unknown scan code {self.scan_code!r}. "
                "This measurement has no assigned image type and cannot enter the nuclear image."
            )
        with reading(self.context, self.path):
            marker = _value(self.markers)
            if not marker or not marker.strip():
                message = "Expected a reagent marker or ScanType Dye. Found no marker."
                raise ReaderFormatError(message)
        return marker, image_type

    def annotations(self) -> ChannelAnnotations:
        """Resolve fluorophore, clone and exposure after image selection."""
        with reading(self.context, self.path):
            text = _value(self.exposures)
            return ChannelAnnotations(
                fluorophore=_value(self.fluorophores),
                clone=_value(self.clones),
                exposure_ms=exposure_ms(text, _value(self.exposure_units) if text else None),
            )


def _uuid(element: ET.Element | None) -> UUID | None:
    """Ignore document-local counters while retaining original vendor UUIDs."""
    if element is None:
        return None
    token = element.get("ID", "").rsplit(":", 1)[-1]
    try:
        return UUID(token)
    except ValueError:
        return None


def _owner(root: ET.Element, kind: str, *, image: ET.Element | None = None) -> ET.Element | None:
    """Follow an explicit image reference or require at most one possible metadata owner."""
    owners = root.findall(kind)
    if image is not None and (refs := image.findall(f"{kind}Ref")):
        if len(refs) == 1:
            matches = [item for item in owners if item.get("ID") == refs[0].get("ID")]
            if len(matches) == 1:
                return matches[0]
        message = f"Expected one referenced {kind}. Found unresolved {kind}Ref."
        raise ReaderFormatError(message)

    if len(owners) > 1:
        message = f"Expected at most one {kind}. Found {len(owners)} {kind}."
        raise ReaderFormatError(message)
    return owners[0] if owners else None


def _maps(root: ET.Element, ome: OME) -> dict[str, Sequence[Map.M]]:
    """Pair original MapAnnotation IDs with the same records in model order."""
    annotations = root.findall("StructuredAnnotations/*")
    maps = [node for node in annotations if node.tag == "MapAnnotation"]
    parsed = ome.structured_annotations.map_annotations if ome.structured_annotations else []
    if len(maps) != len(parsed):
        message = "Expected matching OME MapAnnotation records. Found inconsistent map count."
        raise ReaderFormatError(message)

    # Unique non-map annotations are valid targets but contribute no fields.
    counts = Counter(node.get("ID") for node in annotations)
    result: dict[str, Sequence[Map.M]] = {key: () for key, count in counts.items() if key and count == 1}
    for node, annotation in zip(maps, parsed, strict=True):
        key = node.get("ID", "")
        if key in result:
            result[key] = annotation.value.ms
    return result


def _fields(owner: ET.Element | None, maps: dict[str, Sequence[Map.M]]) -> Fields:
    """Group nonblank entries from directly referenced maps by their vendor key."""
    values: Fields = defaultdict(list)
    if owner is None:
        return values
    # Repeated references to the same map must not multiply its entries.
    for key in dict.fromkeys(ref.get("ID", "") for ref in owner.findall("AnnotationRef")):
        if key not in maps:
            message = f"Expected a unique declared annotation. Found {owner.tag} AnnotationRef {key!r}."
            raise ReaderFormatError(message)
        for entry in maps[key]:
            if entry.k and entry.value.strip():
                values[entry.k].append((entry.k, entry.value))
    return values


def _identity(
    root: ET.Element, image: ET.Element, ome: OME, *, profile: AnnotationProfile, roi: int | None
) -> Acquisition:
    """Combine vendor UUIDs with well coordinates and ROI for region-wide consistency checks."""
    experiment = _owner(root, "Experiment", image=image)
    plate = _owner(root, "Plate")
    well = _owner(root, "Plate/Well")
    declared = ome.plates[0].wells[0] if well is not None else None
    return Acquisition(
        profile=profile,
        experiment=_uuid(experiment),
        plate=_uuid(plate),
        well_id=_uuid(well),
        row=declared.row if declared is not None else None,
        column=declared.column if declared is not None else None,
        well=(declared.external_identifier or None) if declared is not None else None,
        roi_id=roi,
    )


def _cycle(entries: Sequence[Declaration]) -> int:
    """Require the Image and Channel maps to agree on a single numeric cycle."""
    cycles = {identifier(value, key) for key, value in entries}
    if len(cycles) != 1:
        message = f"Expected one acquisition cycle. Found cycle values {sorted(cycles)[:2]}."
        raise ReaderFormatError(message)
    return cycles.pop()


def _software_version(instrument: Fields) -> str | None:
    """Compare both instrument version fields while allowing an optional leading v."""
    versions = [v for key in ("SoftwareVersion", "Software version") if (v := _value(instrument[key]))]
    if len({re.sub(r"^[vV](?=[0-9])", "", v.strip()) for v in versions}) > 1:
        message = f"Expected one producer version. Found software versions {versions}."
        raise ReaderFormatError(message)
    return versions[0] if versions else None


def _validate_plane(ome: OME, level: TiffLevelSelection) -> None:
    """Require one single-sample OME YX plane mapped to IFD 0 in top-left orientation."""
    pages = level.metadata.pages
    if pages is None or len(pages) != 1 or pages[0].orientation not in (None, 1):
        message = "Expected one top-level IFD in default orientation. Found extra IFDs or unsupported orientation."
        raise ReaderFormatError(message)
    pixels = ome.images[0].pixels
    storage = level.storage
    sizes = pixels.size_c, pixels.size_z, pixels.size_t
    if sizes != (1, 1, 1) or storage.axes != ("Y", "X"):
        message = f"Expected one YX plane. Found axes {storage.axes}, SizeC/Z/T {sizes}."
        raise ReaderFormatError(message)
    if len(pixels.channels) != 1 or pixels.channels[0].samples_per_pixel not in (None, 1):
        message = f"Expected one single-sample Channel. Found {len(pixels.channels)} Channels."
        raise ReaderFormatError(message)
    if len(pixels.planes) > 1 or any((p.the_c, p.the_z, p.the_t) != (0, 0, 0) for p in pixels.planes):
        indices = [(p.the_c, p.the_z, p.the_t) for p in pixels.planes[:2]]
        message = f"Expected at most one Plane with TheC/TheZ/TheT zero. Found {indices}."
        raise ReaderFormatError(message)
    if pixels.type.numpy_dtype != storage.dtype.name:
        message = f"Expected stored {storage.dtype}. Found OME type {pixels.type.value}."
        raise ReaderFormatError(message)

    blocks = pixels.tiff_data_blocks
    if len(blocks) != 1:
        message = f"Expected one local TiffData block. Found {len(blocks)} TiffData blocks."
        raise ReaderFormatError(message)
    block = blocks[0]
    if (block.ifd, block.first_c, block.first_z, block.first_t) != (0, 0, 0, 0) or block.plane_count not in (None, 1):
        message = f"Expected one plane at IFD 0. Found TiffData {block}."
        raise ReaderFormatError(message)
    if block.uuid is not None and block.uuid.value != ome.uuid:
        message = f"Expected a self-contained OME file. Found foreign UUID {block.uuid.value}."
        raise ReaderFormatError(message)


def _header(ome: OME, description: str, level: TiffLevelSelection, path: Path) -> Header:
    """Bind one local plane to its original acquisition and annotation references.

    Use the parsed OME values for the plane and the original XML identifiers
    to resolve its reagent, instrument and channel annotations. Keep the
    image metadata version separate from the instrument software version.
    """
    with reading(_CONTEXT, path):
        root = _document(description)
        image = root.find("Image")
        if image is None:
            message = "Expected one OME Image. Found missing Image."
            raise ReaderFormatError(message)
        maps = _maps(root, ome)
        fields = _fields(image, maps)
        version = _value(fields["MetadataVersion"])
    metadata_version = version.strip() if version else None
    context = SourceIdentity("macsima", "channel image", metadata_version)
    with reading(context, path):
        _validate_plane(ome, level)
        channel = _fields(image.find("Pixels/Channel"), maps)
        reagent = _fields(_owner(root, "Screen/Reagent"), maps)
        instrument = _owner(root, "Instrument", image=image)

        mics = _value(fields["MICS cycle type"])
        scan = _value(fields["ScanType"])
        profile: AnnotationProfile
        if mics and not scan:
            profile, scan_code = "MICS cycle type", mics
            cycle_key, roi_key = "MICS cycle ID", "ROI ID"
            name = next((r.name or "" for screen in ome.screens for r in screen.reagents), "")
            marker, _, clone = name.partition("__")
            markers = (("Reagent Name", marker),)
            clones = (("Clone", clone),) if clone.strip() else ()
            exposure, unit = "Exposure time", "Exposure time unit"
        elif scan and not mics:
            profile, scan_code = "ScanType", scan
            cycle_key, roi_key = "Cycle", "RoiId"
            markers = tuple(reagent["Biomarker"] or channel["Dye"])
            clones = (*reagent["Clone"], *channel["Clone"])
            exposure, unit = "ExposureTime", "ExposureTimeUnit"
        else:
            message = f"Expected one acquisition discriminator. Found MICS cycle type={mics!r}, ScanType={scan!r}."
            raise ReaderFormatError(message)

        roi = _value(fields[roi_key])
        roi_id = identifier(roi, roi_key) if roi else None

        return Header(
            path=path,
            metadata_version=metadata_version,
            level=level,
            acquisition=_identity(root, image, ome, profile=profile, roi=roi_id),
            file_uuid=ome.uuid,
            cycle=_cycle(fields[cycle_key] + channel["Cycle"]),
            scan_code=scan_code,
            markers=markers,
            clones=clones,
            fluorophores=tuple(reagent["Fluorochrome"]),
            exposures=tuple(channel[exposure]),
            exposure_units=tuple(channel[unit]),
            software_version=_software_version(_fields(instrument, maps)),
            preprocessor=_value(fields["Preprocessor"]),
            preprocessor_version=_value(fields["PreprocessorVersion"]),
        )


def read_channel(file: ArtifactFile, path: Path) -> Header | None:
    """Read one OME measurement or warn and skip an ordinary TIFF preview.

    Recover original annotation references from the TIFF description before
    matching them to parsed values. A malformed OME export must fail even
    when the same region contains valid measurements.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Casting invalid \w*ID", category=UserWarning)
        warnings.filterwarnings("ignore", message=r"Reference to unknown ID", category=UserWarning)
        with reading(_CONTEXT, file):
            tiff = inspect_tiff(file, include_pages=True)
    description = tiff.pages[0].description if tiff.pages else ""
    if tiff.ome is None:
        if re.search(r"<(?:[\w.-]+:)?OME(?:[\s/>]|$)|openmicroscopy\.org/Schemas/OME/", description):
            message = "Expected complete OME XML. Found unparsed OME document."
            failure = ReaderFormatError(message)
            add_source_note(failure, _CONTEXT, path)
            raise failure
        warn_user(f"macsima: skipping TIFF without OME metadata at {path}.")
        return None

    with reading(_CONTEXT, tiff.path):
        level = select_level(tiff, None, 0)
    return _header(tiff.ome, description, level, path)


def _document(description: str) -> ET.Element:
    """Read original OME identifiers, excluding unrelated extension namespaces."""
    try:
        root = ET.fromstring(description)  # noqa: S314 - Bounded, already parsed OME page description.
    except ET.ParseError as error:
        message = f"Expected OME XML with original IDs. Found {error!s}."
        raise ReaderFormatError(message) from error

    namespace = root.tag.removesuffix("OME")
    for node in root.iter():
        node.tag = node.tag.removeprefix(namespace) if node.tag.startswith(namespace) else "extension"
    return root
