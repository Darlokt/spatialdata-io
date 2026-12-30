"""Resolve the acquisition annotations for one self-contained MACSima OME-TIFF plane.

MACS iQ View emits some IDs that ome-types repairs. Resolve each reference
and its map entries together in the bounded page description. The shared
OME model supplies typed raster metadata. Only the Image, Channel,
Reagent and Instrument maps supply scientific fields. An Image discriminator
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

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, reading, warn_user
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level
from spatialdata_io.readers.macsima._schemas import exposure_ms, identifier, normalize_image_type

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from ome_types import OME

    from spatialdata_io.readers._utils.image.tiff.selection import TiffLevelSelection
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.macsima._schemas import AnnotationProfile, ImageType

type Declaration = tuple[str, str]
type Fields = defaultdict[str, list[Declaration]]
_CONTEXT = SourceIdentity("macsima", "channel image")


def _value[T](entries: Iterable[tuple[str, T]]) -> T | None:
    """Compare all declarations of a consumed field, after any unit or ID conversion."""
    items = iter(entries)
    first = next(items, None)
    if first is None:
        return None
    key, value = first
    for _, other in items:
        if other != value:
            message = f"Expected one {key}. Found {value!r} and {other!r}."
            raise ReaderFormatError(message)
    return value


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
    position_xy: tuple[str | None, str | None]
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
            if marker is None or not marker.strip():
                message = "Expected a reagent marker or ScanType Dye. Found no marker."
                raise ReaderFormatError(message)
        return marker, image_type

    def annotations(self) -> ChannelAnnotations:
        """Resolve fluorophore, clone and exposure after image selection."""
        with reading(self.context, self.path):
            unit = _value(self.exposure_units) if self.exposures else None
            return ChannelAnnotations(
                fluorophore=_value(self.fluorophores),
                clone=_value(self.clones),
                exposure_ms=_value((key, exposure_ms(text, unit)) for key, text in self.exposures),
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
        ref = refs[0].get("ID", "")
        owners = [item for item in owners if item.get("ID") == ref]
        if len(refs) != 1 or not ref.strip() or len(owners) != 1:
            message = f"Expected one referenced {kind}. Found unresolved or ambiguous {kind}Ref {ref!r}."
            raise ReaderFormatError(message)
        return owners[0]

    if len(owners) > 1:
        message = f"Expected at most one {kind}. Found {len(owners)} {kind}."
        raise ReaderFormatError(message)
    return owners[0] if owners else None


def _maps(root: ET.Element) -> dict[str, ET.Element]:
    """Index all unique annotation targets by their original, unrepaired IDs."""
    annotations = root.findall("StructuredAnnotations/*")
    counts = Counter(node.get("ID") for node in annotations)
    return {key: node for node in annotations if (key := node.get("ID")) and key.strip() and counts[key] == 1}


def _fields(owner: ET.Element | None, maps: dict[str, ET.Element]) -> Fields:
    """Group nonblank entries from directly referenced maps by their vendor key."""
    values: Fields = defaultdict(list)
    if owner is None:
        return values
    # Repeated references to the same map must not multiply its entries.
    for key in dict.fromkeys(ref.get("ID", "") for ref in owner.findall("AnnotationRef")):
        if key not in maps:
            message = f"Expected a unique declared annotation. Found {owner.tag} AnnotationRef {key!r}."
            raise ReaderFormatError(message)
        annotation = maps[key]
        if annotation.tag == "MapAnnotation":
            for entry in annotation.iterfind("Value/M"):
                if (name := entry.get("K")) and entry.text and entry.text.strip():
                    values[name].append((name, entry.text))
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
    if len(blocks) != 1 or pixels.metadata_only is not None or pixels.bin_data_blocks:
        message = (
            f"Expected one local TiffData block. Found {len(blocks)} TiffData blocks, "
            f"MetadataOnly={pixels.metadata_only is not None}, BinData={len(pixels.bin_data_blocks)}."
        )
        raise ReaderFormatError(message)
    # Shared inspection checks IFD and FirstC/Z/T bounds but allows excess planes.
    block = blocks[0]
    if block.plane_count not in (None, 1):
        message = f"Expected one plane at IFD 0. Found TiffData {block}."
        raise ReaderFormatError(message)
    if block.uuid is not None and block.uuid.value != ome.uuid:
        message = f"Expected a self-contained OME file. Found foreign UUID {block.uuid.value}."
        raise ReaderFormatError(message)


def _header(ome: OME, description: str, level: TiffLevelSelection, path: Path) -> Header:
    """Use the Image discriminator for cycle and reagent roles, independent of software release."""
    with reading(_CONTEXT, path):
        root = _document(description)
        image = _owner(root, "Image")
        if image is None:
            message = "Expected one OME Image. Found missing Image."
            raise ReaderFormatError(message)
        maps = _maps(root)
        fields = _fields(image, maps)
        version = _value(fields["MetadataVersion"])
    metadata_version = version.strip() if version else None
    context = SourceIdentity("macsima", "channel image", metadata_version)
    with reading(context, path):
        _validate_plane(ome, level)
        channel = _fields(image.find("Pixels/Channel"), maps)
        reagent_node = _owner(root, "Screen/Reagent")
        reagent = _fields(reagent_node, maps)
        instrument = _owner(root, "Instrument", image=image)

        mics = _value(fields["MICS cycle type"])
        scan = _value(fields["ScanType"])
        profile: AnnotationProfile
        if mics and not scan:
            profile, scan_code = "MICS cycle type", mics
            cycle_key = "MICS cycle ID"
            name = reagent_node.get("Name", "") if reagent_node is not None else ""
            marker, _, clone = name.partition("__")
            markers = (("Reagent Name", marker),)
            clones = (("Clone", clone),) if clone.strip() else ()
        elif scan and not mics:
            profile, scan_code = "ScanType", scan
            cycle_key = "Cycle"
            markers = tuple(reagent["Biomarker"] or channel["Dye"])
            clones = (*reagent["Clone"], *channel["Clone"])
        else:
            message = f"Expected one acquisition discriminator. Found MICS cycle type={mics!r}, ScanType={scan!r}."
            raise ReaderFormatError(message)

        cycles = fields[cycle_key] + channel["Cycle"]
        cycle = _value(("acquisition cycle", identifier(text, key)) for key, text in cycles)
        if cycle is None:
            message = "Expected one acquisition cycle. Found no Image or Channel cycle."
            raise ReaderFormatError(message)
        roi_id = _value((key, identifier(text, key)) for key, text in fields["RoiId"] + fields["ROI ID"])
        # Binary64 may round a fractional pixel offset to an integer.
        plane = image.find("Pixels/Plane")
        position = (plane.get("PositionX"), plane.get("PositionY")) if plane is not None else (None, None)

        return Header(
            path=path,
            metadata_version=metadata_version,
            level=level,
            acquisition=_identity(root, image, ome, profile=profile, roi=roi_id),
            file_uuid=ome.uuid,
            cycle=cycle,
            position_xy=position,
            scan_code=scan_code,
            markers=markers,
            clones=clones,
            fluorophores=tuple(reagent["Fluorochrome"]),
            exposures=(*channel["ExposureTime"], *channel["Exposure time"]),
            exposure_units=(*channel["ExposureTimeUnit"], *channel["Exposure time unit"]),
            software_version=_software_version(_fields(instrument, maps)),
            preprocessor=_value(fields["Preprocessor"]),
            preprocessor_version=_value(fields["PreprocessorVersion"]),
        )


def read_channel(file: ArtifactFile, path: Path) -> Header | None:
    """Inspect one measurement, skipping only genuine non-OME previews."""
    with reading(_CONTEXT, path):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"Casting invalid \w*ID", category=UserWarning)
            warnings.filterwarnings("ignore", message=r"Reference to unknown ID", category=UserWarning)
            tiff = inspect_tiff(file, include_pages=True)
        description = tiff.pages[0].description if tiff.pages else ""
        if tiff.ome is None:
            if re.search(r"<(?:[\w.-]+:)?OME(?:[\s/>]|$)|openmicroscopy\.org/Schemas/OME/", description):
                message = "Expected complete OME XML. Found unparsed OME document."
                raise ReaderFormatError(message)
            warn_user(f"macsima: skipping TIFF without OME metadata at {path}.")
            return None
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
