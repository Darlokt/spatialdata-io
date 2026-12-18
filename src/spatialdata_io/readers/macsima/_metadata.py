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
clone and fluorophore are interpreted only for requested table rows.

References
----------
- `OMAP-10 MICS exports <https://doi.org/10.5281/zenodo.7875938>`_
- `OMAP-23 ScanType exports <https://doi.org/10.5281/zenodo.14008816>`_
- `OME-TIFF plane mappings <https://ome-model.readthedocs.io/en/stable/ome-tiff/specification.html#the-tiffdata-element>`_
"""

from __future__ import annotations

import re
import warnings
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING
from uuid import UUID
from xml.etree import ElementTree as ET

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading, warn_user
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level
from spatialdata_io.readers.macsima._schemas import ChannelMetadata, exposure_ms, identifier, normalize_image_type

if TYPE_CHECKING:
    from pathlib import Path

    from ome_types import OME
    from ome_types.model import Pixels

    from spatialdata_io.readers._utils.image.tiff.selection import TiffLevelSelection
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.macsima._schemas import AcquisitionProfile, ImageType

type Fields = tuple[tuple[str, str], ...]
_CONTEXT = SourceIdentity("macsima", "channel image")
_PIXEL_TYPES = {
    "uint8": "uint8",
    "uint16": "uint16",
    "uint32": "uint32",
    "int8": "int8",
    "int16": "int16",
    "int32": "int32",
    "float": "float32",
    "double": "float64",
    "bit": "bool",
    "complex": "complex64",
    "double-complex": "complex128",
}


@dataclass(frozen=True, slots=True)
class Acquisition:
    """Known region identifiers that must agree before any cycle selection."""

    profile: AcquisitionProfile
    experiment: UUID | None
    plate: UUID | None
    well_id: UUID | None
    row: int | None
    column: int | None
    well: str | None
    roi_id: int | None


@dataclass(frozen=True, slots=True)
class Header:
    """One inspected YX plane with its acquisition identity and source annotations.

    Cycle and region fields are available before filtering. Keep the reagent
    and channel annotations in source form so only selected measurements need
    marker resolution and only table rows require optical metadata.
    """

    path: Path
    metadata_version: str | None
    level: TiffLevelSelection
    acquisition: Acquisition
    file_uuid: str | None
    cycle: int
    scan: str
    reagent_name: str
    reagent: Fields
    channel: Fields
    software: str | None
    preprocessor: str | None
    preprocessor_version: str | None

    @property
    def context(self) -> SourceIdentity:
        """Identify this measurement when reporting a channel failure."""
        return SourceIdentity("macsima", "channel image", self.metadata_version)

    def measurement(self) -> tuple[str, ImageType | None]:
        """Resolve the biological marker and type for a selected cycle."""
        context = self.context
        profile = self.acquisition.profile
        image_type = normalize_image_type(self.scan)
        if image_type is None:
            release = f" ({self.metadata_version})" if self.metadata_version else ""
            warn_user(
                f"macsima channel image{release} {self.path} has unknown image type {self.scan!r}. "
                "Keeping the original label."
            )
        with reading(context, self.path):
            if profile == "MICS cycle type":
                marker = self.reagent_name.partition("__")[0]
            else:
                marker = _value(self.reagent, "Biomarker") or _value(
                    self.channel,
                    "Dye",
                )
            if not marker or not marker.strip():
                message = "Expected a reagent marker or ScanType Dye. Found no marker."
                raise ReaderFormatError(message)
        return marker, image_type

    def table_row(self, marker: str, image_type: ImageType | None) -> ChannelMetadata:
        """Interpret optional optical and exposure fields only for emitted rows."""
        context = self.context
        with reading(context, self.path):
            if self.acquisition.profile == "MICS cycle type":
                suffix = self.reagent_name.partition("__")[2]
                clone = suffix if suffix.strip() else None
                exposure, unit = "Exposure time", "Exposure time unit"
            else:
                clone = _value(self.reagent + self.channel, "Clone")
                exposure, unit = "ExposureTime", "ExposureTimeUnit"

            text = _value(self.channel, exposure)
            return ChannelMetadata(
                marker,
                self.cycle,
                image_type or self.scan,
                self.acquisition.well,
                self.acquisition.roi_id,
                _value(self.reagent, "Fluorochrome"),
                clone,
                exposure_ms(
                    text,
                    _value(self.channel, unit) if text else None,
                ),
            )


def _value(fields: Fields, key: str) -> str | None:
    """Accept repeated declarations of one field only if their values agree."""
    values = {v for k, v in fields if k == key}
    if len(values) > 1:
        message = f"Expected one {key}. Found conflicting {key} {sorted(values)}."
        raise ReaderFormatError(message)
    return next(iter(values), None)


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


def _maps(root: ET.Element, ome: OME) -> dict[str, Fields]:
    """Pair original MapAnnotation IDs with the same records in model order."""
    annotations = root.findall("StructuredAnnotations/*")
    maps = [node for node in annotations if node.tag == "MapAnnotation"]
    parsed = ome.structured_annotations.map_annotations if ome.structured_annotations else []
    if len(maps) != len(parsed):
        message = "Expected matching OME MapAnnotation records. Found inconsistent map count."
        raise ReaderFormatError(message)

    # Multiple targets make a reference ambiguous. Ignore unrelated declarations.
    counts = Counter(node.get("ID") for node in annotations)
    result: dict[str, Fields] = {key: () for key, count in counts.items() if key and count == 1}
    for node, annotation in zip(maps, parsed, strict=True):
        key = node.get("ID", "")
        if key in result:
            result[key] = tuple((m.k, m.value) for m in annotation.value.ms if m.k and m.value and m.value.strip())
    return result


def _fields(owner: ET.Element | None, maps: dict[str, Fields]) -> Fields:
    """Collect only the annotation maps referenced by the specified OME element."""
    if owner is None:
        return ()
    values: list[tuple[str, str]] = []
    for ref in owner.findall("AnnotationRef"):
        key = ref.get("ID", "")
        if key not in maps:
            message = f"Expected a unique declared annotation. Found {owner.tag} AnnotationRef {key!r}."
            raise ReaderFormatError(message)
        values.extend(maps[key])
    return tuple(values)


def _identity(
    root: ET.Element,
    ome: OME,
    *,
    profile: AcquisitionProfile,
    roi: int | None,
) -> Acquisition:
    """Combine vendor UUIDs with well coordinates and ROI for region-wide consistency checks."""
    experiment = _owner(root, "Experiment", image=root.find("Image"))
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


def _cycle(image: Fields, channel: Fields, profile: AcquisitionProfile) -> int:
    """Require the Image and Channel maps to agree on a single numeric cycle."""
    image_key = "MICS cycle ID" if profile == "MICS cycle type" else "Cycle"
    cycles = {
        identifier(v, k) for fields, key in ((image, image_key), (channel, "Cycle")) for k, v in fields if k == key
    }
    if len(cycles) != 1:
        message = f"Expected one acquisition cycle. Found cycle values {sorted(cycles)}."
        raise ReaderFormatError(message)
    return cycles.pop()


def _software(instrument: Fields) -> str | None:
    """Compare both instrument version fields while allowing an optional leading v."""
    versions = [v for key in ("SoftwareVersion", "Software version") if (v := _value(instrument, key))]
    if len({re.sub(r"^[vV](?=[0-9])", "", v.strip()) for v in versions}) > 1:
        message = f"Expected one producer version. Found software versions {versions}."
        raise ReaderFormatError(message)
    return versions[0] if versions else None


def _check_plane(pixels: Pixels, level: TiffLevelSelection) -> None:
    """Require one single-sample YX measurement with matching OME and TIFF pixel types."""
    storage = level.storage
    if (pixels.size_c, pixels.size_z, pixels.size_t) != (1, 1, 1) or storage.axes != ("Y", "X"):
        message = (
            f"Expected one YX plane. Found axes {storage.axes}, SizeC/Z/T "
            f"{(pixels.size_c, pixels.size_z, pixels.size_t)}."
        )
        raise ReaderFormatError(message)
    if len(pixels.channels) != 1 or pixels.channels[0].samples_per_pixel not in (None, 1):
        message = f"Expected one single-sample Channel. Found {len(pixels.channels)} Channels."
        raise ReaderFormatError(message)
    if len(pixels.planes) > 1 or any((p.the_c, p.the_z, p.the_t) != (0, 0, 0) for p in pixels.planes):
        message = (
            f"Expected at most one Plane with TheC/TheZ/TheT zero. "
            f"Found {len(pixels.planes)} Plane records or nonzero index."
        )
        raise ReaderFormatError(message)
    if _PIXEL_TYPES.get(pixels.type.value) != storage.dtype.name:
        message = f"Expected stored {storage.dtype}. Found OME type {pixels.type.value}."
        raise ReaderFormatError(message)


def _local_plane(ome: OME, level: TiffLevelSelection) -> None:
    """Require the sole OME plane to map to IFD 0 of this file in top-left orientation."""
    pages = level.metadata.pages
    if not pages or len(pages) != 1 or pages[0].orientation not in (None, 1):
        message = "Expected one top-level IFD in default orientation. Found extra IFDs or unsupported orientation."
        raise ReaderFormatError(message)
    pixels = ome.images[0].pixels
    _check_plane(pixels, level)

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


def _profile(fields: Fields) -> tuple[AcquisitionProfile, str]:
    """Choose one Image annotation vocabulary and its raw acquisition type."""
    mics = _value(fields, "MICS cycle type")
    scan = _value(fields, "ScanType")
    if mics and not scan:
        return "MICS cycle type", mics
    if scan and not mics:
        return "ScanType", scan
    message = (
        f"Expected exactly one Image acquisition discriminator. Found MICS cycle type={mics!r}, ScanType={scan!r}."
    )
    raise ReaderFormatError(message)


def _header(ome: OME, root: ET.Element, level: TiffLevelSelection, path: Path) -> Header:
    """Bind one local plane to its original acquisition and annotation references.

    Use the parsed OME values for the plane and the original XML identifiers
    to resolve its reagent, instrument and channel annotations. Keep the
    image metadata version separate from the instrument software version.
    """
    image = root.find("Image")
    if image is None:
        message = "Expected one OME Image. Found missing Image."
        failure = ReaderFormatError(message)
        add_source_note(failure, _CONTEXT, path)
        raise failure
    with reading(_CONTEXT, path):
        maps = _maps(root, ome)
        fields = _fields(image, maps)
        version = _value(fields, "MetadataVersion")
    metadata_version = version.strip() if version else None
    context = SourceIdentity("macsima", "channel image", metadata_version)
    with reading(context, path):
        _local_plane(ome, level)
        profile, kind = _profile(fields)
        channel = _fields(image.find("Pixels/Channel"), maps)
        reagent = _owner(root, "Screen/Reagent")
        instrument = _owner(root, "Instrument", image=image)
        roi = _value(fields, "ROI ID" if profile == "MICS cycle type" else "RoiId")
        roi_id = identifier(roi, "ROI ID") if roi else None

    with reading(context, path):
        return Header(
            path=path,
            metadata_version=metadata_version,
            level=level,
            acquisition=_identity(root, ome, profile=profile, roi=roi_id),
            file_uuid=ome.uuid,
            cycle=_cycle(fields, channel, profile),
            scan=kind,
            reagent_name=next((r.name or "" for screen in ome.screens for r in screen.reagents), ""),
            reagent=_fields(reagent, maps),
            channel=channel,
            software=_software(_fields(instrument, maps)),
            preprocessor=_value(fields, "Preprocessor"),
            preprocessor_version=_value(fields, "PreprocessorVersion"),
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
    # Scope the identity projection to the document namespace, excluding extensions.
    try:
        root = ET.fromstring(description)  # noqa: S314 - Bounded, already parsed OME page description.
    except ET.ParseError as error:
        message = f"Expected OME XML with original IDs. Found {error!s}."
        failure = ReaderFormatError(message)
        add_source_note(failure, _CONTEXT, path)
        raise failure from error

    namespace = root.tag.removesuffix("OME")
    for node in root.iter():
        node.tag = node.tag.removeprefix(namespace) if node.tag.startswith(namespace) else "extension"
    return _header(tiff.ome, root, level, path)
