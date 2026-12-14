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

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError, warn_user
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
_CONTEXT = ReaderErrorContext("macsima", "channel image")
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
    context: ReaderErrorContext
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

    def measurement(self) -> tuple[str, ImageType | None]:
        """Resolve the biological marker and type for a selected cycle."""
        profile = self.acquisition.profile
        image_type = normalize_image_type(self.scan, context=self.context, path=self.path)
        if profile == "MICS cycle type":
            marker = self.reagent_name.partition("__")[0]
        else:
            marker = _value(self.reagent, "Biomarker", self.path, self.context) or _value(
                self.channel, "Dye", self.path, self.context
            )
        if not marker or not marker.strip():
            raise ReaderFormatError(
                context=self.context, path=self.path, found="no marker", expected="a reagent marker or ScanType Dye"
            )
        return marker, image_type

    def table_row(self, marker: str, image_type: ImageType | None) -> ChannelMetadata:
        """Interpret optional optical and exposure fields only for emitted rows."""
        if self.acquisition.profile == "MICS cycle type":
            suffix = self.reagent_name.partition("__")[2]
            clone = suffix if suffix.strip() else None
            exposure, unit = "Exposure time", "Exposure time unit"
        else:
            clone = _value(self.reagent + self.channel, "Clone", self.path, self.context)
            exposure, unit = "ExposureTime", "ExposureTimeUnit"

        text = _value(self.channel, exposure, self.path, self.context)
        return ChannelMetadata(
            marker,
            self.cycle,
            image_type or self.scan,
            self.acquisition.well,
            self.acquisition.roi_id,
            _value(self.reagent, "Fluorochrome", self.path, self.context),
            clone,
            exposure_ms(
                text,
                _value(self.channel, unit, self.path, self.context) if text else None,
                context=self.context,
                path=self.path,
            ),
        )


def _value(fields: Fields, key: str, path: Path, context: ReaderErrorContext) -> str | None:
    """Accept repeated declarations of one field only if their values agree."""
    values = {v for k, v in fields if k == key}
    if len(values) > 1:
        raise ReaderFormatError(
            context=context, path=path, found=f"conflicting {key} {sorted(values)}", expected=f"one {key}"
        )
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


def _owner(
    root: ET.Element, kind: str, path: Path, context: ReaderErrorContext, *, image: ET.Element | None = None
) -> ET.Element | None:
    """Follow an explicit image reference or require at most one possible metadata owner."""
    owners = root.findall(kind)
    if image is not None and (refs := image.findall(f"{kind}Ref")):
        if len(refs) == 1:
            matches = [item for item in owners if item.get("ID") == refs[0].get("ID")]
            if len(matches) == 1:
                return matches[0]
        raise ReaderFormatError(
            context=context, path=path, found=f"unresolved {kind}Ref", expected=f"one referenced {kind}"
        )

    if len(owners) > 1:
        raise ReaderFormatError(
            context=context, path=path, found=f"{len(owners)} {kind}", expected=f"at most one {kind}"
        )
    return owners[0] if owners else None


def _maps(root: ET.Element, ome: OME, path: Path) -> dict[str, Fields]:
    """Pair original MapAnnotation IDs with the same records in model order."""
    annotations = root.findall("StructuredAnnotations/*")
    maps = [node for node in annotations if node.tag == "MapAnnotation"]
    parsed = ome.structured_annotations.map_annotations if ome.structured_annotations else []
    if len(maps) != len(parsed):
        raise ReaderFormatError(
            context=_CONTEXT, path=path, found="inconsistent map count", expected="matching OME MapAnnotation records"
        )

    # Multiple targets make a reference ambiguous. Ignore unrelated declarations.
    counts = Counter(node.get("ID") for node in annotations)
    result: dict[str, Fields] = {key: () for key, count in counts.items() if key and count == 1}
    for node, annotation in zip(maps, parsed, strict=True):
        key = node.get("ID", "")
        if key in result:
            result[key] = tuple((m.k, m.value) for m in annotation.value.ms if m.k and m.value and m.value.strip())
    return result


def _fields(owner: ET.Element | None, maps: dict[str, Fields], path: Path, context: ReaderErrorContext) -> Fields:
    """Collect only the annotation maps referenced by the specified OME element."""
    if owner is None:
        return ()
    values: list[tuple[str, str]] = []
    for ref in owner.findall("AnnotationRef"):
        key = ref.get("ID", "")
        if key not in maps:
            raise ReaderFormatError(
                context=context,
                path=path,
                found=f"{owner.tag} AnnotationRef {key!r}",
                expected="a unique declared annotation",
            )
        values.extend(maps[key])
    return tuple(values)


def _identity(  # noqa: PLR0913 - Original IDs and the typed well declaration come from the same document.
    root: ET.Element, ome: OME, *, profile: AcquisitionProfile, roi: int | None, path: Path, context: ReaderErrorContext
) -> Acquisition:
    """Combine vendor UUIDs with well coordinates and ROI for region-wide consistency checks."""
    experiment = _owner(root, "Experiment", path, context, image=root.find("Image"))
    plate = _owner(root, "Plate", path, context)
    well = _owner(root, "Plate/Well", path, context)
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


def _cycle(image: Fields, channel: Fields, profile: AcquisitionProfile, path: Path, context: ReaderErrorContext) -> int:
    """Require the Image and Channel maps to agree on a single numeric cycle."""
    image_key = "MICS cycle ID" if profile == "MICS cycle type" else "Cycle"
    cycles = {
        identifier(v, k, context=context, path=path)
        for fields, key in ((image, image_key), (channel, "Cycle"))
        for k, v in fields
        if k == key
    }
    if len(cycles) != 1:
        raise ReaderFormatError(
            context=context, path=path, found=f"cycle values {sorted(cycles)}", expected="one acquisition cycle"
        )
    return cycles.pop()


def _software(instrument: Fields, path: Path, context: ReaderErrorContext) -> str | None:
    """Compare both instrument version fields while allowing an optional leading v."""
    versions = [v for key in ("SoftwareVersion", "Software version") if (v := _value(instrument, key, path, context))]
    if len({re.sub(r"^[vV](?=[0-9])", "", v.strip()) for v in versions}) > 1:
        raise ReaderFormatError(
            context=context, path=path, found=f"software versions {versions}", expected="one producer version"
        )
    return versions[0] if versions else None


def _check_plane(pixels: Pixels, level: TiffLevelSelection, path: Path, context: ReaderErrorContext) -> None:
    """Require one single-sample YX measurement with matching OME and TIFF pixel types."""
    storage = level.storage
    if (pixels.size_c, pixels.size_z, pixels.size_t) != (1, 1, 1) or storage.axes != ("Y", "X"):
        raise ReaderFormatError(
            context=context,
            path=path,
            found=f"axes {storage.axes}, SizeC/Z/T {(pixels.size_c, pixels.size_z, pixels.size_t)}",
            expected="one YX plane",
        )
    if len(pixels.channels) != 1 or pixels.channels[0].samples_per_pixel not in (None, 1):
        raise ReaderFormatError(
            context=context, path=path, found=f"{len(pixels.channels)} Channels", expected="one single-sample Channel"
        )
    if len(pixels.planes) > 1 or any((p.the_c, p.the_z, p.the_t) != (0, 0, 0) for p in pixels.planes):
        raise ReaderFormatError(
            context=context,
            path=path,
            found=f"{len(pixels.planes)} Plane records or nonzero index",
            expected="at most one Plane with TheC/TheZ/TheT zero",
        )
    if _PIXEL_TYPES.get(pixels.type.value) != storage.dtype.name:
        raise ReaderFormatError(
            context=context, path=path, found=f"OME type {pixels.type.value}", expected=f"stored {storage.dtype}"
        )


def _local_plane(ome: OME, level: TiffLevelSelection, path: Path, context: ReaderErrorContext) -> None:
    """Require the sole OME plane to map to IFD 0 of this file in top-left orientation."""
    pages = level.metadata.pages
    if not pages or len(pages) != 1 or pages[0].orientation not in (None, 1):
        raise ReaderFormatError(
            context=context,
            path=path,
            found="extra IFDs or unsupported orientation",
            expected="one top-level IFD in default orientation",
        )
    pixels = ome.images[0].pixels
    _check_plane(pixels, level, path, context)

    blocks = pixels.tiff_data_blocks
    if len(blocks) != 1:
        raise ReaderFormatError(
            context=context, path=path, found=f"{len(blocks)} TiffData blocks", expected="one local TiffData block"
        )
    block = blocks[0]
    if (block.ifd, block.first_c, block.first_z, block.first_t) != (0, 0, 0, 0) or block.plane_count not in (None, 1):
        raise ReaderFormatError(context=context, path=path, found=f"TiffData {block}", expected="one plane at IFD 0")
    if block.uuid is not None and block.uuid.value != ome.uuid:
        raise ReaderFormatError(
            context=context, path=path, found=f"foreign UUID {block.uuid.value}", expected="a self-contained OME file"
        )


def _profile(fields: Fields, path: Path, context: ReaderErrorContext) -> tuple[AcquisitionProfile, str]:
    """Choose one Image annotation vocabulary and its raw acquisition type."""
    mics = _value(fields, "MICS cycle type", path, context)
    scan = _value(fields, "ScanType", path, context)
    if mics and not scan:
        return "MICS cycle type", mics
    if scan and not mics:
        return "ScanType", scan
    raise ReaderFormatError(
        context=context,
        path=path,
        found=f"MICS cycle type={mics!r}, ScanType={scan!r}",
        expected="exactly one Image acquisition discriminator",
    )


def _header(ome: OME, root: ET.Element, level: TiffLevelSelection, path: Path) -> Header:
    """Bind one local plane to its original acquisition and annotation references.

    Use the parsed OME values for the plane and the original XML identifiers
    to resolve its reagent, instrument and channel annotations. Record the
    declared metadata version in diagnostics for the selected measurement.
    """
    image = root.find("Image")
    if image is None:
        raise ReaderFormatError(context=_CONTEXT, path=path, found="missing Image", expected="one OME Image")
    maps = _maps(root, ome, path)
    fields = _fields(image, maps, path, _CONTEXT)
    version = _value(fields, "MetadataVersion", path, _CONTEXT)
    context = ReaderErrorContext("macsima", "channel image", version.strip() if version else None)
    _local_plane(ome, level, path, context)

    profile, kind = _profile(fields, path, context)
    channel = _fields(image.find("Pixels/Channel"), maps, path, context)
    reagent = _owner(root, "Screen/Reagent", path, context)
    instrument = _owner(root, "Instrument", path, context, image=image)
    roi = _value(fields, "ROI ID" if profile == "MICS cycle type" else "RoiId", path, context)
    roi_id = identifier(roi, "ROI ID", context=context, path=path) if roi else None

    return Header(
        path=path,
        context=context,
        level=level,
        acquisition=_identity(root, ome, profile=profile, roi=roi_id, path=path, context=context),
        file_uuid=ome.uuid,
        cycle=_cycle(fields, channel, profile, path, context),
        scan=kind,
        reagent_name=next((r.name or "" for screen in ome.screens for r in screen.reagents), ""),
        reagent=_fields(reagent, maps, path, context),
        channel=channel,
        software=_software(_fields(instrument, maps, path, context), path, context),
        preprocessor=_value(fields, "Preprocessor", path, context),
        preprocessor_version=_value(fields, "PreprocessorVersion", path, context),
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
        tiff = inspect_tiff(file, context=_CONTEXT, include_pages=True)
    description = tiff.pages[0].description if tiff.pages else ""
    if tiff.ome is None:
        if re.search(r"<(?:[\w.-]+:)?OME(?:[\s/>]|$)|openmicroscopy\.org/Schemas/OME/", description):
            raise ReaderFormatError(
                context=_CONTEXT, path=path, found="unparsed OME document", expected="complete OME XML"
            )
        warn_user(f"macsima: skipping TIFF without OME metadata at {path}.")
        return None

    level = select_level(tiff, None, 0, context=_CONTEXT)
    # Scope the identity projection to the document namespace, excluding extensions.
    try:
        root = ET.fromstring(description)  # noqa: S314 - Bounded, already parsed OME page description.
    except ET.ParseError as error:
        raise ReaderFormatError(
            context=_CONTEXT, path=path, found=str(error), expected="OME XML with original IDs"
        ) from error

    namespace = root.tag.removesuffix("OME")
    for node in root.iter():
        node.tag = node.tag.removeprefix(namespace) if node.tag.startswith(namespace) else "extension"
    return _header(tiff.ome, root, level, path)
