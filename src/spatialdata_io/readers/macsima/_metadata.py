"""Inspect one MACSima channel TIFF and interpret its OME acquisition metadata.

Each processed MACSima channel is a single-plane OME-TIFF: one OME ``Image``
whose ``Pixels`` have ``SizeC``, ``SizeZ`` and ``SizeT`` of one and match the
TIFF's YX shape. MACS iQ View describes the acquisition in OME map
annotations, grouped into several ``MapAnnotation`` records that repeat some
keys. Each acquisition profile has a distinct type annotation::

    <OME>
      <Plate><Well ExternalIdentifier="D01"/></Plate>              # the well
      <Screen><Reagent Name="CD15__VIMC6"/></Screen>                # MICS cycle type: marker__clone
      <Image><Pixels PhysicalSizeX="0.17" PhysicalSizeXUnit="µm" ...>
        <Plane PositionX="0" PositionXUnit="pixel" .../>            # optional
      </Pixels></Image>
      <StructuredAnnotations><MapAnnotation><Value>
        <M K="ScanType">S</M> ...
    </OME>

===========  ======================================================  ======================================
Field        ``MICS cycle type`` profile                             ``ScanType`` profile
===========  ======================================================  ======================================
Marker       screen reagent name before ``__``                       ``Biomarker``, else ``Dye``
Clone        screen reagent name after ``__``                        ``Clone``
Fluorophore  ``Fluorochrome``                                        ``Fluorochrome``, else ``Dye``
Cycle        ``Cycle``, else ``MICS cycle ID``                       ``Cycle``
Type         ``MICS cycle type``: ``AntigenCycle``, ``BleachCycle``  ``ScanType``: ``S``, ``B``, ``AF``
ROI          ``ROI ID``                                              ``RoiId``, zero-padded
Exposure     ``Exposure time``, ``Exposure time unit``               ``ExposureTime``, ``ExposureTimeUnit``
===========  ======================================================  ======================================

- Exactly one acquisition type key must be populated. Blank values count as
  absent. A key the reader uses must have one value across all groups; unread
  keys may differ (``Name`` names both the instrument and the objective).
- The optional ``MetadataVersion`` identifies the wire metadata version. The
  optional ``SoftwareVersion`` or ``Software version`` identifies the producer.
  Both producer aliases may be present when they name the same release.
- Marker, cycle and acquisition type are required. Cycles and ROI IDs are
  non-negative decimal integers within uint64; exposures are finite,
  non-negative milliseconds parsed as float64.
- The pixel size must be square, declared in µm or nm, and finite and
  positive in µm. Plane positions are optional; when present they must be
  integral and in pixel units.
"""

from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ome_types.model import UnitsLength

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.image import inspect_tiff, ome_pixel_sizes_um, require_matching_pixel_sizes
from spatialdata_io.readers.macsima._schemas import (
    EXPOSURE_UNIT,
    AcquisitionProfile,
    ChannelMetadata,
    normalize_image_type,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    import numpy as np
    from ome_types import OME
    from ome_types.model import Pixels

    from spatialdata_io.readers._utils.image import TiffMetadata
    from spatialdata_io.readers._utils.paths import ArtifactFile

_ARTIFACT = "channel image"
_SOFTWARE_VERSION_KEYS = ("SoftwareVersion", "Software version")
# MACSiQView declares pixel sizes in µm or nm; other units are unproved.
_PIXEL_SIZE_UNITS = frozenset({UnitsLength.MICROMETER, UnitsLength.NANOMETER})


@dataclass(frozen=True, slots=True)
class ChannelSource:
    """One inspected channel TIFF with normalized metadata and pixel geometry.

    ``tiff`` is the closed inspection result. Pixel graphs are built from it
    without reopening the file for metadata; the OME model never enters a graph.
    """

    tiff: TiffMetadata
    software_version: str | None
    format_version: str | None
    acquisition: AcquisitionProfile
    metadata: ChannelMetadata
    pixel_size_um: float
    offset_yx: tuple[int, int]
    shape_yx: tuple[int, int]
    dtype: np.dtype[np.generic]


@dataclass(frozen=True, slots=True)
class _Origin:
    """Error identity of the channel file being interpreted."""

    path: Path
    context: ReaderErrorContext

    def error(self, *, found: str, expected: str) -> ReaderFormatError:
        """Describe a channel metadata error with its source TIFF and reader context."""
        return ReaderFormatError(context=self.context, path=self.path, found=found, expected=expected)


@dataclass(frozen=True, slots=True)
class _Annotations:
    """Non-blank map-annotation values; repeated keys must agree when read.

    MACSiQView repeats keys across annotation groups. Unread keys may differ
    (``Name`` names both the instrument and the objective), but a key the
    reader interprets must have exactly one value.
    """

    values: Mapping[str, str]
    conflicting: frozenset[str]
    origin: _Origin

    def get(self, key: str) -> str | None:
        """Return an optional annotation value, raising if its declarations disagree."""
        if key in self.conflicting:
            raise self.origin.error(found=f"conflicting values for {key!r}", expected="one value per annotation key")
        return self.values.get(key)


@dataclass(frozen=True, slots=True)
class _SourceFields:
    """Raw annotation strings selected by one acquisition profile."""

    name: str | None
    cycle: str | None
    image_type: str
    roi: str | None
    fluorophore: str | None
    clone: str | None
    exposure: str | None
    exposure_unit: str | None


def _annotations(ome: OME, origin: _Origin) -> _Annotations:
    """Collect nonblank OME map values and track keys with conflicting declarations."""
    structured = ome.structured_annotations
    map_annotations = structured.map_annotations if structured is not None else []

    values: dict[str, str] = {}
    conflicting: set[str] = set()
    for annotation in map_annotations:
        for entry in annotation.value.ms:
            if entry.k is None or not entry.value.strip():
                continue
            # Keep the first value and record keys repeated with another value.
            if values.setdefault(entry.k, entry.value) != entry.value:
                conflicting.add(entry.k)

    return _Annotations(values, frozenset(conflicting), origin)


def _software_version(annotations: _Annotations) -> str | None:
    """Keep the literal producer release and require any alias to agree."""
    versions = tuple(value for key in _SOFTWARE_VERSION_KEYS if (value := annotations.get(key)) is not None)
    identities = {re.sub(r"^[vV](?=[0-9])", "", value.strip()) for value in versions}
    if len(identities) > 1:
        raise annotations.origin.error(
            found=f"conflicting software versions {sorted(versions)}",
            expected="one MACS iQ View release across 'SoftwareVersion' and 'Software version'",
        )
    return versions[0] if versions else None


def _non_negative_int(text: str, field: str, origin: _Origin) -> int:
    """Parse a non-negative decimal cycle or ROI ID for uint64 table storage."""
    expected = f"a non-negative decimal {field} in uint64 range [0, {2**64 - 1}]"
    if not text.strip().isdecimal():
        raise origin.error(found=f"{field} {text!r}", expected=expected)
    try:
        value = int(text)
    except ValueError as error:
        raise origin.error(found=f"{field} {text!r}", expected=expected) from error
    if value > 2**64 - 1:
        raise origin.error(found=f"{field} {text!r}", expected=expected)
    return value


def _exposure_ms(text: str | None, unit: str | None, origin: _Origin) -> float | None:
    """Parse an optional exposure in milliseconds and reject negative or nonfinite values."""
    if text is None:
        return None
    if unit is not None and unit != EXPOSURE_UNIT:
        raise origin.error(found=f"exposure unit {unit!r}", expected=f"exposure in {EXPOSURE_UNIT!r}")

    expected = "a finite non-negative number"
    try:
        exposure = float(text)
    except ValueError as error:
        raise origin.error(found=f"exposure {text!r}", expected=expected) from error
    if not math.isfinite(exposure) or exposure < 0:
        raise origin.error(found=f"exposure {text!r}", expected=expected)
    return exposure


def _well(ome: OME, origin: _Origin) -> str | None:
    """Return the external identifier of the single plate well, if recorded."""
    wells = [well for plate in ome.plates for well in plate.wells]
    if len(wells) > 1:
        raise origin.error(found=f"{len(wells)} plate wells", expected="at most one plate well")
    return (wells[0].external_identifier or None) if wells else None


def _reagent_name(ome: OME, origin: _Origin) -> str:
    """Return the name of the single screen reagent, or an empty string."""
    reagents = [reagent for screen in ome.screens for reagent in screen.reagents]
    if len(reagents) > 1:
        raise origin.error(found=f"{len(reagents)} screen reagents", expected="at most one screen reagent")
    return (reagents[0].name or "") if reagents else ""


def _mics_fields(ome: OME, annotations: _Annotations, image_type: str) -> _SourceFields:
    """Select the MICS cycle fields and the screen reagent that names the marker."""
    # The reagent name is "<marker>__<clone>", or just the marker for dyes.
    marker, _, clone = _reagent_name(ome, annotations.origin).partition("__")
    return _SourceFields(
        name=marker if marker.strip() else None,
        # Old exports lack "Cycle" and only record the MICS cycle ID.
        cycle=annotations.get("Cycle") or annotations.get("MICS cycle ID"),
        image_type=image_type,
        roi=annotations.get("ROI ID"),
        fluorophore=annotations.get("Fluorochrome"),
        clone=clone if clone.strip() else None,
        exposure=annotations.get("Exposure time"),
        exposure_unit=annotations.get("Exposure time unit"),
    )


def _scan_fields(annotations: _Annotations, image_type: str) -> _SourceFields:
    """Select the scan fields; antibodies are biomarkers and stains are dyes."""
    dye = annotations.get("Dye")
    return _SourceFields(
        name=annotations.get("Biomarker") or dye,
        cycle=annotations.get("Cycle"),
        image_type=image_type,
        roi=annotations.get("RoiId"),
        fluorophore=annotations.get("Fluorochrome") or dye,
        clone=annotations.get("Clone"),
        exposure=annotations.get("ExposureTime"),
        exposure_unit=annotations.get("ExposureTimeUnit"),
    )


def _acquisition(ome: OME, annotations: _Annotations) -> tuple[AcquisitionProfile, _SourceFields]:
    """Select the acquisition profile from the OME cycle annotations and read its channel fields."""
    mics_type = annotations.get("MICS cycle type")
    scan_type = annotations.get("ScanType")
    match (mics_type, scan_type):
        case (str(value), None):
            return "MICS cycle type", _mics_fields(ome, annotations, value)
        case (None, str(value)):
            return "ScanType", _scan_fields(annotations, value)

    raise annotations.origin.error(
        found=f"acquisition annotations 'MICS cycle type'={mics_type!r} and 'ScanType'={scan_type!r}",
        expected="exactly one non-empty 'MICS cycle type' or 'ScanType' annotation",
    )


def _channel_metadata(
    fields: _SourceFields, *, profile: AcquisitionProfile, well: str | None, origin: _Origin
) -> ChannelMetadata:
    """Validate and type the fields selected by the acquisition profile."""
    if fields.name is None:
        raise origin.error(found="no marker name", expected="a marker or dye name")
    if fields.cycle is None:
        raise origin.error(found="no cycle annotation", expected="the acquisition cycle")

    image_type = normalize_image_type(fields.image_type, profile=profile, context=origin.context, path=origin.path)
    return ChannelMetadata(
        # Bleach images share the marker of their stain image.
        name=f"{fields.name}_background" if image_type == "bleach" else fields.name,
        cycle=_non_negative_int(fields.cycle, "cycle", origin),
        image_type=image_type,
        well=well,
        roi=None if fields.roi is None else _non_negative_int(fields.roi, "ROI ID", origin),
        fluorophore=fields.fluorophore,
        clone=fields.clone,
        exposure_ms=_exposure_ms(fields.exposure, fields.exposure_unit, origin),
    )


def _shape_yx(tiff: TiffMetadata, pixels: Pixels, origin: _Origin) -> tuple[int, int]:
    """Require one two-dimensional plane whose TIFF and OME sizes agree."""
    if (pixels.size_c, pixels.size_z, pixels.size_t) != (1, 1, 1):
        raise origin.error(
            found=f"SizeC/Z/T {(pixels.size_c, pixels.size_z, pixels.size_t)}", expected="one plane per channel file"
        )

    level = tiff.series[0].levels[0]
    sizes = dict(zip(level.axes, level.shape, strict=True))
    if set(sizes) - {"Y", "X"} or (sizes.get("Y"), sizes.get("X")) != (pixels.size_y, pixels.size_x):
        raise origin.error(
            found=f"TIFF axes {level.axes} with shape {level.shape} for OME size {(pixels.size_y, pixels.size_x)}",
            expected="one YX plane matching the OME SizeY and SizeX",
        )
    return sizes["Y"], sizes["X"]


def _isotropic_pixel_size_um(tiff: TiffMetadata, pixels: Pixels, origin: _Origin) -> float:
    """Return the square pixel size in micrometers, declared in µm or nm."""
    for unit in (pixels.physical_size_x_unit, pixels.physical_size_y_unit):
        if unit not in _PIXEL_SIZE_UNITS:
            raise origin.error(found=f"physical size unit {unit.value!r}", expected="µm or nm")
    size_x, size_y = ome_pixel_sizes_um(tiff, series=0, axes=("x", "y"), context=origin.context)
    if size_x is None or size_y is None:
        raise origin.error(found=f"physical pixel size {(size_y, size_x)!r} (y, x)", expected="a finite positive size")
    require_matching_pixel_sizes(
        (size_y,), (size_x,), axes="y", context=origin.context, path=origin.path, expected="square pixels"
    )
    return size_x


def _offset_yx(pixels: Pixels, origin: _Origin) -> tuple[int, int]:
    """Return the plane's pixel offset on the ROI grid; absent positions mean the origin."""
    if len(pixels.planes) > 1:
        raise origin.error(found=f"{len(pixels.planes)} OME planes", expected="at most one plane")
    plane = pixels.planes[0] if pixels.planes else None
    if plane is None or (plane.position_y is None and plane.position_x is None):
        return 0, 0

    y, x = plane.position_y, plane.position_x
    units = (plane.position_y_unit, plane.position_x_unit)
    # MACSiQView records positions in pixels; any other unit would require
    # an unproved stage-to-pixel conversion, and truncation would shift data.
    if y is None or x is None or not (y.is_integer() and x.is_integer()) or units != (UnitsLength.PIXEL,) * 2:
        raise origin.error(
            found=f"plane position {(y, x)} in units {[unit.value for unit in units]}",
            expected="integral PositionY and PositionX in pixel units",
        )
    return int(y), int(x)


def read_channel(path: ArtifactFile) -> ChannelSource | None:
    """Inspect one candidate file once and interpret its MACSima OME metadata.

    Returns
    -------
    ChannelSource | None
        The normalized channel, or ``None`` for a TIFF without OME-XML, which
        is not a MACSima channel export.

    Raises
    ------
    ReaderFormatError
        If OME content violates a supported acquisition profile.
    RasterFormatError
        If the TIFF or its OME-XML is malformed.
    OSError
        If the file cannot be read. Inspection errors carry reader context.
    """
    origin = _Origin(path, ReaderErrorContext("macsima", _ARTIFACT))
    with warnings.catch_warnings():
        # MACSiQView IDs violate OME ID patterns; ome-types casts them and
        # then reports references to the original IDs. Both are benign.
        warnings.filterwarnings("ignore", message=r"Casting invalid \w*ID", category=UserWarning)
        warnings.filterwarnings("ignore", message=r"Reference to unknown ID", category=UserWarning)
        tiff = inspect_tiff(path, context=origin.context)

    ome = tiff.ome
    if ome is None:
        return None
    if len(ome.images) != 1:
        raise origin.error(found=f"{len(ome.images)} OME images", expected="one image per channel file")
    pixels = ome.images[0].pixels

    annotations = _annotations(ome, origin)
    declared_version = annotations.get("MetadataVersion")
    format_version = declared_version.strip() if declared_version is not None else None
    origin = _Origin(path, ReaderErrorContext("macsima", _ARTIFACT, detected_version=format_version))
    annotations = replace(annotations, origin=origin)
    software_version = _software_version(annotations)
    profile, fields = _acquisition(ome, annotations)

    return ChannelSource(
        tiff=tiff,
        software_version=software_version,
        format_version=format_version,
        acquisition=profile,
        metadata=_channel_metadata(fields, profile=profile, well=_well(ome, origin), origin=origin),
        pixel_size_um=_isotropic_pixel_size_um(tiff, pixels, origin),
        offset_yx=_offset_yx(pixels, origin),
        shape_yx=_shape_yx(tiff, pixels, origin),
        dtype=tiff.series[0].levels[0].dtype,
    )
