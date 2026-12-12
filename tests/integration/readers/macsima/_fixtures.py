"""Deterministic MACSiQView MICS and ScanType single-channel OME-TIFFs with explicit oracles."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal
from uuid import UUID
from xml.sax.saxutils import escape, quoteattr

import numpy as np
import tifffile
from xarray import DataArray, DataTree

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from numpy.typing import NDArray

type Profile = Literal["MICS", "ScanType"]
type ScanType = Literal["S", "B", "AF"]

_MICS_CYCLE_TYPES = {"S": "AntigenCycle", "B": "BleachCycle"}


@dataclass(frozen=True, slots=True)
class ChannelSpec:
    """Describe one exported MACSima channel and its acquisition metadata."""

    marker: str
    cycle: int
    fluorophore: str
    clone: str = ""
    scan: ScanType = "S"
    exposure_ms: str = "100.0"
    shape: tuple[int, int] = (12, 15)
    offset: tuple[int | float, int | float] | None = None
    well: str = "D01"
    roi: int = 1
    file_name: str | None = None
    extra_annotations: Mapping[str, str] = field(default_factory=dict)
    software_version: str | None = None


MICS_CHANNELS = (
    ChannelSpec("CD15", 1, "APC", clone="VIMC6", exposure_ms="2304.0", well="C-1"),
    ChannelSpec("DAPI", 1, "DAPI", exposure_ms="40.0", well="C-1"),
    ChannelSpec("Bcl 2", 2, "FITC", clone="REA872", exposure_ms="96.0", well="C-1"),
    ChannelSpec("CD1c", 2, "PE", clone="REA694", exposure_ms="144.0", well="C-1"),
)
SCAN_CHANNELS = (
    ChannelSpec("CD3", 1, "APC", clone="REA1151", exposure_ms="1212.52"),
    ChannelSpec("DAPI", 1, "DAPI", exposure_ms="51"),
    ChannelSpec("CD279", 2, "PE", clone="REA1165", exposure_ms="322.12"),
    ChannelSpec("CD66b", 4, "FITC", clone="REA306", exposure_ms="856.68"),
    ChannelSpec("DAPI", 15, "DAPI", scan="B", exposure_ms="51"),
)


def channel_pixels(spec: ChannelSpec, index: int) -> NDArray[np.uint16]:
    """Return unique deterministic values per channel and pixel."""
    rows, columns = spec.shape
    return (np.arange(rows * columns, dtype=np.uint32).reshape(rows, columns) + 1 + 1000 * index).astype(np.uint16)


def _map_annotation(identifier: str, values: Mapping[str, str]) -> str:
    entries = "".join(f"<M K={quoteattr(key)}>{escape(value)}</M>" for key, value in values.items())
    return f'<MapAnnotation ID="{identifier}"><Value>{entries}</Value></MapAnnotation>'


def _plane(offset: tuple[int | float, int | float] | None) -> str:
    if offset is None:
        # The downsampled public exports declare no plane positions.
        return '<Plane TheC="0" TheT="0" TheZ="0"/>'
    y, x = offset
    return (
        f'<Plane TheC="0" TheT="0" TheZ="0" PositionX="{x}" PositionXUnit="pixel" '
        f'PositionY="{y}" PositionYUnit="pixel"/>'
    )


def _annotations(spec: ChannelSpec, profile: Profile) -> dict[str, dict[str, str]]:
    """Mirror the annotation grouping of the public MICS and ScanType exports."""
    if profile == "MICS":
        return {
            "instrument": {
                "Instrument name": "SN0126.v1.5.1",
                "Software version": "v0.15.3" if spec.software_version is None else spec.software_version,
            },
            "reagent": {"Fluorochrome": spec.fluorophore, "Dilution factor": "50"},
            "channel": {
                "Exposure time": spec.exposure_ms,
                "Exposure time unit": "ms",
                "Cycle": str(spec.cycle),
                **({"Clone": spec.clone} if spec.clone else {}),
                "Dye": spec.marker,
            },
            "image": {
                "MICS cycle ID": str(spec.cycle),
                "MICS cycle type": _MICS_CYCLE_TYPES[spec.scan],
                "ROI ID": str(spec.roi),
                **spec.extra_annotations,
            },
        }
    is_dye = spec.marker == "DAPI"
    return {
        "channel": {
            "ExposureTime": spec.exposure_ms,
            "ExposureTimeUnit": "ms",
            "Cycle": str(spec.cycle),
            "Clone": spec.clone,
            "Dye": spec.marker,
        },
        "image": {
            "Cycle": str(spec.cycle),
            "ScanType": spec.scan,
            "RoiId": f"{spec.roi:03d}",
            "MetadataVersion": "v1.1",
            **spec.extra_annotations,
        },
        "objective": {"Name": "s-fluor-20x", "WorkingDistance": "6.4"},
        "instrument": {
            "Name": "MACSima Imaging System 1.5.1",
            "SoftwareVersion": "1.1.1" if spec.software_version is None else spec.software_version,
        },
        "reagent": {
            "Clone": spec.clone,
            "Fluorochrome": spec.fluorophore,
            "Biomarker": "" if is_dye else spec.marker,
        },
    }


def channel_ome_xml(  # noqa: PLR0913, RUF100 - Each argument is an independent OME field under test.
    spec: ChannelSpec,
    *,
    profile: Profile = "ScanType",
    file_name: str,
    index: int,
    physical_size: tuple[str, str] = ("0.17", "µm"),
) -> str:
    """Write OME-XML with the same element families as MACSiQView exports."""
    uuid = f"urn:uuid:{UUID(int=index + 1)}"
    size, unit = physical_size
    rows, columns = spec.shape
    reagent = f"{spec.marker}__{spec.clone}" if profile == "ScanType" or spec.clone else spec.marker
    annotations = "".join(
        _map_annotation(f"Annotation:{index}:{owner}", values) for owner, values in _annotations(spec, profile).items()
    )

    def ref(owner: str) -> str:
        return f'<AnnotationRef ID="Annotation:{index}:{owner}"/>'

    experiment = "{72175bdd-a242-40fc-a960-0f991dd761fc}"
    instrument_ref = '<InstrumentRef ID="Instrument:"/>' if profile == "MICS" else ""
    # Instrument and screen IDs are invalid in real exports; ome-types warns and casts them.
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06" UUID="{uuid}">'
        f'<Experiment ID="{experiment}"/>'
        f'<Plate ID="Plate:ddadd9b0-32f8-4bf9-bc13-aef2bb46b732" Name="01">'
        '<Well ID="Well:337946c0-1cc4-4dea-831a-9a49e4e07ad1" Row="4" Column="1" '
        f"ExternalIdentifier={quoteattr(spec.well)}/></Plate>"
        f'<Screen ID="Screen:"><Reagent ID="Reagent:0" Name={quoteattr(reagent)}>{ref("reagent")}</Reagent></Screen>'
        f'<Instrument ID="Instrument:"><Detector ID="Detector:"/>{ref("instrument")}</Instrument>'
        f'<Image ID="Image:0" Name={quoteattr(file_name)}>'
        f'<ExperimentRef ID="{experiment}"/>{instrument_ref}'
        f'<Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" SizeX="{columns}" SizeY="{rows}" '
        f'SizeZ="1" SizeC="1" SizeT="1" PhysicalSizeX="{size}" PhysicalSizeXUnit="{unit}" '
        f'PhysicalSizeY="{size}" PhysicalSizeYUnit="{unit}">'
        f'<Channel ID="Channel:0:0" SamplesPerPixel="1" Name={quoteattr(spec.fluorophore)}>{ref("channel")}</Channel>'
        f'<TiffData FirstC="0" FirstT="0" FirstZ="0" IFD="0" PlaneCount="1">'
        f"<UUID FileName={quoteattr(file_name)}>{uuid}</UUID></TiffData>"
        f"{_plane(spec.offset)}</Pixels>{ref('image')}</Image>"
        f"<StructuredAnnotations>{annotations}</StructuredAnnotations></OME>"
    )


def default_file_name(spec: ChannelSpec) -> str:
    """Follow the public export naming scheme; readers must not depend on it."""
    clone = f"_C-{spec.clone}" if spec.clone else ""
    marker = spec.marker.replace(" ", "")
    return (
        f"C-{spec.cycle:03d}_S-000_{spec.scan}_{spec.fluorophore}_R-01_W-{spec.well}_ROI-"
        f"{spec.roi:02d}_A-{marker}{clone}.tif"
    )


def write_channel(  # noqa: PLR0913, RUF100 - Storage and metadata variants are explicit test inputs.
    directory: Path,
    spec: ChannelSpec,
    *,
    profile: Profile = "ScanType",
    index: int,
    physical_size: tuple[str, str] = ("0.17", "µm"),
    stored_name: str | None = None,
) -> NDArray[np.uint16]:
    """Write one-row-strip uncompressed pixels as the public exports do."""
    directory.mkdir(parents=True, exist_ok=True)
    file_name = spec.file_name or default_file_name(spec)
    pixels = channel_pixels(spec, index)
    tifffile.imwrite(
        directory / (stored_name or file_name),
        pixels,
        # MACSiQView stores UTF-8 OME-XML (for example "µm") in the ASCII TIFF tag.
        description=channel_ome_xml(
            spec, profile=profile, file_name=file_name, index=index, physical_size=physical_size
        ).encode(),
        metadata=None,
        photometric="minisblack",
        rowsperstrip=1,
    )
    return pixels


def write_stack(
    directory: Path,
    channels: Sequence[ChannelSpec],
    *,
    profile: Profile = "ScanType",
    physical_size: tuple[str, str] = ("0.17", "µm"),
    first_index: int = 0,
) -> list[NDArray[np.uint16]]:
    """Write one processed MACSima folder and return pixels in specification order."""
    return [
        write_channel(directory, spec, profile=profile, index=first_index + index, physical_size=physical_size)
        for index, spec in enumerate(channels)
    ]


def full_resolution(element: DataArray | DataTree) -> DataArray:
    """Return the full-resolution image of a single- or multiscale element."""
    if isinstance(element, DataTree):
        level = element["scale0"]["image"]
        assert isinstance(level, DataArray)
        return level
    return element


def write_xml(path: Path, xml: str, index: int = 0) -> None:
    """Store an edited declaration over the standard uncompressed test grid."""
    tifffile.imwrite(path, channel_pixels(SCAN_CHANNELS[0], index), description=xml.encode(), metadata=None)


def scan_xml(index: int = 0) -> str:
    """Return one measurement with owner-specific ScanType annotations."""
    return channel_ome_xml(SCAN_CHANNELS[index], file_name=f"{index}.tif", index=index)
