"""Build a lazy channel-first image from the measured pages of a QPI scan.

The first TIFF Software tag identifies a PerkinElmer-QPI file. Each physical
image file directory (IFD) declares its role in the ImageDescription XML.
A thumbnail can have the same dimensions as a measured plane. Only pages
labelled ``FullResolution`` contribute pixels, in physical IFD order.

Monochrome planes must share a top-left YX grid and dtype. Each channel takes
its name from ``Biomarker``, then the optical band ``Name``, then a zero-based
``channel_<index>`` fallback. A single RGB page supplies three sample channels.
The output preserves the stored values and dtype. Display-name overrides
leave the source biomarker, band and page index available as channel metadata.

Inspection converts matching positive X and Y resolutions in pixels per
centimetre to micrometres per pixel. The 96 dpi display convention leaves
the scan uncalibrated. The shared TIFF reader opens each selected page on
demand, and the raster model builds the requested chunks and pyramid levels.

The reader compares measured descriptions, retains page versions when they
differ and accepts compatible unfamiliar releases. A grid-only inspection
skips reagent parsing. RGB sample roles remain separate from marker names.
Only the projected measurement fields enter public attributes.

References
----------
- `Akoya, Phenochart 2.2.0, Appendix B, QPTIFF specification
  <https://www.quanterix.com/wp-content/uploads/2026/01/Phenochart-User-Guide-for-version-2.2.0.pdf#page=52>`_
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import dask.array as da
from spatialdata.models import Image2DModel

from spatialdata_io.readers._akoya._metadata import (
    PageQuantity,
    ProfileChannel,
    declared_index,
    match_profile,
    nominal_pixel_size_um,
    page_quantities,
    parse_description,
    portable_text,
    profile_channels,
    scan_generation,
    text,
)
from spatialdata_io.readers._akoya._transforms import Placement, scan_grid
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.image.axes import normalize_raster_axes
from spatialdata_io.readers._utils.image.channels import raster_channel_names
from spatialdata_io.readers._utils.image.cyx import normalize_cyx_image
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_page

if TYPE_CHECKING:
    import xml.etree.ElementTree as ET
    from collections.abc import Sequence

    import numpy as np
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.image.tiff.metadata import TiffMetadata, TiffPageMetadata
    from spatialdata_io.readers._utils.metadata.json import JsonValue
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_TIFF_RGB_AXES = {"S", "Y", "X"}
_TIFF_MONO_AXES = {"Y", "X"}
_BLACK_IS_ZERO = 1  # TIFF PhotometricInterpretation


@dataclass(frozen=True, slots=True)
class QpiChannel:
    """A measured channel in the order of the output pixels.

    A monochrome page supplies one channel. RGB channels share a page index
    and differ by sample. Keep the original zero-based ``page_cycle`` separate
    from ``cycle``, which can also come from a matched CIM profile. Changing a
    display name leaves the marker and channel ID intact.
    """

    channel_id: str
    page_index: int
    biomarker: str | None
    band: str | None
    sample: str | None
    page_cycle: int | None
    cycle: int | None
    profile: ProfileChannel | None
    quantities: tuple[tuple[str, PageQuantity], ...]

    @property
    def marker(self) -> str | None:
        """A declared name usable for matching, independent of display names."""
        return self.biomarker or self.band

    def attributes(self, name: str) -> dict[str, JsonValue]:
        """Pair this channel's display name with its measured and matched profile metadata."""
        details: dict[str, JsonValue] = {k: list(v) if isinstance(v, tuple) else v for k, v in self.quantities}
        details.update(
            id=self.channel_id,
            source_name=self.sample or self.marker or self.channel_id,
            name=name,
            page_index=self.page_index,
            biomarker=self.biomarker,
            band_name=self.band,
            imaging_cycle_zero_based=self.page_cycle,
        )

        if self.profile is not None:
            profile = self.profile
            details.update(
                profile_cycle=profile.cycle,
                profile_channel=profile.channel,
                profile_exposure_ms=profile.exposure_ms,
                profile_wavelength_nm=profile.wavelength_nm,
                profile_clone=profile.clone,
                profile_reporter=profile.reporter,
                profile_reagent_barcode=profile.reagent_barcode,
                profile_dye=profile.dye,
                profile_marker_class=profile.marker_class,
            )

        return {key: value for key, value in details.items() if value is not None}


@dataclass(frozen=True, slots=True)
class QpiScan:
    """Scan metadata retained after closing the TIFF, with no channels for grid-only reads."""

    tiff: TiffMetadata
    pages: tuple[int, ...]
    shape: tuple[int, int]
    dtype: np.dtype[np.generic]
    generation: str
    format_version: str | None
    page_versions: tuple[str | None, ...]
    software: str | None
    slide_id: str | None
    pixel_size_um: tuple[float, float] | None
    nominal_pixel_size_um: float | None
    stage_position_um: tuple[float, float] | None
    channels: tuple[QpiChannel, ...]

    @property
    def channel_ids(self) -> tuple[str, ...]:
        """The source-derived channel coordinates in pixel array order."""
        return tuple(channel.channel_id for channel in self.channels)


def _spatial_shape(page: TiffPageMetadata) -> tuple[int, int]:
    """Return the YX dimensions in spatial order, independent of sample layout."""
    axes = tuple(axis.upper() for axis in page.axes)
    return page.shape[axes.index("Y")], page.shape[axes.index("X")]


def _validate_pages(
    pages: Sequence[TiffPageMetadata], *, context: ReaderErrorContext, path: ArtifactFile
) -> tuple[int, int]:
    """Return the shared YX shape of the full-resolution measurement pages.

    Permit RGB samples on a single page or one BlackIsZero plane per channel.
    Reject inconsistent grids and dtypes before stacking can promote pixels.
    """
    first = pages[0]
    for page in pages:
        axes = {axis.upper() for axis in page.axes}
        color_page = (
            len(pages) == 1
            and page.color == "rgb"
            and axes == _TIFF_RGB_AXES
            and page.samples_per_pixel == len(page.color)
        )
        mono_page = page.samples_per_pixel == 1 and axes == _TIFF_MONO_AXES and page.photometric == _BLACK_IS_ZERO
        if not (color_page or mono_page) or page.orientation not in {None, 1} or page.dtype.kind not in "iuf":
            raise ReaderFormatError(
                context=context,
                path=path,
                found=(
                    f"IFD {page.index} with axes {page.axes}, {page.samples_per_pixel} samples, "
                    f"dtype {page.dtype}, photometric {page.photometric}, and TIFF orientation {page.orientation}"
                ),
                expected="one top-left RGB page or BlackIsZero top-left YX pages with real numeric pixels",
            )

        if page.dtype != first.dtype or _spatial_shape(page) != _spatial_shape(first):
            raise ReaderFormatError(
                context=context,
                path=path,
                found=f"mismatched shape or dtype in full-resolution IFD {page.index}",
                expected="matching spatial shapes and dtypes for all full-resolution channels",
            )

    return _spatial_shape(first)


def _channel_ids(names: Sequence[str]) -> tuple[str, ...]:
    """Disambiguate repeated channel names without taking any literal source name."""
    # Reserve later source names too. For CD3, CD3, CD3 (2), the duplicate must become CD3 (3).
    taken = set(names)
    seen: set[str] = set()
    next_suffix: dict[str, int] = {}
    ids = []

    for name in names:
        channel_id = name
        if name in seen:
            suffix = next_suffix.get(name, 2)
            while (channel_id := f"{name} ({suffix})") in taken:
                suffix += 1
            next_suffix[name] = suffix + 1
            taken.add(channel_id)
        seen.add(name)
        ids.append(channel_id)

    return tuple(ids)


def _sample_value(value: float | tuple[int | float, ...] | None) -> int | float | tuple[int | float, ...] | None:
    """Keep finite sample extrema as a scalar or tuple, omitting the tag if any value is nonfinite."""
    if isinstance(value, tuple):
        if not all(math.isfinite(item) for item in value):
            return None
        return value[0] if len(value) == 1 else value
    return value if value is not None and math.isfinite(value) else None


def _channels(
    pages: Sequence[TiffPageMetadata],
    descriptions: Sequence[ET.Element],
    *,
    cim: bool,
    context: ReaderErrorContext,
    path: ArtifactFile,
) -> tuple[QpiChannel, ...]:
    """Match acquisition records to measured channels in physical page order.

    Derive stable IDs from RGB samples, marker names or band names before
    any display override. Match the profile by the original marker or band,
    since suffixes added to duplicate IDs have no acquisition meaning.
    Only CIM cycle indices can fill in a missing page cycle.
    """
    colors = raster_channel_names(pages[0].color, samples=True, ome=None)
    if colors is not None:
        pages = [pages[0]] * len(colors)
        descriptions = [descriptions[0]] * len(colors)

    markers = [text(root, "Biomarker") for root in descriptions]
    if any(value is not None and portable_text(value) is None for value in markers):
        raise ReaderFormatError(
            context=context, path=path, found="unsafe Biomarker", expected="portable target identifiers"
        )
    bands = [portable_text(text(root, "Name")) for root in descriptions]
    names = [marker or band for marker, band in zip(markers, bands, strict=True)]
    ids = _channel_ids(colors or [name or f"channel_{i}" for i, name in enumerate(names)])

    cycles = [declared_index(root, "ImagingCycle", context=context, path=path) for root in descriptions]
    records = match_profile(
        names, profile_channels(descriptions[0], context=context, path=path), cim_cycles=cycles if cim else None
    )

    channels = []
    for i, (page, root, profile) in enumerate(zip(pages, descriptions, records, strict=True)):
        cycle = cycles[i]
        if cim and profile is not None and profile.cycle is not None:
            if cycle is not None and cycle != profile.cycle - 1:
                raise ReaderFormatError(
                    context=context,
                    path=path,
                    found=f"IFD {page.index} page cycle {cycle}, CIM profile cycle {profile.cycle}",
                    expected="zero-based ImagingCycle equal to one-based CIM profile cycle minus one",
                )
            cycle = profile.cycle - 1

        quantities = page_quantities(root)
        for key, value in (("sample_min", page.min_sample_value), ("sample_max", page.max_sample_value)):
            if (bound := _sample_value(value)) is not None:
                quantities[key] = bound

        channels.append(
            QpiChannel(
                channel_id=ids[i],
                page_index=page.index,
                biomarker=markers[i],
                band=bands[i],
                sample=colors[i] if colors else None,
                page_cycle=cycles[i],
                cycle=cycle,
                profile=profile,
                quantities=tuple(quantities.items()),
            )
        )

    return tuple(channels)


def _full_resolution(
    metadata: TiffMetadata, *, context: ReaderErrorContext
) -> tuple[tuple[TiffPageMetadata, ...], tuple[ET.Element, ...], tuple[str | None, ...]]:
    """Return aligned measurement pages, XML descriptions and optional versions.

    Only the declared role distinguishes full-resolution measurements from
    same-size auxiliary pages. Keep the first measurement's version available
    for errors while parsing the remaining pages.
    """
    pages = metadata.pages or ()
    if not pages or not pages[0].software.startswith("PerkinElmer-QPI"):
        raise ReaderFormatError(
            context=context,
            path=metadata.path,
            found="a TIFF without the QPI Software signature",
            expected="a TIFF whose first Software tag begins with PerkinElmer-QPI",
        )

    full_pages: list[TiffPageMetadata] = []
    full_descriptions: list[ET.Element] = []
    versions: list[str | None] = []
    for page in pages:
        root, image_type = parse_description(
            page.description, page_index=page.index, context=context, path=metadata.path
        )
        if image_type != "FullResolution":
            continue

        number = declared_index(root, "DescriptionVersion", context=context, path=metadata.path)
        version = str(number) if number is not None else None
        if not full_pages:
            context = replace(context, detected_version=version)

        versions.append(version)
        full_pages.append(page)
        full_descriptions.append(root)

    if not full_pages:
        raise ReaderFormatError(
            context=context,
            path=metadata.path,
            found="no FullResolution pages",
            expected="at least one IFD declaring ImageType FullResolution",
        )
    return tuple(full_pages), tuple(full_descriptions), tuple(versions)


def _slide_id(descriptions: Sequence[ET.Element], *, context: ReaderErrorContext, path: ArtifactFile) -> str | None:
    """Return the consistent known slide identifier shared by the full-resolution pages."""
    # Unknown values cannot establish that separately saved scans share a slide.
    slides = {
        slide
        for root in descriptions
        if (slide := text(root, "SlideID")) is not None and slide.casefold() not in {"unknown", "none", "n/a"}
    }
    if len(slides) > 1 or any(portable_text(slide) is None for slide in slides):
        raise ReaderFormatError(
            context=context,
            path=path,
            found="conflicting SlideID fields or unsafe identifiers in the full-resolution pages",
            expected="one slide per full-resolution scan",
        )
    return next(iter(slides), None)


def inspect_scan(path: ArtifactFile, *, context: ReaderErrorContext, grid_only: bool = False) -> QpiScan:
    """Inspect a scan's acquisition metadata and grid without decoding pixels.

    A scan-wide version requires agreement on every measured page. A single
    known version can still identify a failure when some pages omit theirs.
    With ``grid_only=True``, skip reagent matching and return no channels.
    Calibration, slide identity and acquisition consistency still apply.
    """
    metadata = inspect_tiff(path, context=context, include_pages=True)
    pages, descriptions, versions = _full_resolution(metadata, context=context)
    version = versions[0] if len(set(versions)) == 1 else None

    known_versions = set(versions) - {None}
    context = replace(context, detected_version=next(iter(known_versions)) if len(known_versions) == 1 else None)

    generations = {scan_generation(root) for root in descriptions} - {"qpi_other"}
    if len(generations) > 1 or (
        any(g.startswith("fusion") for g in generations)
        and any(root.find("ScanProfile/ExperimentV4") is not None for root in descriptions)
    ):
        raise ReaderFormatError(
            context=context,
            path=path,
            found=f"conflicting acquisition generations {sorted(generations)}",
            expected="a single QPI acquisition family and generation",
        )
    generation = next(iter(generations), "qpi_other")

    # The first measured page carries the scan-wide profile.
    baseline = descriptions[0]
    shape = _validate_pages(pages, context=context, path=path)
    calibrated, stage = scan_grid(pages, context=context, path=path)
    nominal = nominal_pixel_size_um(baseline)

    return QpiScan(
        tiff=metadata,
        pages=tuple(page.index for page in pages),
        shape=shape,
        dtype=pages[0].dtype,
        generation=generation,
        page_versions=versions,
        format_version=version,
        software=portable_text(text(baseline, "AcquisitionSoftware")),
        slide_id=_slide_id(descriptions, context=context, path=path),
        pixel_size_um=calibrated,
        nominal_pixel_size_um=nominal,
        stage_position_um=stage,
        channels=()
        if grid_only
        else _channels(pages, descriptions, cim=generation == "cim_qptiff", context=context, path=path),
    )


def display_names(scan: QpiScan, names: tuple[str, ...] | None) -> tuple[str, ...]:
    """Choose source channel coordinates or check the length of the caller's override."""
    if names is None:
        return scan.channel_ids
    if len(names) != len(scan.channels):
        message = (
            f"channel_names has {len(names)} entries, but {scan.tiff.path.name!r} has {len(scan.channels)} channels."
        )
        raise ValueError(message)
    return names


def _read_pixels(scan: QpiScan, context: ReaderErrorContext) -> da.Array:
    """Build a lazy CYX array from the selected physical pages in channel order."""
    # Read the XML-selected IFDs directly. A series read would rebuild the
    # complete QPI series and pyramid index for every requested source tile.
    rasters = (read_tiff(select_page(scan.tiff, page, context=context), context=context) for page in scan.pages)
    if len(scan.pages) == 1:
        return normalize_cyx_image(next(rasters), None, context=context)[0]
    planes = [normalize_raster_axes(raster.data, raster.axes, target_axes=("y", "x")) for raster in rasters]
    return da.stack(planes, axis=0)


def read_scan(
    scan: QpiScan,
    *,
    options: RasterOptions,
    channel_names: tuple[str, ...],
    placement: Placement,
    context: ReaderErrorContext,
) -> DataArray | DataTree:
    """Construct one lazy QPI CYX image and optional generated pyramid."""
    pixels = _read_pixels(scan, replace(context, detected_version=scan.format_version))
    scale_factors = options.image_scale_factors(pixels, element=f"QPI scan {scan.tiff.path.name!r}")
    return Image2DModel.parse(
        pixels,
        dims=("c", "y", "x"),
        c_coords=list(channel_names),
        rgb=False,
        transformations={placement.frame: placement.transform},
        scale_factors=scale_factors,
        chunks=options.image_chunks(),
    )


def scan_attributes(scan: QpiScan, channel_names: tuple[str, ...]) -> dict[str, JsonValue]:
    """Build a portable summary of the scan, independent of filenames or raw XML."""
    attrs: dict[str, JsonValue] = {
        "generation": scan.generation,
        "description_version": scan.format_version,
        "software": scan.software,
        "pixel_size_um": None if scan.pixel_size_um is None else list(scan.pixel_size_um),
        "nominal_pixel_size_um": scan.nominal_pixel_size_um,
        "stage_position_um": None if scan.stage_position_um is None else list(scan.stage_position_um),
        "channels": [ch.attributes(name) for ch, name in zip(scan.channels, channel_names, strict=True)],
    }
    if len(set(scan.page_versions)) > 1:
        attrs["page_versions"] = list(scan.page_versions)
    return attrs
