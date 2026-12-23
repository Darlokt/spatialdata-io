"""Read selected Akoya products on the grids of their measured QPI acquisitions.

One inventory fixes scan keys. Metadata-only references establish calibration
for masks and identity for alternate bit depths. Only emitted rasters build
pixel graphs. Keep their source files available until pixel computation finishes.

An extended-range reference and an ordinary 8-bit encoding are products of
one region. A supplied integer segmentation can stand alone on its measured
reference grid. Only selected images need acquisition protocol summaries.
Full inventory ranks identify acquisitions before subsetting. Each emitted
key points to its acquisition in the import record. Only source declarations
are shared across encodings. Each image keeps its own measured channels.

References
----------
- `Akoya, Phenochart 2.2.0, Appendix B, QPTIFF specification
  <https://www.quanterix.com/wp-content/uploads/2026/01/Phenochart-User-Guide-for-version-2.2.0.pdf#page=52>`_
- `HuBMAP, PhenoCycler-Fusion file organization
  <https://docs.hubmapconsortium.org/doi-pages/phenocycler>`_
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal, get_args

from spatialdata import SpatialData

from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS
from spatialdata_io.readers._akoya._images import read_scan
from spatialdata_io.readers._akoya._labels import read_mask
from spatialdata_io.readers._akoya._metadata import portable_text
from spatialdata_io.readers._akoya._transforms import scan_placements, validate_xy_affine
from spatialdata_io.readers._utils.elements import select_elements
from spatialdata_io.readers._utils.errors import SourceIdentity
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.provenance import set_reader_provenance
from spatialdata_io.readers.akoya_qptiff._layout import Element, discover_layout
from spatialdata_io.readers.akoya_qptiff._sidecars import read_sidecars

if TYPE_CHECKING:
    from spatialdata.transformations import Affine
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._akoya._images import QpiChannel, QpiScan
    from spatialdata_io.readers._akoya._transforms import Placement
    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.metadata.json import JsonValue
    from spatialdata_io.readers.akoya_qptiff._layout import QpiLayout, Region


def _names(values: Sequence[str] | None, option: str) -> tuple[str, ...] | None:
    """Keep portable identifiers in caller order and reject empty or repeated entries."""
    if values is None:
        return None
    if (
        isinstance(values, str | bytes)
        or not isinstance(values, Sequence)
        or any(not isinstance(value, str) for value in values)
    ):
        message = f"{option} must be a sequence of strings."
        raise TypeError(message)
    names = tuple(values)
    if not names or len(set(names)) != len(names) or any(portable_text(name) is None for name in names):
        message = f"{option} must contain unique, nonempty portable names."
        raise ValueError(message)
    return names


def _check_mapping(values: Mapping[str, object], option: str) -> None:
    """Require nonempty mappings keyed by portable scan stems."""
    if not isinstance(values, Mapping):
        message = f"{option} must be a mapping keyed by region."
        raise TypeError(message)
    if not values or any(not isinstance(key, str) or portable_text(key) is None for key in values):
        message = f"{option} requires nonempty portable region names."
        raise ValueError(message)


def _check_files(files: Mapping[str, str | Path], chosen: tuple[str, ...] | None) -> None:
    """Check each mask path and its membership in any explicit region selection."""
    _check_mapping(files, "label_files")
    if any(not isinstance(file, str | Path) for file in files.values()):
        message = "label_files values must be paths."
        raise TypeError(message)
    if any(not str(file).strip() for file in files.values()):
        message = "label_files paths cannot be blank."
        raise ValueError(message)
    if chosen is not None and files.keys() - set(chosen):
        message = "label_files must name selected regions."
        raise ValueError(message)


def _selection(
    elements: Sequence[Element] | Literal["all"] | None,
    regions: Sequence[str] | None,
    files: Mapping[str, str | Path] | None,
    registrations: Mapping[str, Affine] | None,
    channel_names: Sequence[str] | None,
) -> tuple[frozenset[Element] | Literal["all"], tuple[str, ...] | None]:
    """Resolve requested products and the regions that need reference grids.

    Labels alone select exactly the supplied mask keys. With intensity
    images, the same mapping may cover a subset of selected regions.
    Each registration must refer to a supplied mask.
    """
    selected = select_elements(elements, get_args(Element)) or frozenset[Element]({"fullres_image"})
    chosen = _names(regions, "regions")
    if selected != "all" and ("instance_labels" in selected) != (files is not None):
        message = "instance_labels and label_files must be supplied together."
        raise ValueError(message)

    if files is not None:
        _check_files(files, chosen)
        if selected == {"instance_labels"}:
            if channel_names is not None:
                message = "channel_names requires an intensity image."
                raise ValueError(message)
            if chosen is not None and set(chosen) != files.keys():
                message = "A labels-only read requires a mask for every requested region."
                raise ValueError(message)
            chosen = tuple(files)

    if registrations is not None:
        _check_mapping(registrations, "labels_to_image")
        if files is None or registrations.keys() - files.keys():
            message = "labels_to_image keys must identify supplied label_files."
            raise ValueError(message)
        for affine in registrations.values():
            validate_xy_affine(affine, option="labels_to_image")
    return selected, chosen


def _display_names(scan: QpiScan, names: tuple[str, ...] | None) -> tuple[str, ...]:
    """Choose source channel coordinates or check the length of the caller's override."""
    if names is None:
        return scan.channel_ids
    if len(names) != len(scan.channels):
        message = (
            f"channel_names has {len(names)} entries, but {scan.tiff.path.name!r} has {len(scan.channels)} channels."
        )
        raise ValueError(message)
    return names


def _scan_source(scan: QpiScan) -> dict[str, JsonValue]:
    """Keep XML versions, producer and nominal pitch with the encoding that declares them."""
    source: dict[str, JsonValue] = {"generation": scan.generation}
    if scan.description_version is not None:
        source["description_version"] = scan.description_version
    elif scan.page_versions:
        source["page_versions"] = list(scan.page_versions)
    if scan.software is not None:
        source["acquisition_software"] = scan.software
    if scan.nominal_pixel_size_um is not None:
        source["nominal_pixel_size_um"] = scan.nominal_pixel_size_um
    return source


def _acquisition_record(region: Region, grid: Placement) -> dict[str, JsonValue]:
    """Describe the shared grid and retain the reference evidence if its image is omitted."""
    scan = region.reference
    source: dict[str, JsonValue] = {
        "scan_stem": region.stem,
        "reference_encoding": region.reference_encoding,
        "shape_yx": list(grid.shape),
    }
    if scan.stage_position_um is not None:
        source["stage_position_um"] = list(scan.stage_position_um)
    if not any(image.scan is scan for image in region.images):
        source["reference"] = _scan_source(scan)
    if region.xpd or region.channels_csv:
        source.update(
            read_sidecars(
                region.xpd,
                region.channels_csv,
                names={name for ch in scan.channels if (name := ch.matching_name) is not None},
                channel_count=len(scan.channels),
            )
        )
    record: dict[str, JsonValue] = {"frame": grid.frame, "units": grid.unit, "source": source}
    if scan.slide_id is not None:
        record["slide_id"] = scan.slide_id
    if scan.pixel_size_um is not None:
        record["spacing_xy_um"] = list(scan.pixel_size_um)
    return record


def _channel_record(channel: QpiChannel, name: str) -> dict[str, JsonValue]:
    """Distinguish a display override, a unique channel ID and the original measurement."""
    source = channel.source_fields()
    record: dict[str, JsonValue] = {"name": name, "channel_id": channel.channel_id, "source": source}
    if channel.sample is not None:
        source["sample"] = channel.sample
    if label := channel.matching_name:
        record["source_name"] = label
    if channel.biomarker is not None:
        record["marker"] = channel.biomarker
        if channel.profile is not None and channel.profile.marker != channel.biomarker:
            source["profile_marker"] = channel.profile.marker
    elif channel.profile is not None:
        record["marker"] = channel.profile.marker
    if channel.profile is not None and channel.profile.clone is not None:
        record["clone"] = channel.profile.clone
    return record


def _image_record(scan: QpiScan, acquisition_id: str, names: tuple[str, ...]) -> dict[str, JsonValue]:
    """Keep annotated channels in C order. RGB sample roles alone carry no measurement annotations."""
    record: dict[str, JsonValue] = {"acquisition_id": acquisition_id, "source": _scan_source(scan)}
    first = scan.channels[0]
    if first.sample is None or first.matching_name or first.quantities or first.page_cycle is not None:
        record["channels"] = [_channel_record(ch, name) for ch, name in zip(scan.channels, names, strict=True)]
    return record


def _assemble(layout: QpiLayout, names: tuple[str, ...] | None, raster: RasterOptions) -> SpatialData:
    """Place every selected product on its reference grid and publish its acquisition link."""
    grids = scan_placements(
        {region.acquisition_id: region.reference for region in layout.regions}, reader="akoya_qptiff"
    )
    images: dict[str, DataArray | DataTree] = {}
    labels: dict[str, DataArray | DataTree] = {}
    acquisitions: dict[str, JsonValue] = {}
    elements: dict[str, JsonValue] = {}

    for region in layout.regions:
        acquisition_id = region.acquisition_id
        grid = grids[acquisition_id]
        acquisitions[acquisition_id] = _acquisition_record(region, grid)
        for image in region.images:
            coordinates = _display_names(image.scan, names)
            images[image.key] = read_scan(
                image.scan,
                options=raster,
                channel_names=coordinates,
                placement=grid,
                context=SourceIdentity("akoya_qptiff", image.key),
            )
            elements[image.key] = _image_record(image.scan, acquisition_id, coordinates)

        if mask := region.mask:
            labels[mask.key], _ = read_mask(
                mask.source, grid, options=raster, context=SourceIdentity("akoya_qptiff", "segmentation mask")
            )
            matrix = mask.source.to_image or ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
            elements[mask.key] = {"acquisition_id": acquisition_id, "labels_to_image": [list(row) for row in matrix]}

    result = SpatialData(images=images, labels=labels)
    record = set_reader_provenance(result.attrs, reader="akoya_qptiff")
    record["acquisitions"] = acquisitions
    record["elements"] = elements
    return result


def akoya_qptiff(  # noqa: PLR0913 - Explicit scientific selections and raster options.
    path: str | Path,
    *,
    elements: Sequence[Element] | Literal["all"] | None = None,
    regions: Sequence[str] | None = None,
    label_files: Mapping[str, str | Path] | None = None,
    labels_to_image: Mapping[str, Affine] | None = None,
    channel_names: Sequence[str] | None = None,
    scale_factors: Sequence[int] | Literal["auto"] = DEFAULT_SCALE_FACTORS,
    chunks: int | tuple[int, int, int] = DEFAULT_CHUNKS,
    path_policy: Literal["strict", "relaxed"] = "strict",
) -> SpatialData:
    """Read processed PhenoCycler, Instrument Manager or other Akoya QPI scans.

    Supported inputs include PhenoCycler-Fusion 1 and 2, CODEX Instrument
    Manager, Vectra brightfield, PhenoImager fluorescence and inForm components.
    For a HuBMAP deposit, pass the parent of both ``raw/images`` and
    ``lab_processed/images`` to include processed channel annotations.
    See the :doc:`Akoya QPTIFF guide </readers/akoya_qptiff>` for paired
    encodings and mask registration.

    Parameters
    ----------
    path
        Directory, processed QPTIFF or individual QPI component TIFF. A
        file fixes the reference. Directories prefer extended-range pixels.
    elements
        Pass ``"all"`` to include each available companion and supplied mask
        alongside its reference image.
        The default requires only ``fullres_image`` per selected region. Explicit
        choices replace defaults. ``companion_image`` requires a matching
        ordinary uint8 encoding of every extended reference.
        ``instance_labels`` emits a mask for each entry in ``label_files``.
    regions
        Exact scan stems including any scan suffix. Default selects all,
        or the mapped regions alone for a labels-only request.
    label_files
        Integer TIFF paths keyed by selected stem. Relative paths start at
        the input directory or direct file's parent. Supplying a mask without
        registration asserts the same extent, origin and orientation.
    labels_to_image
        Optional XY affine per supplied mask mapping label pixel coordinates
        to reference pixels. Required for cropped or resampled masks.
    channel_names
        Supply one unique display label per channel in measurement order.
        The same labels apply to every emitted image, so check that all
        scans use the same order. Renaming leaves the pixels and channel
        order unchanged. By default use biomarker, band or positional names.
    scale_factors
        Relative downsampling factors. The default ``"auto"`` uses the
        shared pyramid policy. Use an empty sequence for one resolution.
    chunks
        Image CYX chunks, default (1, 1024, 1024). Labels use the YX pair.
    path_policy
        Default ``"strict"`` requires contained discovered targets.
        ``"relaxed"`` permits staged links. Absolute overrides are allowed.

    Returns
    -------
    SpatialData
        Lazy CYX images and YX labels named by product. Multi-scan directories
        prefix keys with ``region_001_``, etc., in lexical inventory order
        before selection. ``attrs["spatialdata_io"]`` links
        each product in ``elements`` to its grid in ``acquisitions``. The
        records retain measured channels, scan stems and sidecar summaries.
        Stored intensities retain their dtype and order, including negative
        inForm values. Integer labels preserve instance IDs and background zero.
        No table is constructed.

    Raises
    ------
    TypeError
        An option has the wrong type.
    ValueError
        A selection or registration is invalid.
    ReaderFormatError, RasterFormatError
        A source is malformed, ambiguous or inconsistent.
    FileNotFoundError
        A required path is missing.

    Warns
    -----
    UserWarning
        If QPTIFF scans lack measured spacing or shared slide placement.
        A nonempty marker panel differs from the measured source names.

    Notes
    -----
    Matching positive TIFF X and Y resolutions in pixels per centimetre
    establish a square pixel size in micrometres.
    Calibrated scans share ``global`` only with a common known slide and
    stage origins, or when selected alone. Otherwise frames are regional
    or ``image_pixels`` for a single uncalibrated scan. Metadata is eager.
    A calibrated pixel centre maps to pixel spacing times
    ``(column + 0.5, row + 0.5)`` plus the stage origin when present. The label transform applies the
    supplied registration first. Shape ratios never establish registration.
    Keep inputs available until all requested pixels have been computed.
    A compressed strip can require decoding the entire strip even for a
    narrow crop. The reader leaves caller-owned mappings and affines intact.

    References
    ----------
    https://www.quanterix.com/wp-content/uploads/2026/01/Phenochart-User-Guide-for-version-2.2.0.pdf#page=52

    Examples
    --------
    Read a small window across both channels of a two-channel scan.

    >>> from spatialdata_io import akoya_qptiff
    >>> sdata = akoya_qptiff("scans/Tonsil_Scan1.qptiff", scale_factors=())
    >>> image = sdata.images["fullres_image"]
    >>> window = image.isel(y=slice(8, 24), x=slice(16, 32)).compute()
    >>> window.shape
    (2, 16, 16)

    For a scan measuring DAPI followed by CD3, label the first channel
    Nuclei. Compare the original labels with the new display labels.

    >>> renamed = akoya_qptiff("scans/Tonsil_Scan1.qptiff", channel_names=("Nuclei", "CD3"))
    >>> products = renamed.attrs["spatialdata_io"]["elements"]
    >>> [(ch["source_name"], ch["name"]) for ch in products["fullres_image"]["channels"]]
    [('DAPI', 'Nuclei'), ('CD3', 'CD3')]
    """
    selected, chosen = _selection(elements, regions, label_files, labels_to_image, channel_names)
    names = _names(channel_names, "channel_names")
    raster = make_raster_options(scale_factors, chunks)

    layout = discover_layout(
        path,
        elements=selected,
        regions=chosen,
        label_files=label_files or {},
        labels_to_image=labels_to_image or {},
        path_policy=path_policy,
    )

    return _assemble(layout, names, raster)
