"""Read selected Akoya products on the grids of their measured QPI acquisitions.

One inventory fixes scan keys. Metadata-only references establish calibration
for masks and identity for alternate bit depths. Only emitted rasters build
pixel graphs. Keep their source files available until pixel computation finishes.

An extended-range reference and an ordinary 8-bit encoding are products of
one region. A supplied integer segmentation can stand alone on its measured
reference grid. Only selected images need acquisition protocol summaries.
The reader records exact region IDs in attributes and assigns ordinal keys
before subsetting to avoid coupling element names to the specimen.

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
from spatialdata_io.readers._akoya._images import display_names, read_scan, scan_attributes
from spatialdata_io.readers._akoya._labels import read_mask
from spatialdata_io.readers._akoya._metadata import portable_text
from spatialdata_io.readers._akoya._transforms import scan_placements, validate_xy_affine
from spatialdata_io.readers._utils.elements import select_elements
from spatialdata_io.readers._utils.errors import ReaderErrorContext
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.names import colliding_element_names, validate_element_name
from spatialdata_io.readers._utils.provenance import set_reader_provenance
from spatialdata_io.readers.phenocycler._layout import Element, Region, ScanPair, discover_layout
from spatialdata_io.readers.phenocycler._sidecars import read_sidecars

if TYPE_CHECKING:
    from spatialdata.transformations import Affine
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._akoya._images import QpiScan
    from spatialdata_io.readers._akoya._transforms import Placement
    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.metadata.json import JsonValue


def _names[T: str](values: Sequence[T] | None, option: str) -> tuple[T, ...] | None:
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


def _products(elements: Sequence[Element] | Literal["all"] | None, *, masks: bool) -> tuple[Element, ...]:
    """Include supplied masks and eligible companions during discovery."""
    selection = select_elements(elements, get_args(Element))
    selected: tuple[Element, ...]
    if selection == "all":
        selected = ("fullres_image", "companion_image") if not masks else get_args(Element)
    elif selection is None:
        selected = ("fullres_image",)
    else:
        selected = tuple(e for e in get_args(Element) if e in selection)
    return selected


def _selection(
    elements: Sequence[Element] | Literal["all"] | None,
    regions: Sequence[str] | None,
    files: Mapping[str, str | Path] | None,
    registrations: Mapping[str, Affine] | None,
    channel_names: Sequence[str] | None,
) -> tuple[tuple[Element, ...], tuple[str, ...] | None]:
    """Resolve requested products and the regions that need reference grids.

    Labels alone select exactly the supplied mask keys. With intensity
    images, the same mapping may cover a subset of selected regions.
    Each registration must refer to a supplied mask.
    """
    selected = _products(elements, masks=files is not None)
    chosen = _names(regions, "regions")
    if ("instance_labels" in selected) != (files is not None):
        message = "instance_labels and label_files must be supplied together."
        raise ValueError(message)

    if files is not None:
        _check_files(files, chosen)
        if selected == ("instance_labels",):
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


def _intensities(region: Region, elements: tuple[Element, ...]) -> dict[str, QpiScan]:
    """Exclude reference scans needed only to verify a companion or register a mask."""
    scans = {}
    if "fullres_image" in elements:
        scans["fullres_image"] = region.reference
    if isinstance(region.scans, ScanPair):
        scans["companion_image"] = region.scans.ordinary
    return scans


def _region_attributes(region: Region, grid: Placement) -> dict[str, JsonValue]:
    """Record the reference grid and compare sidecars with measured channel identities."""
    scan = region.reference
    reference: dict[str, JsonValue] = {"role": region.role, "shape_yx": list(grid.shape)}
    if scan.format_version is not None:
        reference["description_version"] = scan.format_version
    elif len(set(scan.page_versions)) > 1:
        reference["page_versions"] = list(scan.page_versions)
    if scan.pixel_size_um is not None:
        reference["pixel_size_um"] = list(scan.pixel_size_um)
    if scan.stage_position_um is not None:
        reference["stage_position_um"] = list(scan.stage_position_um)

    marker_names = {ch.marker for ch in scan.channels if ch.marker is not None}
    return {
        "reference": reference,
        "frame": grid.frame,
        "unit": grid.unit,
        **read_sidecars(
            region.xpd,
            region.channels_csv,
            names=marker_names,
            channel_count=len(scan.channels),
            detected_version=scan.format_version,
        ),
    }


def _assemble(
    regions: tuple[Region, ...], elements: tuple[Element, ...], names: tuple[str, ...] | None, raster: RasterOptions
) -> SpatialData:
    """Place the requested images and masks in their acquisition frames.

    Compute placements across references before building individual lazy
    images. Preserve measured channel identities separately from any
    display labels supplied by the caller.
    """
    grids = scan_placements(
        {region.prefix.removesuffix("_"): region.reference for region in regions}, reader="phenocycler"
    )
    images: dict[str, DataArray | DataTree] = {}
    labels: dict[str, DataArray | DataTree] = {}
    attrs: dict[str, JsonValue] = {}
    versions = set()

    for region in regions:
        grid = grids[region.prefix.removesuffix("_")]
        products: dict[str, JsonValue] = {}
        versions.add(region.reference.format_version)
        attrs[region.name] = _region_attributes(region, grid) | {"products": products}

        for product, scan in _intensities(region, elements).items():
            key = region.prefix + product
            coordinates = display_names(scan, names)
            images[key] = read_scan(
                scan,
                options=raster,
                channel_names=coordinates,
                placement=grid,
                context=ReaderErrorContext("phenocycler", product),
            )
            products[product] = {"key": key, **scan_attributes(scan, coordinates)}
            versions.add(scan.format_version)

        if region.mask is not None:
            key = region.prefix + "instance_labels"
            labels[key] = read_mask(
                region.mask, grid, options=raster, context=ReaderErrorContext("phenocycler", "segmentation mask")
            )
            matrix = region.mask.to_image or ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
            products["instance_labels"] = {"key": key, "labels_to_image": [list(row) for row in matrix]}

    result = SpatialData(images=images, labels=labels, attrs={"akoya": {"regions": attrs}})
    set_reader_provenance(
        result.attrs, reader="phenocycler", format_version=next(iter(versions)) if len(versions) == 1 else None
    )
    return result


def phenocycler(  # noqa: PLR0913 - Explicit scientific selections and raster options.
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
    See the :doc:`PhenoCycler guide </readers/phenocycler>` for paired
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
        before selection. ``attrs["akoya"]["regions"]`` maps exact stems to
        reference grids, product keys, measured channels and sidecar summaries.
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

    >>> from spatialdata_io import phenocycler
    >>> sdata = phenocycler("scans/Tonsil_Scan1.qptiff", scale_factors=())
    >>> image = sdata.images["fullres_image"]
    >>> window = image.isel(y=slice(8, 24), x=slice(16, 32)).compute()
    >>> window.shape
    (2, 16, 16)

    For a scan measuring DAPI followed by CD3, label the first channel
    Nuclei. Compare the source IDs with the new display labels.

    >>> renamed = phenocycler("scans/Tonsil_Scan1.qptiff", channel_names=("Nuclei", "CD3"))
    >>> products = renamed.attrs["akoya"]["regions"]["Tonsil_Scan1"]["products"]
    >>> [(ch["id"], ch["name"]) for ch in products["fullres_image"]["channels"]]
    [('DAPI', 'Nuclei'), ('CD3', 'CD3')]
    """
    selected, chosen = _selection(elements, regions, label_files, labels_to_image, channel_names)
    names = _names(channel_names, "channel_names")
    raster = make_raster_options(scale_factors, chunks)

    layout = discover_layout(
        path,
        elements=selected,
        optional_companion=elements == "all",
        regions=chosen,
        label_files=label_files or {},
        labels_to_image=labels_to_image or {},
        path_policy=path_policy,
    )

    keys = [
        validate_element_name(region.prefix + product, parameter="elements")
        for region in layout.regions
        for product in selected
        if product != "companion_image" or isinstance(region.scans, ScanPair)
        if product != "instance_labels" or region.mask is not None
    ]
    if collisions := colliding_element_names(keys):
        message = f"Duplicate output keys: {collisions}"
        raise ValueError(message)
    return _assemble(layout.regions, selected, names, raster)
