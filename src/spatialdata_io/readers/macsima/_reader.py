"""Read co-registered MACSima measurements from processed MACS iQ View exports.

Each selected region contributes lazy images on one calibrated grid.
The import record links each image to its region and describes the
measurements in channel order. Inspection and annotation handling are eager.

References
----------
- `Miltenyi Biotec, MACS iQ View processing and registration
  <https://static.miltenyibiotec.com/asset/150655405641/document_pqr9fnu8q962n9lcl510jc9j7u/MACS_iQ_View_Analysis_Software_MACSima_Imaging_Platform_appnote#page=1>`_
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Literal, get_args

from spatialdata import SpatialData

from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS
from spatialdata_io.readers._utils.elements import select_elements, select_indices, select_names
from spatialdata_io.readers._utils.errors import warn_user
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.provenance import set_reader_provenance
from spatialdata_io.readers.macsima._images import align_planes, make_images
from spatialdata_io.readers.macsima._layout import Element, discover_layout, is_visible
from spatialdata_io.readers.macsima._schemas import MAX_ID

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.metadata.json import JsonValue
    from spatialdata_io.readers.macsima._channels import Channel, RegionAnnotations
    from spatialdata_io.readers.macsima._images import Alignment
    from spatialdata_io.readers.macsima._layout import MacsimaLayout, Region
    from spatialdata_io.readers.macsima._metadata import ChannelAnnotations


def _choice(name: str, value: str, choices: tuple[str, ...]) -> None:
    """Require one of the reader's literal option spellings."""
    if not isinstance(value, str):
        message = f"{name} must be a string."
        raise TypeError(message)
    if value not in choices:
        message = f"{name} must be one of {choices}, found {value!r}."
        raise ValueError(message)


def _region_names(layout: str, regions: Sequence[str] | None) -> frozenset[str] | None:
    """Restrict region filters to visible immediate subdirectories of a multi-region export."""
    _choice("layout", layout, ("single_region", "multiple_regions"))
    names = select_names(regions, "regions")
    if names and (
        layout != "multiple_regions" or any(not is_visible(name) or "/" in name or "\\" in name for name in names)
    ):
        message = "regions requires visible immediate folder names in layout='multiple_regions'."
        raise ValueError(message)
    return frozenset(names) if names else None


def _acquisition_record(region: Region, spacing_um: float) -> dict[str, JsonValue]:
    """Publish well and ROI here only if every plane declared them."""
    shared = region.annotations
    source: dict[str, JsonValue] = {"folder": region.name, "profile": shared.profile}
    if shared.well is not None:
        source["well"] = shared.well
    if shared.roi_id is not None:
        source["roi_id"] = str(shared.roi_id)
    return {
        "frame": region.frame,
        "units": "micrometer",
        "spacing_xy_um": [spacing_um, spacing_um],
        "source": source,
    }


def _channel_record(
    channel: Channel,
    annotations: ChannelAnnotations,
    shared: RegionAnnotations,
    alignment: Alignment,
) -> dict[str, JsonValue]:
    """Keep the original declarations distinct from the label, role and applied padding."""
    position = alignment.positions[channel.name]
    header = channel.source
    source: dict[str, JsonValue] = {
        "cycle": str(header.cycle),
        "scan": header.scan_code,
        "file_uuid": header.file_uuid,
        "software": header.software_version,
        "metadata_version": header.metadata_version,
        "preprocessor": header.preprocessor,
        "preprocessor_version": header.preprocessor_version,
        "position_yx_px": list(position) if position is not None else None,
    }
    if shared.well is None:
        source["well"] = header.acquisition.well
    if shared.roi_id is None:
        roi = header.acquisition.roi_id
        source["roi_id"] = str(roi) if roi is not None else None
    record: dict[str, JsonValue] = {
        "name": channel.name,
        "marker": channel.marker,
        "image_type": channel.image_type,
        "fluorophore": annotations.fluorophore,
        "clone": annotations.clone,
        "exposure_ms": annotations.exposure_ms,
        "source": source,
    }
    if padding := alignment.padding.get(channel.name):
        record["padding_yx"] = [list(pair) for pair in padding]
    return record


def _assemble(layout: MacsimaLayout, raster: RasterOptions) -> SpatialData:
    """Validate shared measurements once and give each image its own ordered records."""
    images: dict[str, DataArray | DataTree] = {}
    versions: set[str | None] = set()
    acquisitions: dict[str, JsonValue] = {}
    elements: dict[str, JsonValue] = {}
    for region in layout.regions:
        annotations = {c.name: c.source.annotations() for c in region.channels}
        versions.update(c.source.metadata_version for c in region.channels)
        alignment = align_planes(region)
        images.update(make_images(region, alignment, raster))
        acquisitions[region.region_id] = _acquisition_record(region, alignment.spacing_um)
        for key, channels in region.products():
            elements[key] = {
                "acquisition_id": region.region_id,
                "channels": [_channel_record(c, annotations[c.name], region.annotations, alignment) for c in channels],
            }

    for version in sorted(v for v in versions if v and not re.fullmatch(r"[vV]?1(?:[.][0-9]+)*", v)):
        warn_user(f"macsima: unfamiliar MetadataVersion {version!r}. Interpreted the declared acquisition fields.")
    result = SpatialData(images=images)
    version = versions.pop() if len(versions) == 1 else None
    record = set_reader_provenance(result.attrs, reader="macsima", format_version=version)
    record["acquisitions"] = acquisitions
    record["elements"] = elements
    return result


def macsima(  # noqa: PLR0913 - Independent scientific and raster options.
    path: str | Path,
    *,
    elements: Sequence[Element] | Literal["all"] | None = None,
    layout: Literal["single_region", "multiple_regions"] = "single_region",
    regions: Sequence[str] | None = None,
    cycles: Sequence[int] | None = None,
    nuclei_marker: str | None = None,
    channel_names: Literal["marker", "cycle_marker"] = "marker",
    scale_factors: Sequence[int] | Literal["auto"] = DEFAULT_SCALE_FACTORS,
    chunks: int | tuple[int, int, int] = DEFAULT_CHUNKS,
    path_policy: Literal["strict", "relaxed"] = "strict",
) -> SpatialData:
    """Read processed, co-registered MACSima OME-TIFFs from MACS iQ View.

    Supply one self-contained, single-plane TIFF per measurement. The
    reader records OME annotations in image channel order. See the
    :doc:`MACSima guide </readers/macsima>` for single and multiple regions.
    Supported profiles use the Image annotations ``MICS cycle type``
    (observed in OMAP-10) or ``ScanType`` (OMAP-23). Raw acquisitions
    and experiment backups are outside this contract.

    Parameters
    ----------
    path
        Directory containing processed regions or channel files.
    elements
        By default read ``fullres_image``. A nonempty sequence requires
        ``fullres_image``, ``nuclei_image`` or both in every selected region.
        Pass ``"all"`` to include the nuclear image wherever a DAPI stain
        remains after cycle filtering. An explicitly supplied marker must
        occur as a stain in every selected region.
    layout
        ``"single_region"`` reads one region recursively. With
        ``"multiple_regions"`` each visible immediate subdirectory
        represents a separate region. Files at the root are ignored.
    regions
        Distinct, nonblank immediate directory names in multiple-region mode.
        Omit to include all regions with TIFFs.
    cycles
        Nonnegative integer cycle IDs, required in every selected region.
        Omit to include all cycles. Nuclear selection follows this filter.
    nuclei_marker
        Exact stain marker before label formatting. Omit for DAPI or pass
        ``"DAPI"`` to require it even with ``elements="all"``. Requires nuclear
        image selection. Bleach, autofluorescence and unknown types stay
        in the full image only.
    channel_names
        ``"marker"`` uses marker names. ``"cycle_marker"`` prefixes
        ``R<cycle>`` and a space. Bleach adds ``_background``. Repeats receive
        suffixes ``(1)``, ``(2)``, and so on before selecting nuclear stains.
    scale_factors
        ``"auto"`` generates levels according to image and chunk size.
        Supply successive integer factors of at least two or ``()`` for
        native resolution only.
    chunks
        One positive size or a ``(c, y, x)`` tuple, by default
        ``(1, 1024, 1024)``.
    path_policy
        ``"strict"`` keeps resolved sources inside the dataset root.
        ``"relaxed"`` permits staged links to external sources.

    Returns
    -------
    SpatialData
        Lazy CYX images in the original dtype. Multiple regions prefix
        keys with ``region_001_``, ``region_002_``, etc., in lexical
        directory order before filtering. Empty folders retain their
        ordinals. Under ``attrs["spatialdata_io"]``, each ``elements``
        record holds ordered ``channels`` and an ``acquisition_id``
        pointing into ``acquisitions``. A single region uses ``region_001``.

    Raises
    ------
    TypeError
        An option has the wrong type.
    ValueError
        A selection is empty, repeated, incompatible or unavailable.
    ReaderFormatError, RasterFormatError
        Malformed TIFF or OME metadata, conflicting acquisition annotations,
        an invalid local plane mapping or incompatible grids.
    OSError
        A required file or directory cannot be accessed.

    Warns
    -----
    UserWarning
        A preview or empty region was skipped, the metadata version or
        scan code was unfamiliar, positions were missing on some planes,
        or the image required zero-padding.

    Notes
    -----
    The reader inspects headers eagerly and orders measurements by cycle,
    marker with bleach suffix and relative path. Within each region, images
    must have the same data type and matching square pixel sizes after
    conversion to µm.

    Whole-pixel X and Y positions locate the upper-left corner of each
    measurement. Missing positions default to (0, 0). The reader uses the
    minimum X and Y as the local origin and pads each channel with zeros
    to fit the grid. Nuclear stains share the full image grid
    when both images are requested. Otherwise only the requested image
    planes determine the grid. Scale maps pixel centres to micrometres
    in ``global`` or the independent region frame, such as ``region_002``.

    The reader checks calibration and any declared fluorophore, clone and
    exposure for each emitted plane. It records the original marker, normalized
    image type (None for unknown codes), fluorophore, clone and exposure
    in milliseconds. Its ``source`` records the scan code, decimal cycle
    string, document UUID, producer declarations and original YX position.
    ``padding_yx`` gives [[top, bottom], [left, right]] in pixels when
    applied. Keep TIFFs available until lazy reads or writes finish.
    A compressed strip may span a whole plane.

    References
    ----------
    - `Miltenyi Biotec, processing and registration in MACS iQ View
      <https://static.miltenyibiotec.com/asset/150655405641/document_pqr9fnu8q962n9lcl510jc9j7u/MACS_iQ_View_Analysis_Software_MACSima_Imaging_Platform_appnote#page=1>`_
    - `Miltenyi Biotec, MACSima Imaging System software manual, section 3.1.3
      <https://static.miltenyibiotec.com/asset/150655405641/document_1himiastl16uff4a1hnierro6n?content-disposition=inline#page=26>`_
    - `OMAP-10 <https://doi.org/10.5281/zenodo.18196366>`_ and
      `OMAP-23 <https://doi.org/10.5281/zenodo.18196452>`_ processed exports.

    Examples
    --------
    Read cycle 1 of region B in an experiment with directories A and B.

    >>> from spatialdata_io import macsima
    >>> sdata = macsima(
    ...     "experiment",
    ...     elements=("fullres_image",),
    ...     layout="multiple_regions",
    ...     regions=("B",),
    ...     cycles=(1,),
    ...     channel_names="cycle_marker",
    ...     scale_factors=(),
    ... )
    >>> elements = sdata.attrs["spatialdata_io"]["elements"]
    >>> [ch["name"] for ch in elements["region_002_fullres_image"]["channels"]]
    ['R1 CD3', 'R1 DAPI']

    Select the nuclear stain by its original marker and compare the
    cycle-prefixed label with the marker.

    >>> nuclear = macsima(
    ...     "experiment",
    ...     elements=("nuclei_image",),
    ...     layout="multiple_regions",
    ...     regions=("B",),
    ...     cycles=(1,),
    ...     nuclei_marker="DAPI",
    ...     channel_names="cycle_marker",
    ... )
    >>> elements = nuclear.attrs["spatialdata_io"]["elements"]
    >>> {ch["name"]: ch["marker"] for ch in elements["region_002_nuclei_image"]["channels"]}
    {'R1 DAPI': 'DAPI'}
    """
    products = select_elements(elements, get_args(Element)) or frozenset[Element](("fullres_image",))
    if nuclei_marker is not None:
        if not isinstance(nuclei_marker, str):
            message = "nuclei_marker must be a string."
            raise TypeError(message)
        if not nuclei_marker.strip() or (products != "all" and "nuclei_image" not in products):
            message = "nuclei_marker requires a nonblank marker and nuclear image selection."
            raise ValueError(message)

    folders = _region_names(layout, regions)
    cycle_ids = select_indices(cycles, "cycles")
    if cycle_ids and any(not 0 <= i <= MAX_ID for i in cycle_ids):
        message = "cycles must be in uint64 range."
        raise ValueError(message)
    _choice("channel_names", channel_names, ("marker", "cycle_marker"))

    raster = make_raster_options(scale_factors, chunks)
    discovered = discover_layout(
        path,
        elements=products,
        layout=layout,
        regions=folders,
        cycles=frozenset(cycle_ids) if cycle_ids else None,
        channel_names=channel_names,
        nuclei_marker=nuclei_marker,
        path_policy=path_policy,
    )
    return _assemble(discovered, raster)
