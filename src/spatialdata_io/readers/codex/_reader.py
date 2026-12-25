"""Assemble CODEX regional images, cell positions and expression tables.

A flat export can supply an image, a cell table or both. Named regions may
supply stitched Processor marker planes, a Nolan Uploader montage or a
QPTIFF reference. A CIM scan needs a Processor association. A Fusion
reference must be explicitly selected alongside a cell population.
Each image keeps its source channel order and calibration according
to its layout. An explicit image-to-table transform registers a raster to
the table's native region pixels.

Each selected table carries sparse cycle/channel expression. Its cell IDs
annotate radius-one display circles at the measured centroids, or a supplied
instance mask when the regional image is registered to the table. Mask
association preserves cell IDs and their native table positions. All raster
pixels remain lazy.

Image and mask share one resolved placement. When a table registration
is supplied its mapping into native table pixels precedes calibration.
Unregistered OME and QPI rasters keep their own measurement frames.

References
----------
- `Akoya, CODEX Processor outputs
  <https://help.codex.bio/codex/processor/technical-notes/expected-output>`_
- `Akoya, Phenochart 2.2.0, Appendix B, QPTIFF specification
  <https://www.quanterix.com/wp-content/uploads/2026/01/Phenochart-User-Guide-for-version-2.2.0.pdf#page=53>`_
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal, get_args

from spatialdata import SpatialData

from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS
from spatialdata_io.readers._akoya._labels import read_mask
from spatialdata_io.readers._akoya._transforms import scan_placements, validate_xy_affine
from spatialdata_io.readers._utils.elements import select_elements
from spatialdata_io.readers._utils.errors import SourceIdentity
from spatialdata_io.readers._utils.image.axes import validate_data_axes
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.image.tiff.selection import validate_tiff_index
from spatialdata_io.readers._utils.provenance import set_reader_provenance
from spatialdata_io.readers.codex._images import MarkerSet, read_image
from spatialdata_io.readers.codex._inventory import is_region_selector
from spatialdata_io.readers.codex._layout import CellRegion, Element, ScanReference, discover_layout
from spatialdata_io.readers.codex._tables import read_population
from spatialdata_io.readers.codex._transforms import (
    image_placement,
    resolve_calibration,
    table_frame,
    validate_calibration,
)

if TYPE_CHECKING:
    from anndata import AnnData
    from geopandas import GeoDataFrame
    from spatialdata.transformations import Affine
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.metadata.json import JsonValue
    from spatialdata_io.readers.codex._layout import CodexLayout, RasterSource
    from spatialdata_io.readers.codex._transforms import Calibration


def codex(  # noqa: PLR0913 - Expose each scientific and selection option explicitly.
    path: str | Path,
    *,
    elements: Sequence[Element] | Literal["all"] | None = None,
    regions: Sequence[str] | None = None,
    cell_table_file: str | Path | None = None,
    fullres_image_file: str | Path | None = None,
    label_files: Mapping[str, str | Path] | None = None,
    experiment_file: str | Path | None = None,
    compensation: Literal["compensated", "uncompensated"] | None = None,
    pixel_size_um: float | None = None,
    image_to_table: Affine | None = None,
    labels_to_image: Mapping[str, Affine] | None = None,
    table_target: Literal["cell_circles", "cell_labels"] = "cell_circles",
    data_axes: str | None = None,
    tiff_series: int | None = None,
    scale_factors: Sequence[int] | Literal["auto"] = DEFAULT_SCALE_FACTORS,
    chunks: int | tuple[int, int, int] = DEFAULT_CHUNKS,
    path_policy: Literal["strict", "relaxed"] = "strict",
) -> SpatialData:
    """Read CODEX cell populations and stitched acquisitions into linked spatial elements.

    See the :doc:`CODEX guide </readers/codex>` for Processor tables,
    Uploader montages and registering masks to measured cells.

    Parameters
    ----------
    path
        Processed directory, CSV, FCS, stitched TIFF or CIM QPTIFF with
        an explicit cell table. Direct inputs select only that file and
        explicit companions. Relative paths resolve under the directory
        or the direct file's parent. Use :func:`spatialdata_io.akoya_qptiff`
        for a standalone scan.
    elements
        Pass ``"all"`` to discover products per region and include the masks
        supplied through ``label_files``.
        By default read available tables with circles and available images.
        Explicit names replace defaults and require every requested product.
        Include the selected target with a table. Masks are opt-in.
    regions
        Distinct selectors in output order. Defaults to lexical order.
        Use ``flat`` for anonymous files, ``reg001`` for region 1,
        or complete unnumbered scan stems including any scan suffix.
    cell_table_file
        One CSV or FCS override. Absolute caller paths may be external.
    fullres_image_file
        One stitched TIFF, CIM encoding or PhenoCycler-Fusion QPTIFF.
        Fusion requires this option and a selected cell population.
        Pairing a scan and table preserves their independent frames
        unless you supply ``image_to_table``.
    label_files
        Integer mask TIFFs keyed by reference selector. Required with
        ``cell_labels``. Masks alone select these keys and read only reference
        metadata. The caller asserts correspondence to cell IDs.
    experiment_file
        Associated Akoya experiment JSON declaring xyResolution in nm
        per native cell pixel, zPitch, tileWidth and tileHeight.
    compensation
        Require this signal suffix in each selected table region. Both are
        eligible by default. Omit when using ``cell_table_file``. An equivalent
        CSV takes precedence over FCS in the same directory.
    pixel_size_um
        Positive micrometres per table pixel. Must agree with any experiment.
    image_to_table
        XY affine from reference pixels to native cell pixels for one region.
        Registration leaves the selected table target unchanged.
    labels_to_image
        Mask-to-reference XY affines by mask key. Omitted entries assert
        coincident grids of equal size.
    table_target
        Annotate ``cell_circles`` by default. Targeting ``cell_labels``
        requires an explicit mask and ``image_to_table`` for one region.
    data_axes
        TIFF storage axes override including Y and X. S denotes channels.
    tiff_series
        Zero-based TIFF series. Required when more than one exists.
    scale_factors
        Generated pyramid factors. Default auto, empty for native only.
    chunks
        Raster chunk size or CYX tuple, default (1, 1024, 1024).
    path_policy
        Strict confines dataset paths to the root. Relaxed permits staged links.

    Returns
    -------
    SpatialData
        Lazy CYX ``fullres_image`` and YX ``cell_labels``, eager ``cell_circles``
        and a table linked by ``region`` and uint64 ``cell_id``. Numbered products
        use a ``regNNN_`` prefix. Multiple unnumbered scans use
        ``scan_NNN_`` in lexical inventory order. Labels use the image prefix
        and circles use the table prefix. See ``attrs["akoya"]`` for sources.

    Raises
    ------
    TypeError, ValueError
        Invalid choices or inconsistent registration.
    ReaderFormatError, RasterFormatError
        Malformed or ambiguous source data.
    OSError
        A required file is missing, inaccessible or of the wrong kind.
    IndexError
        Series outside the selected TIFF.

    Warns
    -----
    UserWarning
        If QPTIFF scans lack measured spacing or shared slide placement.
        Unsupported annotation names are sanitized.

    Notes
    -----
    Processor planes and Uploader montages follow cycle then channel
    order. Complete embedded ImageJ labels take precedence over the
    nearest ``channelNames.txt``. Repeated marker and montage labels
    receive numeric suffixes in output order.

    Directory discovery prefers extended CIM scans. Without cells, a CIM
    image or mask needs a matching regional Processor table name, marker
    set or numbered folder under ``stitched``. Unselected tables stay closed.

    Keep input rasters available until persisted. CSV uses bounded
    float64 batches and FCS uses native event values. Expression is a CSR
    array in source order. Circles have radius one native pixel. Calibrated
    cell coordinates are also stored in micrometres in ``obsm["spatial"]``.
    Image and cell frames remain independent without registration.

    References
    ----------
    - https://help.codex.bio/codex/processor/technical-notes/expected-output
    - https://help.codex.bio/codex/processor/technical-notes/fcs-format

    Examples
    --------
    Inspect cell centres from the compensated table for the first region.

    >>> from spatialdata_io import codex
    >>> sdata = codex("run", elements=("table", "cell_circles"), regions=("reg001",), compensation="compensated")
    >>> centres = sdata.tables["reg001_table"].obs[["cell_id", "x", "y"]]
    >>> centres.head(2).to_dict("list")
    {'cell_id': [7, 2], 'x': [20.0, 2.5], 'y': [1.5, 30.0]}
    """
    names = _names(regions, "regions")
    selection = select_elements(elements, get_args(Element))
    # Default discovery already resolves images and cells independently per region.
    products = None if selection == "all" else selection
    validate_calibration(pixel_size_um, image_to_table)
    axes = validate_data_axes(data_axes)
    validate_tiff_index(tiff_series, parameter="tiff_series", optional=True)
    raster = make_raster_options(scale_factors, chunks)
    _validate_masks(label_files, labels_to_image)
    _validate_selection(selection, names, table_target, label_files, image_to_table)

    need_cells = (
        compensation is not None
        or pixel_size_um is not None
        or cell_table_file is not None
        or experiment_file is not None
    )
    need_raster = (
        fullres_image_file is not None
        or axes is not None
        or tiff_series is not None
        or raster.chunks != DEFAULT_CHUNKS
        or raster.scale_factors != DEFAULT_SCALE_FACTORS
    )
    # Explicit selections can reject unused options before discovery. Defaults depend on the files found.
    if products is not None:
        _check_dependencies(
            cells=bool(products & {"table", "cell_circles"}),
            images=bool(products & {"fullres_image", "cell_labels"}),
            need_cells=need_cells,
            need_raster=need_raster,
            registration=image_to_table,
        )

    if compensation is not None and not isinstance(compensation, str):
        msg = "compensation must be a string."
        raise TypeError(msg)
    if compensation is not None and (
        compensation not in ("compensated", "uncompensated") or cell_table_file is not None
    ):
        msg = "compensation requires 'compensated' or 'uncompensated' and no cell_table_file."
        raise ValueError(msg)
    if max(len(names or ()), len(label_files or {})) > 1 and (
        cell_table_file is not None or fullres_image_file is not None
    ):
        msg = "A file override requires exactly one selected region."
        raise ValueError(msg)

    for value in (path, cell_table_file, fullres_image_file, experiment_file):
        if value is not None:
            _path(value)

    layout = discover_layout(
        path,
        elements=products,
        table_target=table_target,
        regions=names,
        cell_table_file=cell_table_file,
        fullres_image_file=fullres_image_file,
        experiment_file=experiment_file,
        compensation=compensation,
        label_files=label_files,
        labels_to_image=labels_to_image,
        data_axes=axes,
        tiff_series=tiff_series,
        path_policy=path_policy,
    )

    if products is None:
        _check_dependencies(
            cells=any(isinstance(entry, CellRegion) for entry in layout.regions),
            images=any(entry.raster for entry in layout.regions),
            need_cells=need_cells,
            need_raster=need_raster,
            registration=image_to_table,
        )
    if image_to_table is not None and len(layout.regions) != 1:
        msg = "image_to_table requires one selected region."
        raise ValueError(msg)

    calibration = resolve_calibration(pixel_size_um, layout.experiment)
    return _assemble(
        layout,
        calibration=calibration,
        registration=image_to_table,
        options=raster,
    )


def _path(value: str | Path) -> None:
    """Reject non-path and blank file options before discovery."""
    if not isinstance(value, (str, Path)):
        msg = "CODEX paths must be strings or Path objects."
        raise TypeError(msg)
    if not str(value).strip():
        msg = "CODEX paths must be nonblank."
        raise ValueError(msg)


def _names[T: str](values: Sequence[T] | None, option: str) -> tuple[T, ...] | None:
    """Keep caller order and reject empty, duplicate or blank selectors."""
    if values is None:
        return None
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        msg = f"{option} must be a sequence of distinct strings."
        raise TypeError(msg)
    result = tuple(values)
    if any(not isinstance(v, str) for v in result):
        msg = f"{option} must contain only strings."
        raise TypeError(msg)
    if not result or any(not v.strip() for v in result) or len(set(result)) != len(result):
        msg = f"{option} must be nonempty and contain distinct nonblank strings."
        raise ValueError(msg)
    return result


def _validate_selection(
    elements: frozenset[Element] | Literal["all"] | None,
    regions: tuple[str, ...] | None,
    target: str,
    files: Mapping[str, str | Path] | None,
    registration: Affine | None,
) -> None:
    """Require the chosen table target and an explicit mask for each requested label product."""
    if regions and not all(map(is_region_selector, regions)):
        msg = "regions must contain flat, canonical positive region names or portable scan stems."
        raise ValueError(msg)
    explicit = isinstance(elements, frozenset)
    if target not in ("cell_circles", "cell_labels") or (explicit and "table" in elements and target not in elements):
        msg = "table_target must be a selected cell_circles or cell_labels product."
        raise ValueError(msg)
    table = elements == "all" or (explicit and "table" in elements)
    if target == "cell_labels" and (not table or not files or registration is None):
        msg = "table_target='cell_labels' requires table, cell_labels and image_to_table."
        raise ValueError(msg)

    if elements != "all" and bool(files) != bool(elements and "cell_labels" in elements):
        msg = "cell_labels and label_files require each other."
        raise ValueError(msg)
    if files:
        if regions and (files.keys() - set(regions) - {"flat"}):
            msg = "label_files keys must identify selected reference regions."
            raise ValueError(msg)
        if regions and elements == {"cell_labels"} and set(regions) != files.keys():
            msg = "Labels alone require regions matching label_files exactly."
            raise ValueError(msg)
    if registration is not None and (len(regions or ()) > 1 or len(files or {}) > 1):
        msg = "image_to_table requires one selected region."
        raise ValueError(msg)


def _validate_masks(files: Mapping[str, str | Path] | None, registrations: Mapping[str, Affine] | None) -> None:
    """Match each optional mask-to-image affine to a supplied segmentation."""
    for option, mapping in (("label_files", files), ("labels_to_image", registrations)):
        if mapping is None:
            continue
        if not isinstance(mapping, Mapping):
            msg = f"{option} must be a mapping."
            raise TypeError(msg)
        if not mapping or any(not isinstance(k, str) or not is_region_selector(k) for k in mapping):
            msg = f"{option} requires valid region selectors."
            raise ValueError(msg)

    if files:
        for path in files.values():
            _path(path)
    if registrations:
        if not files or not registrations.keys() <= files.keys():
            msg = "labels_to_image keys must identify supplied masks."
            raise ValueError(msg)
        for affine in registrations.values():
            validate_xy_affine(affine, option="labels_to_image")


def _check_dependencies(
    *, cells: bool, images: bool, need_cells: bool, need_raster: bool, registration: Affine | None
) -> None:
    """Check options against explicit products or the populations and grids found by default."""
    if registration is not None and not (cells and images):
        msg = "image_to_table requires one selected region with both a table and an image reference."
        raise ValueError(msg)
    if need_cells and not cells:
        msg = "Cell options including pixel_size_um and experiment_file require a CODEX cell table."
        raise ValueError(msg)
    if need_raster and not images:
        msg = "TIFF and nondefault raster options require an image or labels."
        raise ValueError(msg)


def _assemble(
    layout: CodexLayout,
    *,
    calibration: Calibration | None,
    registration: Affine | None,
    options: RasterOptions,
) -> SpatialData:
    """Place the selected acquisitions and link each population to its final target.

    Compute scan placements together so calibrated scans can share a slide
    frame. Masks inherit their reference placement, even when the image is
    omitted. Only the native mask dtype is needed to validate table IDs.
    """
    scans = {
        entry.name: entry.raster.reference.image
        for entry in layout.regions
        if entry.raster and isinstance(entry.raster.reference, ScanReference)
    }
    multiple = len(layout.regions) > 1
    independent_frame = None
    if len(scans) == 1 and (multiple or isinstance(layout.regions[0], CellRegion)):
        independent_frame = f"{next(iter(scans))}_image" if multiple else "image"
    placements = scan_placements(scans, reader="codex", independent_frame=independent_frame)

    tables: dict[str, AnnData] = {}
    shapes: dict[str, GeoDataFrame] = {}
    images: dict[str, DataArray | DataTree] = {}
    labels: dict[str, DataArray | DataTree] = {}
    metadata: dict[str, JsonValue] = {}

    for entry in layout.regions:
        name = entry.name
        prefix = f"{name}_" if multiple else ""
        frame = table_frame(name, multiple=multiple, calibrated=calibration is not None)
        products: dict[str, JsonValue] = {}
        info: dict[str, JsonValue] = {"products": products}
        metadata[name] = info

        mask_dtype = None
        ref = entry.raster
        if ref:
            placement = image_placement(
                ref.image,
                placements.get(name),
                prefix=prefix,
                has_cells=isinstance(entry, CellRegion),
                frame=frame,
                registration=registration,
                calibration=calibration,
            )

            info.update(_image_metadata(ref))
            if ref.image_key:
                images[ref.image_key] = read_image(ref.image, placement, options)
                products["fullres_image"] = {"key": ref.image_key, "source_region": ref.region}
            if ref.mask:
                labels[ref.mask.key], mask_dtype = read_mask(
                    ref.mask.source, placement, options=options, context=SourceIdentity("codex", "segmentation mask")
                )
                products["cell_labels"] = {"key": ref.mask.key, "source_region": ref.region}

        if isinstance(entry, CellRegion):
            region, circles, table = read_population(entry, frame=frame, calibration=calibration, mask_dtype=mask_dtype)
            info["source_region"] = region
            if circles is not None:
                shapes[entry.cell_table.circle_key] = circles
                products["cell_circles"] = {
                    "key": entry.cell_table.circle_key,
                    "source_region": entry.cell_table.region,
                }
            if table is not None:
                tables[entry.cell_table.table_key] = table
                products["table"] = {"key": entry.cell_table.table_key, "source_region": entry.cell_table.region}

    result = SpatialData(images=images, shapes=shapes, labels=labels, tables=tables)
    akoya: dict[str, JsonValue] = {"regions": metadata}
    if calibration and calibration.experiment_version:
        akoya["experiment_version"] = calibration.experiment_version
    result.attrs["akoya"] = akoya

    set_reader_provenance(result.attrs, reader="codex")
    return result


def _image_metadata(ref: RasterSource) -> dict[str, JsonValue]:
    """Publish acquisition declarations without implying measurements on a grid-only read."""
    if isinstance(ref.reference, ScanReference):
        scan = ref.reference.image
        info: dict[str, JsonValue] = {
            "scan_stem": ref.reference.name.stem,
            "generation": scan.generation,
            "description_version": scan.description_version,
            "software": scan.software,
            "pixel_size_um": None if scan.pixel_size_um is None else list(scan.pixel_size_um),
            "nominal_pixel_size_um": scan.nominal_pixel_size_um,
            "stage_position_um": None if scan.stage_position_um is None else list(scan.stage_position_um),
        }
        if scan.page_versions:
            info["page_versions"] = list(scan.page_versions)
        if ref.image_key:
            channels: list[JsonValue] = []
            for ch in scan.channels:
                details = ch.source_fields()
                details.update(
                    id=ch.channel_id, name=ch.channel_id, source_name=ch.sample or ch.matching_name or ch.channel_id
                )
                if ch.biomarker is not None:
                    details["biomarker"] = ch.biomarker
                if ch.profile and ch.profile.clone is not None:
                    details["profile_clone"] = ch.profile.clone
                channels.append(details)
            info["channels"] = channels
        return info
    if ref.image_key and isinstance(ref.reference.source, MarkerSet):
        return {
            "channels": [
                {"biomarker": marker, "cycle": cycle, "channel": channel}
                for _, (cycle, channel, marker) in ref.reference.source.planes
            ]
        }
    return {}
