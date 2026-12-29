"""Read selected Space Ranger HD products in one calibrated slide frame.

Native positions or a verified coarse grid determine registration. Source points
use only the deposited pixel positions on their selected grid. A bin
table follows matrix order, while a label is a one-based row number.
Nuclei borrow the selected cell population and aggregate raw native
counts before any joint bin output takes ownership of that matrix.

The reader checks option combinations before opening the dataset.
Discovery resolves file-dependent choices and reconciles identities
before calibration. The source readers close their files after reading
metadata, positions and counts. Each selected grid supplies one linked
table and one spatial target. Record provenance and report registration
fallbacks after assembling the complete result. Keep raster inputs
available for lazy pixel reads after this function returns.

References
----------
- `10x Genomics, Space Ranger spatial outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs>`_
- `10x Genomics, Space Ranger feature-barcode matrices
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/space-ranger-feature-barcode-matrices>`_
- `10x Genomics, Space Ranger segmented outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/segmented-outputs>`_
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Literal, get_args

from spatialdata import SpatialData

from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS
from spatialdata_io.readers._utils.elements import select_elements
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading, warn_user
from spatialdata_io.readers._utils.geometry.policy import validate_invalid_geometry_policy
from spatialdata_io.readers._utils.image.options import make_image_options
from spatialdata_io.readers._utils.provenance import set_reader_provenance
from spatialdata_io.readers.visium_hd._bins import AlignedBin, bin_products, deposited_bins, native_bins, read_bin
from spatialdata_io.readers.visium_hd._cells import read_segmentations
from spatialdata_io.readers.visium_hd._counts import read_counts, validate_population
from spatialdata_io.readers.visium_hd._images import CytAssistImage, read_images
from spatialdata_io.readers.visium_hd._layout import (
    BinCounts,
    BinGeometry,
    DepositedBins,
    Element,
    Selection,
    counted_nuclei,
    discover_layout,
)
from spatialdata_io.readers.visium_hd._metadata import (
    read_bin_scale_factors,
    read_deposited_scales,
    read_feature_slice_metadata,
    source_record,
)
from spatialdata_io.readers.visium_hd._positions import fit_slide_frame, read_grid_shape
from spatialdata_io.readers.visium_hd._schemas import validate_bin_barcodes
from spatialdata_io.readers.visium_hd._transforms import SPOT_PITCH_UM

if TYPE_CHECKING:
    import geopandas as gpd
    from anndata import AnnData
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.geometry.policy import InvalidGeometryPolicy
    from spatialdata_io.readers._utils.image.options import ImageOptions
    from spatialdata_io.readers._utils.metadata.json import JsonValue
    from spatialdata_io.readers.visium_hd._bins import BinProducts
    from spatialdata_io.readers.visium_hd._counts import Counts
    from spatialdata_io.readers.visium_hd._layout import VisiumHDLayout
    from spatialdata_io.readers.visium_hd._metadata import FeatureSliceMetadata, ScaleFactors
    from spatialdata_io.readers.visium_hd._transforms import SlideFrame

_MIN_VERIFIABLE_SITES = 5


def _bin_sizes(values: object) -> tuple[int, ...] | Literal["all"]:
    """Normalize the bin selection to all stored sizes or distinct ascending even sizes."""
    if isinstance(values, str):
        if values == "all":
            return "all"
        message = f"bin_sizes must be 'all' or a sequence of distinct positive even integers; found {values!r}."
        raise ValueError(message)
    if not isinstance(values, Sequence):
        message = f"bin_sizes must be 'all' or a sequence of integers; found {type(values).__name__}."
        raise TypeError(message)

    sizes: list[int] = []
    for size in values:
        if isinstance(size, bool) or not isinstance(size, int):
            message = f"bin_sizes must contain integers; found {type(size).__name__}."
            raise TypeError(message)
        if size <= 0 or size % SPOT_PITCH_UM:
            message = f"bin_sizes must contain positive even micrometre sizes; found {size}."
            raise ValueError(message)
        sizes.append(size)

    if not sizes:
        message = "bin_sizes cannot be empty. Omit bins from elements to skip all sizes."
        raise ValueError(message)
    if len(set(sizes)) != len(sizes):
        message = "bin_sizes must not contain duplicates."
        raise ValueError(message)

    return tuple(sorted(sizes))


def _choice(value: object, *, parameter: str, choices: tuple[str, ...]) -> None:
    """Reject a non-string (``TypeError``) or an unsupported string (``ValueError``)."""
    if not isinstance(value, str):
        message = f"{parameter} must be one of {choices}; found {type(value).__name__}."
        raise TypeError(message)
    if value not in choices:
        message = f"{parameter} must be one of {choices}; found {value!r}."
        raise ValueError(message)


def _selection(  # noqa: PLR0913 - Public product choices.
    elements: Sequence[Element] | Literal["all"] | None,
    bin_sizes: Sequence[int] | Literal["all"],
    *,
    bin_counts: BinCounts,
    cell_counts: Literal["filtered", "raw"],
    bin_geometry: BinGeometry,
    fullres_image_file: str | Path | None,
) -> Selection:
    """Check product dependencies before resolving any paths."""
    selected = select_elements(elements, get_args(Element))
    sizes = _bin_sizes(bin_sizes)
    _choice(bin_geometry, parameter="bin_geometry", choices=get_args(BinGeometry))
    _choice(bin_counts, parameter="bin_counts", choices=get_args(BinCounts))
    _choice(cell_counts, parameter="cell_counts", choices=("filtered", "raw"))
    if fullres_image_file is not None and not isinstance(fullres_image_file, str | Path):
        message = "fullres_image_file must be a string or path."
        raise TypeError(message)

    selection = Selection(selected, sizes, bin_counts, cell_counts, fullres_image_file, bin_geometry)
    if bin_geometry == "source_points" and not selection.allows_bins_only:
        message = "source_points requires bins alone without fullres_image_file or cell_counts."
        raise ValueError(message)

    if (items := selection.explicit_elements) is not None:
        if "bins" not in items and (sizes != "all" or bin_counts != "filtered" or bin_geometry != "auto"):
            message = "bin_sizes, bin_counts and bin_geometry require bins."
            raise ValueError(message)
        if items.isdisjoint({"cell_table", "nucleus_table"}) and cell_counts != "filtered":
            message = "cell_counts requires cell_table or nucleus_table."
            raise ValueError(message)
        if ("fullres_image" in items) != (fullres_image_file is not None):
            message = "Select fullres_image and supply fullres_image_file together."
            raise ValueError(message)

    if bin_counts == "raw_probe" and sizes != (SPOT_PITCH_UM,):
        message = "bin_counts='raw_probe' requires bin_sizes=(2,)."
        raise ValueError(message)

    return selection


def _read_calibration(
    layout: VisiumHDLayout,
) -> tuple[FeatureSliceMetadata | None, ScaleFactors, CytAssistImage | None]:
    """Check selected calibrations and registration prerequisites before a grid scan."""
    version = layout.run_metadata.spaceranger_version
    metadata = None
    if layout.feature_slice is not None:
        with reading(SourceIdentity("visium_hd", "feature slice metadata", version), layout.feature_slice):
            metadata = read_feature_slice_metadata(layout.feature_slice)
    cytassist = None
    if layout.images is not None and layout.images.cytassist is not None:
        if metadata is None or metadata.cytassist is None:
            message = (
                "Expected a non-null CytAssist matrix pair for requested image placement. "
                "Found null CytAssist transform matrices."
            )
            failure = ReaderFormatError(message)
            add_source_note(
                failure, SourceIdentity("visium_hd", "CytAssist registration", version), layout.feature_slice
            )
            raise failure
        cytassist = CytAssistImage(layout.images.cytassist, metadata.cytassist)

    calibration = SourceIdentity("visium_hd", "scale factors", version)
    with reading(calibration, layout.base_scale_factors):
        scales = read_bin_scale_factors(layout.base_scale_factors, SPOT_PITCH_UM)
    for source in layout.coarse:
        with reading(calibration, source.scale_factors):
            read_bin_scale_factors(source.scale_factors, source.size_um, reference_pixel_size=scales.microns_per_pixel)

    return metadata, scales, cytassist


def _raw_for_nuclei(layout: VisiumHDLayout, native: AlignedBin | None, shape: tuple[int, int]) -> Counts | None:
    """Reuse the calibrated raw population, or validate the aggregation-only matrix."""
    nuclei = counted_nuclei(layout.segmentation)
    if nuclei is None:
        return None
    if native is not None and layout.native is not None and layout.native.role == "raw":
        return native.counts
    version = layout.run_metadata.spaceranger_version
    raw = read_counts(nuclei.raw, role="raw", version=version)
    with reading(SourceIdentity("visium_hd", "matrix barcodes", version), raw.path):
        validate_bin_barcodes(raw.obs.index, SPOT_PITCH_UM, shape)
    return raw


def _native_reference(
    layout: VisiumHDLayout, metadata: FeatureSliceMetadata | None
) -> tuple[SlideFrame, tuple[int, int], AlignedBin | None]:
    """Fit the native grid, collecting rows only when a native matrix was selected."""
    version = layout.run_metadata.spaceranger_version
    if metadata is None:
        with reading(SourceIdentity("visium_hd", "tissue positions", version), layout.base_positions):
            shape = read_grid_shape(layout.base_positions)
    else:
        shape = metadata.shape
    source = layout.native
    counts = read_counts(source.path, role=source.role, version=version) if source else None
    frame, positions = fit_slide_frame(
        layout.base_positions,
        shape,
        version=version,
        microscope=None if metadata is None else metadata.microscope,
        registration_path=layout.feature_slice,
        matrix=counts,
    )
    if source is None:
        return frame, shape, None
    if counts is None or positions is None:
        message = "Missing selected native rows."
        raise RuntimeError(message)
    validate_population(positions, source, layout.base_positions, version=version)
    return frame, shape, AlignedBin(SPOT_PITCH_UM, shape, counts, positions)


def _deposit_reference(
    layout: DepositedBins, geometry: BinGeometry
) -> tuple[SlideFrame | None, AlignedBin, str | None]:
    """Align the finest grid for a bins-only deposit.

    Use the reference shape once, including when a small grid requires
    automatic fallback to stored pixels. Delay the warning until all
    selected grids have been verified and the result assembled.
    """
    reference = layout.bins[0]
    version = layout.run_metadata.spaceranger_version
    size = reference.size_um
    with reading(SourceIdentity("visium_hd", "tissue positions", version), reference.positions):
        shape = read_grid_shape(reference.positions)

    # Four points can determine a homography without testing its predictions.
    can_verify = min(shape) > 1 and shape[0] * shape[1] >= _MIN_VERIFIABLE_SITES
    if geometry == "source_points" or not can_verify:
        if geometry in ("labels", "squares"):
            message = f"Expected a two-dimensional grid with more than four sites. Found grid {shape}."
            failure = ReaderFormatError(message)
            add_source_note(failure, SourceIdentity("visium_hd", "coarse registration", version), reference.positions)
            raise failure
        warning = None
        if geometry == "auto":
            warning = (
                f"visium_hd: no native 2 µm grid and too few independent sites in {shape} for registration. "
                "Returning only bin points and linked tables in fullres_pixels without global calibration."
            )
        return None, read_bin(reference, shape, None, version=version), warning

    counts = read_counts(reference.matrix.path, role=reference.matrix.role, version=version)
    frame, positions = fit_slide_frame(reference.positions, shape, version=version, matrix=counts, size_um=size)
    if positions is None:
        message = "Missing selected reference positions."
        raise RuntimeError(message)
    validate_population(positions, reference.matrix, reference.positions, version=version)
    warning = (
        f"visium_hd: no native 2 µm grid (square_002um). Fitted registration from the {size} µm grid. "
        "Only bins and linked tables are returned in global micrometres. The exact native extent is unknown, "
        "so origin and orientation may differ from a full import. Use bin_geometry='source_points' for stored pixels."
    )
    return frame, AlignedBin(size, shape, counts, positions), warning


def _registration(
    frame: SlideFrame,
    transform_source: Literal["coarse_positions", "positions", "feature_slice"],
    reference_bin_size_um: int,
) -> dict[str, JsonValue]:
    """Describe the microscope affine over the grid used to fit it."""
    return {
        "transform_source": transform_source,
        "frame": "global",
        "units": "micrometer",
        "reference_bin_size_um": reference_bin_size_um,
        "image_affine_max_residual_um": frame.max_residual_um,
        "image_affine_rms_residual_um": frame.rms_residual_um,
    }


def _publish_metadata(
    result: SpatialData,
    layout: VisiumHDLayout | DepositedBins,
    bins: BinProducts,
    source: dict[str, JsonValue],
    registration: dict[str, JsonValue],
) -> None:
    """Attach the shared registration and describe only the products actually emitted."""
    dataset: dict[str, JsonValue] = {"source": source, "registration": registration}
    if layout.run_metadata.library_id is not None:
        dataset["library_id"] = layout.run_metadata.library_id
    if isinstance(layout, DepositedBins):
        dataset["bin_counts"] = layout.bins[0].matrix.role
    if bins.points:
        dataset["bin_geometry"] = "source_points"
    elif bins.shapes:
        dataset["bin_geometry"] = "squares"
    elif bins.labels:
        dataset["bin_geometry"] = "labels"

    record = set_reader_provenance(result.attrs, reader="visium_hd")
    record["dataset"] = dataset
    if "cytassist_image" in result.images:
        record["elements"] = {"cytassist_image": {"interpolation": "bilinear"}}


def _read_products(
    layout: VisiumHDLayout | DepositedBins,
    options: ImageOptions,
    policy: InvalidGeometryPolicy,
    *,
    bin_geometry: BinGeometry,
    make_var_names_unique: bool,
) -> SpatialData:
    """Calibrate once, consume shared counts and assemble the selected products in order."""
    version = layout.run_metadata.spaceranger_version
    source = source_record(layout.run_metadata)
    build_bins = partial(
        bin_products,
        version=version,
        squares=bin_geometry == "squares",
        raster=options.raster,
        make_var_names_unique=make_var_names_unique,
    )

    images: dict[str, DataArray | DataTree] = {}
    shapes: dict[str, gpd.GeoDataFrame] = {}
    tables: dict[str, AnnData] = {}

    if isinstance(layout, DepositedBins):
        source.update(read_deposited_scales(layout))
        frame, first, warning = _deposit_reference(layout, bin_geometry)
        if frame is None:
            registration: dict[str, JsonValue] = {
                "transform_source": "unregistered",
                "frame": "fullres_pixels",
                "units": "pixel",
            }
        else:
            registration = _registration(frame, "coarse_positions", first.size_um)
        products = build_bins(deposited_bins(layout, first, frame), frame)
    else:
        metadata, scales, cytassist = _read_calibration(layout)
        frame, shape, native = _native_reference(layout, metadata)
        fitted = metadata is None or metadata.microscope is None
        source["microns_per_pixel"] = scales.microns_per_pixel
        registration = _registration(frame, "positions" if fitted else "feature_slice", SPOT_PITCH_UM)
        warning = None
        if fitted:
            reason = "missing feature slice" if metadata is None else "null microscope transforms in the feature slice"
            warning = (
                f"visium_hd: {reason}. Fitted microscope registration from native 2 µm positions "
                "and checked it against the grid. See "
                "attrs['spatialdata_io']['dataset']['registration']['image_affine_max_residual_um']."
            )

        # Nucleus aggregation needs the original feature axis before bin linkage makes names unique.
        if layout.segmentation is not None:
            shapes, tables = read_segmentations(
                layout.segmentation,
                frame,
                _raw_for_nuclei(layout, native, shape),
                policy=policy,
                make_var_names_unique=make_var_names_unique,
                version=version,
            )
        products = build_bins(native_bins(layout, shape, frame, native), frame)
        if layout.images is not None:
            images = read_images(layout.images, frame, scales, cytassist, options, version=version)

    shapes.update(products.shapes)
    tables.update(products.tables)
    result = SpatialData(images=images, shapes=shapes, labels=products.labels, points=products.points, tables=tables)
    _publish_metadata(result, layout, products, source, registration)
    if warning is not None:
        warn_user(warning)
    return result


def visium_hd(  # noqa: PLR0913 - Explicit format choices.
    path: str | Path,
    *,
    elements: Sequence[Element] | Literal["all"] | None = None,
    bin_sizes: Sequence[int] | Literal["all"] = "all",
    fullres_image_file: str | Path | None = None,
    bin_geometry: BinGeometry = "auto",
    bin_counts: BinCounts = "filtered",
    cell_counts: Literal["filtered", "raw"] = "filtered",
    make_var_names_unique: bool = True,
    invalid_geometries: Literal["keep", "drop", "raise"] = "keep",
    data_axes: str | None = None,
    tiff_series: int | None = None,
    scale_factors: Sequence[int] | Literal["auto"] = DEFAULT_SCALE_FACTORS,
    chunks: int | tuple[int, int, int] = DEFAULT_CHUNKS,
    path_policy: Literal["strict", "relaxed"] = "strict",
) -> SpatialData:
    """Read one Space Ranger Visium HD output directory in slide micrometres or source pixels.

    Read stored bin sizes from Space Ranger 3.0, 3.1, 4.0 or 4.1.
    Versions 4.0 and 4.1 also support segmentation. Images and segmentation
    require the 2 µm positions and scale factors. See the
    :doc:`Visium HD guide </readers/visium_hd>` for file layouts, source
    identity checks and a worked example using QuPath annotations.

    Parameters
    ----------
    path
        Space Ranger ``outs`` directory or one run assembled from extracted downloads.
    elements
        Pass ``"all"`` to discover available products including CytAssist
        and nucleus counts when their required inputs are present.
        By default read bins, available cell tables with their boundaries,
        available nucleus boundaries and PNG previews, and a supplied original.
        An explicit sequence replaces the defaults. Each requested product
        is required. Select ``"bins"``, ``"cell_table"``, ``"nucleus_boundaries"``,
        ``"nucleus_table"``, ``"fullres_image"``, ``"hires_image"``, ``"lowres_image"``
        or ``"cytassist_image"``. A nucleus table includes the matched nucleus
        boundaries and uses the cell population without requiring cell polygons.
    bin_sizes
        Distinct positive even sizes in micrometres, or ``"all"`` for all
        stored sizes. Output sizes are ordered numerically. Selected grids
        must agree on ``microns_per_pixel``, including the 2 µm grid when
        used only for calibration.
    fullres_image_file
        Original TIFF, BigTIFF, BTF, PNG or JPEG used by Space Ranger.
        Relative paths such as ``tissue_image.tif`` or ``microscope_image/slide.tif``
        resolve under ``path``. Absolute paths can be external. Supply the file
        explicitly to include the original.
    bin_geometry
        ``"auto"`` returns lazy uint32 labels (zero background). Without
        the native grid, the reader warns and fits the finest selected
        resolution. If there are too few sites it returns points instead.
        Require ``"labels"`` or eager ``"squares"`` for physical geometry.
        Use ``"source_points"`` for linked bins in full-resolution pixels
        without fitting registration. Both reduced modes read bins alone.
    bin_counts
        Select filtered features under tissue, raw features including background,
        or raw probes with ``bin_sizes=(2,)``.
    cell_counts
        Filtered or raw cell matrix defining both linked segmentation populations.
        Choosing ``"raw"`` requires a cell or nucleus table. With default
        elements this requires a cell table because nuclei are unlinked.
    make_var_names_unique
        Append numeric suffixes to repeated feature names in ``var_names``.
        Select individual genes after reading using ``var["gene_ids"]``.
        With ``bin_counts="raw_probe"``, ``var_names`` holds literal probe IDs
        and several probes can target one gene.
    invalid_geometries
        Keep source polygons, raise on invalid ones, or drop invalid polygons
        and their linked rows. Dropped cells also remove their nuclei.
    data_axes
        Explicit full-resolution TIFF axes, for example ``"CYX"``.
    tiff_series
        Zero-based series, required for multi-series originals. Uses level zero.
    scale_factors
        Generated pyramid for the original. Use ``"auto"`` for chunk-based
        levels, an empty sequence for one scale or integer factors of at least two.
    chunks
        One positive size or C, Y, X sizes, default (1, 1024, 1024). Labels use the spatial sizes.
    path_policy
        Strict discovery confines relative inputs to the root. Relaxed discovery
        allows external symlink targets.

    Returns
    -------
    SpatialData
        Each ``square_XXXum_table`` links to ``square_XXXum`` by one-based
        matrix row. ``cell_table`` and ``nucleus_table`` link by vendor ID to
        ``cell_boundaries`` and ``nucleus_boundaries``. Tables retain source
        feature order and canonical sparse CSR counts. Nominal bin centres and
        available vendor centroids are float64 XY in ``obsm["spatial"]``.
        Images are lazy CYX in source channel order and dtype, keyed by their
        selectors. Calibrated elements map to ``global`` in micrometres.
        Source points use ``fullres_pixels`` and ``obsm["spatial_pixels"]``.

    Raises
    ------
    TypeError, ValueError
        If public choices are invalid or incompatible.
    FileNotFoundError, NotADirectoryError, IsADirectoryError
        If a required artifact is missing or of the wrong kind.
    ReaderFormatError
        For inconsistent source identities, grids, counts or registration.

    Warns
    -----
    UserWarning
        If a selected HDF5 matrix declares an unfamiliar format version.
        For automatic pixel-only output, registration fitted from native
        or coarse positions, repaired annotation names and ambiguous or repeated feature names.

    Notes
    -----
    With coarse positions only, the global origin and orientation may
    differ slightly from a full import. Count-free selections
    and CytAssist also require a feature slice. Nucleus counts sum raw bins
    assigned to each nucleus, including off-tissue bins. The microscope
    affine approximates projective registration. See the residuals in
    ``attrs["spatialdata_io"]["dataset"]["registration"]``. CytAssist resamples
    bilinearly and records the interpolation under
    ``attrs["spatialdata_io"]["elements"]["cytassist_image"]``. Keep inputs
    available until computation. TIFF reads intersecting storage segments
    while PNG and JPEG decode whole frames. Caller inputs remain unchanged.

    References
    ----------
    - `10x Genomics, Space Ranger spatial outputs
      <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs>`_
    - `10x Genomics, Space Ranger feature-barcode matrices
      <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/space-ranger-feature-barcode-matrices>`_
    - `10x Genomics, Space Ranger segmented outputs
      <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/segmented-outputs>`_

    Examples
    --------
    Read two stored bin sizes and inspect the 8 µm table's label IDs.

    >>> from spatialdata_io import visium_hd
    >>> slide = visium_hd("outs", elements=("bins",), bin_sizes=(8, 16))
    >>> slide.attrs["spatialdata_io"]["dataset"]["registration"]["frame"]
    'global'
    >>> sorted(slide.tables)
    ['square_008um_table', 'square_016um_table']
    >>> slide.tables["square_008um_table"].obs["instance_id"].head(4).tolist()
    [1, 2, 3, 4]

    Compare the first two features. They share a name in the source matrix
    and retain distinct IDs when the reader adds a suffix.

    >>> table = slide.tables["square_008um_table"]
    >>> table.var["gene_ids"].head(2).to_dict()
    {'Gene': 'gene-a', 'Gene-1': 'gene-b'}

    To overlay the 8 µm bins on the original slide, retain the bin centres
    as points in full-resolution pixels.

    >>> pixels = visium_hd("outs", elements=("bins",), bin_sizes=(8,), bin_geometry="source_points")
    >>> list(pixels.points), pixels.coordinate_systems
    (['square_008um'], ['fullres_pixels'])
    """
    selection = _selection(
        elements,
        bin_sizes,
        bin_counts=bin_counts,
        cell_counts=cell_counts,
        bin_geometry=bin_geometry,
        fullres_image_file=fullres_image_file,
    )
    if not isinstance(make_var_names_unique, bool):
        message = "make_var_names_unique must be a boolean."
        raise TypeError(message)
    policy = validate_invalid_geometry_policy(invalid_geometries)
    options = make_image_options(
        data_axes=data_axes, tiff_series=tiff_series, scale_factors=scale_factors, chunks=chunks
    )
    if fullres_image_file is None and (
        data_axes is not None
        or tiff_series is not None
        or options.raster.scale_factors not in (DEFAULT_SCALE_FACTORS, ())
    ):
        message = "data_axes, tiff_series and explicit scale_factors require fullres_image_file."
        raise ValueError(message)

    layout = discover_layout(path, selection, path_policy=path_policy)
    return _read_products(
        layout, options, policy, bin_geometry=bin_geometry, make_var_names_unique=make_var_names_unique
    )
