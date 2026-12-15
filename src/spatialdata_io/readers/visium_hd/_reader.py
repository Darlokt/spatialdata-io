"""Read selected Space Ranger HD products in one calibrated slide frame.

Native positions or a verified coarse grid determine registration. Source points
use only the deposited pixel positions on their selected grid. A bin
table follows matrix order, while a label is a one-based row number.
Nuclei borrow the selected cell population and aggregate raw native
counts before any joint bin output takes ownership of that matrix.

The reader checks option combinations before opening the dataset.
Discovery resolves file-dependent choices and reconciles identities
before calibration. The source readers close their files after reading
metadata, positions and counts. Keep raster inputs available for lazy
pixel reads after this function returns.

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
from pathlib import Path
from typing import TYPE_CHECKING, Literal, get_args

from spatialdata import SpatialData

from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS
from spatialdata_io.readers._utils.elements import select_elements
from spatialdata_io.readers._utils.errors import ReaderErrorContext, warn_user
from spatialdata_io.readers._utils.geometry.policy import validate_invalid_geometry_policy
from spatialdata_io.readers._utils.provenance import set_reader_provenance
from spatialdata_io.readers.visium_hd._bins import aligned_bins, bin_products, read_deposited_bins
from spatialdata_io.readers.visium_hd._cells import read_segmentations
from spatialdata_io.readers.visium_hd._counts import read_counts, validate_population
from spatialdata_io.readers.visium_hd._images import CytAssistImage, make_image_options, read_images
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
    dataset_metadata,
    read_bin_scale_factors,
    read_source_metadata,
)
from spatialdata_io.readers.visium_hd._positions import fit_slide_frame, read_grid_shape
from spatialdata_io.readers.visium_hd._schemas import parse_bin_barcodes

if TYPE_CHECKING:
    import geopandas as gpd
    from anndata import AnnData

    from spatialdata_io.readers.visium_hd._counts import Counts
    from spatialdata_io.readers.visium_hd._layout import VisiumHDLayout
    from spatialdata_io.readers.visium_hd._metadata import ScaleFactors, SourceMetadata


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
        if size <= 0 or size % 2:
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


def _metadata(layout: VisiumHDLayout) -> tuple[SourceMetadata | None, ScaleFactors, CytAssistImage | None]:
    """Check selected calibrations and registration prerequisites before a grid scan."""
    version = layout.identity.spaceranger_version
    metadata = None if layout.feature_slice is None else read_source_metadata(layout.feature_slice, version=version)
    cytassist = None
    if layout.images is not None and layout.images.cytassist is not None:
        if metadata is None or metadata.cytassist is None:
            raise ReaderErrorContext("visium_hd", "CytAssist registration", version).error(
                layout.feature_slice,
                found="null CytAssist transform matrices",
                expected="a non-null CytAssist matrix pair for requested image placement",
            )
        cytassist = CytAssistImage(layout.images.cytassist, metadata.cytassist)

    scales = read_bin_scale_factors(layout.base_scale_factors, 2, version=version)
    for source in layout.coarse:
        read_bin_scale_factors(source.scale_factors, source.size_um, version=version)

    return metadata, scales, cytassist


def _raw_for_nuclei(layout: VisiumHDLayout, native: Counts | None, shape: tuple[int, int]) -> Counts | None:
    """Reuse the calibrated raw population, or validate the aggregation-only matrix."""
    nuclei = counted_nuclei(layout.segmentation)
    if nuclei is None:
        return None
    if layout.native is not None and layout.native.role == "raw":
        return native
    version = layout.identity.spaceranger_version
    raw = read_counts(nuclei.raw, role="raw", version=version)
    parse_bin_barcodes(raw.obs.index, 2, shape, raw.path, version=version)
    return raw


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

    if bin_counts == "raw_probe" and sizes != (2,):
        message = "bin_counts='raw_probe' requires bin_sizes=(2,)."
        raise ValueError(message)

    return selection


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
        stored sizes. Output sizes are ordered numerically.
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
        For automatic pixel-only output, registration fitted from native
        or coarse positions, repaired annotation names and ambiguous or repeated feature names.

    Notes
    -----
    With coarse positions only, the global origin and orientation may
    differ slightly from a full import. Count-free selections
    and CytAssist also require a feature slice. Nucleus counts sum raw bins
    assigned to each nucleus, including off-tissue bins. The microscope
    affine approximates projective registration. See the residuals in
    ``attrs["visium_hd"]``. CytAssist resamples bilinearly. Keep inputs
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
    if isinstance(layout, DepositedBins):
        return read_deposited_bins(
            layout, bin_geometry=bin_geometry, raster=options.raster, make_var_names_unique=make_var_names_unique
        )

    version = layout.identity.spaceranger_version
    metadata, scales, cytassist = _metadata(layout)
    shape = metadata.shape if metadata is not None else read_grid_shape(layout.base_positions, version=version)

    native = read_counts(layout.native.path, role=layout.native.role, version=version) if layout.native else None
    frame, positions = fit_slide_frame(
        layout.base_positions,
        shape,
        version=version,
        microscope=None if metadata is None else metadata.microscope,
        registration_path=layout.feature_slice,
        matrix=native,
    )
    if layout.native and positions is not None:
        validate_population(positions, layout.native, layout.base_positions, version=version)

    shapes: dict[str, gpd.GeoDataFrame] = {}
    tables: dict[str, AnnData] = {}
    if layout.segmentation is not None:
        shapes, tables = read_segmentations(
            layout.segmentation,
            frame,
            _raw_for_nuclei(layout, native, shape),
            policy=policy,
            make_var_names_unique=make_var_names_unique,
            version=version,
        )

    labels, bin_shapes, bin_tables = bin_products(
        aligned_bins(layout, shape, frame, native, positions),
        frame,
        version=version,
        bin_geometry=bin_geometry,
        raster=options.raster,
        make_var_names_unique=make_var_names_unique,
    )
    shapes.update(bin_shapes)
    tables.update(bin_tables)

    images = (
        {} if layout.images is None else read_images(layout.images, frame, scales, cytassist, options, version=version)
    )

    result = SpatialData(images=images, shapes=shapes, labels=labels, tables=tables)

    fitted = metadata is None or metadata.microscope is None
    if fitted:
        reason = "missing feature slice" if metadata is None else "null microscope transforms in the feature slice"
        warn_user(
            f"visium_hd: {reason}. Fitted microscope registration from native 2 µm positions "
            "and checked it against the grid. See image_affine_max_residual_um in attrs['visium_hd']."
        )

    result.attrs["visium_hd"] = {
        **dataset_metadata(layout.identity),
        "microns_per_pixel": scales.microns_per_pixel,
        "coordinate_units": "micrometres",
        "registration_source": "positions" if fitted else "feature_slice",
        "image_affine_max_residual_um": frame.max_residual_um,
        "image_affine_rms_residual_um": frame.rms_residual_um,
    }
    set_reader_provenance(result.attrs, reader="visium_hd")
    return result
