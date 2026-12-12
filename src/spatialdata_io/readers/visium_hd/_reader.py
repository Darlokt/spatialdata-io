"""Read selected Space Ranger HD products in one calibrated slide frame.

The native 2 µm positions determine registration for every read. A bin
table follows matrix order, while a label is a one-based row number.
Nuclei borrow the selected cell population and aggregate raw native
counts before any joint bin output takes ownership of that matrix.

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
from xarray import DataArray

from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.geometry.policy import validate_invalid_geometry_policy
from spatialdata_io.readers._utils.provenance import set_reader_provenance
from spatialdata_io.readers.visium_hd._cells import read_segmentations
from spatialdata_io.readers.visium_hd._counts import read_counts, validate_population
from spatialdata_io.readers.visium_hd._images import make_image_options, read_images
from spatialdata_io.readers.visium_hd._layout import (
    BinCounts,
    Cells,
    CountedNuclei,
    Element,
    NucleusTable,
    Selection,
    discover_layout,
)
from spatialdata_io.readers.visium_hd._metadata import dataset_metadata, read_bin_scale_factors, read_source_metadata
from spatialdata_io.readers.visium_hd._positions import fit_slide_frame, read_grid_shape, read_positions
from spatialdata_io.readers.visium_hd._schemas import parse_bin_barcodes
from spatialdata_io.readers.visium_hd._tables import make_bin

if TYPE_CHECKING:
    from collections.abc import Iterator

    import geopandas as gpd
    import pandas as pd
    from anndata import AnnData
    from xarray import DataTree

    from spatialdata_io.readers.visium_hd._counts import Counts
    from spatialdata_io.readers.visium_hd._layout import VisiumHDLayout
    from spatialdata_io.readers.visium_hd._metadata import ScaleFactors, SourceMetadata
    from spatialdata_io.readers.visium_hd._transforms import SlideFrame


def _bin_sizes(values: object) -> tuple[int, ...] | Literal["all"]:
    """Validate the public bin selection and own its deterministic order."""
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


def _elements(value: Sequence[Element] | None) -> frozenset[Element] | None:
    """Distinguish optional discovery from an exact, nonempty selection."""
    if value is None:
        return None
    if isinstance(value, str) or not isinstance(value, Sequence) or not all(isinstance(item, str) for item in value):
        message = "elements must be a sequence of product names."
        raise TypeError(message)
    names = frozenset(value)
    if not names or len(names) != len(value):
        message = "elements must contain distinct names and cannot be empty."
        raise ValueError(message)
    if unknown := names.difference(get_args(Element)):
        message = f"Unknown Visium HD elements {sorted(unknown)!r}."
        raise ValueError(message)
    return names


def _metadata(layout: VisiumHDLayout) -> tuple[SourceMetadata | None, ScaleFactors, tuple[int, int]]:
    """Check selected calibrations and registration prerequisites before a grid scan."""
    version = layout.identity.spaceranger_version
    metadata = None if layout.feature_slice is None else read_source_metadata(layout.feature_slice, version=version)
    if (
        layout.images is not None
        and layout.images.cytassist is not None
        and (metadata is None or metadata.cytassist is None)
    ):
        raise ReaderFormatError(
            context=ReaderErrorContext("visium_hd", "CytAssist registration", version),
            path=layout.feature_slice,
            found="null CytAssist transform matrices",
            expected="a non-null CytAssist matrix pair for requested image placement",
        )
    scales = read_bin_scale_factors(layout.base_scale_factors, 2, version=version)
    for source in layout.coarse:
        read_bin_scale_factors(source.scale_factors, source.size_um, version=version)
    shape = (
        read_grid_shape(layout.base_positions, version=version)
        if metadata is None
        else (metadata.nrows, metadata.ncols)
    )
    return metadata, scales, shape


def _raw_for_nuclei(layout: VisiumHDLayout, native: Counts | None, shape: tuple[int, int]) -> Counts | None:
    """Reuse the calibrated raw population, or validate the aggregation-only matrix."""
    source = layout.segmentation
    if not isinstance(source, Cells | NucleusTable) or not isinstance(source.nuclei, CountedNuclei):
        return None
    if layout.native is not None and layout.native.role == "raw":
        return native
    version = layout.identity.spaceranger_version
    raw = read_counts(source.nuclei.raw, role="raw", version=version)
    parse_bin_barcodes(raw.obs.index, 2, shape, raw.path, version=version)
    return raw


def _selection(  # noqa: PLR0913 - Public product choices.
    elements: Sequence[Element] | None,
    bin_sizes: Sequence[int] | Literal["all"],
    *,
    bin_counts: BinCounts,
    cell_counts: Literal["filtered", "raw"],
    bin_geometry: Literal["squares", "labels"],
    fullres_image_file: str | Path | None,
) -> Selection:
    """Check product dependencies before resolving any paths."""
    items = _elements(elements)
    sizes = _bin_sizes(bin_sizes)
    _choice(bin_geometry, parameter="bin_geometry", choices=("labels", "squares"))
    _choice(bin_counts, parameter="bin_counts", choices=get_args(BinCounts))
    _choice(cell_counts, parameter="cell_counts", choices=("filtered", "raw"))
    if fullres_image_file is not None and not isinstance(fullres_image_file, str | Path):
        message = "fullres_image_file must be a string or path."
        raise TypeError(message)
    if items is not None:
        if "bins" not in items and (sizes != "all" or bin_counts != "filtered" or bin_geometry != "labels"):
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
    return Selection(items, sizes, bin_counts, cell_counts, fullres_image_file)


def _aligned_bins(
    layout: VisiumHDLayout,
    shape: tuple[int, int],
    frame: SlideFrame,
    native: Counts | None,
    positions: pd.DataFrame | None,
) -> Iterator[tuple[int, tuple[int, int], Counts, pd.DataFrame]]:
    """Reuse the calibrated native rows and align one coarser matrix at a time."""
    if native is not None and positions is not None:
        yield 2, shape, native, positions
    version = layout.identity.spaceranger_version
    for source in layout.coarse:
        size = source.size_um
        factor = size // 2
        grid = ((shape[0] + factor - 1) // factor, (shape[1] + factor - 1) // factor)
        counts = read_counts(source.matrix.path, role=source.matrix.role, version=version)
        aligned = read_positions(
            source.positions, grid, counts.obs.index, size, frame, version=version, matrix_path=counts.path
        )
        validate_population(aligned, source.matrix, source.positions, version=version)
        yield size, grid, counts, aligned


def visium_hd(  # noqa: PLR0913 - Explicit format choices.
    path: str | Path,
    *,
    elements: Sequence[Element] | None = None,
    bin_sizes: Sequence[int] | Literal["all"] = "all",
    fullres_image_file: str | Path | None = None,
    bin_geometry: Literal["labels", "squares"] = "labels",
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
    """Read one Space Ranger Visium HD output directory in slide micrometres.

    Space Ranger 3.0 and 3.1 write binned outputs. Versions 4.0 and 4.1 also
    support segmentation::

        outs/
        ├── feature_slice.h5                   # 3.0: hd_feature_slice.h5
        ├── barcode_mappings.parquet           # 4.x; or inside segmented_outputs/
        ├── binned_outputs/
        │   ├── square_002um/                  # always required: calibrates every read
        │   │   ├── filtered_feature_bc_matrix.h5
        │   │   ├── raw_feature_bc_matrix.h5
        │   │   ├── raw_probe_bc_matrix.h5     # probe-based assays, 2 µm only
        │   │   └── spatial/
        │   │       ├── tissue_positions.parquet
        │   │       ├── scalefactors_json.json
        │   │       ├── tissue_hires_image.png  # optional
        │   │       ├── tissue_lowres_image.png # optional
        │   │       └── cytassist_image.tiff    # optional
        │   └── square_008um/, square_016um/, ...  # same structure, any stored even size
        ├── segmented_outputs/                 # 4.x
        │   ├── filtered_feature_cell_matrix.h5
        │   ├── raw_feature_cell_matrix.h5
        │   ├── cell_segmentations.geojson
        │   └── nucleus_segmentations.geojson
        └── spatial/                           # optional root images take precedence

    10x sample downloads may prefix the root files with a dataset name. The
    layout is recognized from the artifacts present and their fields. Known
    ``software_version`` producer labels must agree across the consumed
    HDF5 sources after removing any leading ``spaceranger-`` prefix. At most
    one distinct ``library_ids`` entry may occur. The format guide describes
    discovery in detail.

    Parameters
    ----------
    path
        Space Ranger ``outs`` directory.
    elements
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
        Use lazy uint32 labels, with zero for background, or eager nominal
        square polygons at the selected resolution.
    bin_counts
        Select filtered features under tissue, raw features including background,
        or raw probes with ``bin_sizes=(2,)``.
    cell_counts
        Filtered or raw cell matrix defining both linked segmentation populations.
    make_var_names_unique
        Disambiguate repeated feature names with AnnData suffixes. Probe IDs
        remain literal.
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
        Positive scalar or C, Y, X sizes. Labels use the spatial sizes.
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
        selectors. Every element maps to ``global`` in micrometres.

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
        For repaired annotation names and ambiguous or repeated feature names.

    Notes
    -----
    Every read requires native positions and scales. Count-free selections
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
    >>> from spatialdata_io import visium_hd
    >>> slide = visium_hd("outs", elements=("bins",), bin_sizes=(8, 16))  # doctest: +SKIP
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
    version = layout.identity.spaceranger_version
    metadata, scales, shape = _metadata(layout)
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
    labels: dict[str, DataArray | DataTree] = {}
    for size, grid, counts, aligned in _aligned_bins(layout, shape, frame, native, positions):
        name, geometry, table = make_bin(
            counts,
            aligned,
            size,
            grid,
            frame,
            squares=bin_geometry == "squares",
            raster=options.raster,
            make_var_names_unique=make_var_names_unique,
            version=version,
        )
        tables[name + "_table"] = table
        if isinstance(geometry, DataArray):
            labels[name] = geometry
        else:
            shapes[name] = geometry
    images = (
        {} if layout.images is None else read_images(layout.images, frame, scales, metadata, options, version=version)
    )
    result = SpatialData(images=images, shapes=shapes, labels=labels, tables=tables)
    result.attrs["visium_hd"] = dataset_metadata(layout.identity, scales, frame)
    set_reader_provenance(result.attrs, reader="visium_hd")
    return result
