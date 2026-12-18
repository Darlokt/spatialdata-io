"""Read one chip's SAW products, preserving the native grid and available calibration.

A plain read selects the original cell population. Each raw population
and each independent H5AD has one linked target. Analysis membership is
checked before filtering cell contours. TIFFs remain lazy and contribute
no table identities. Without a physical pitch, standalone rasters keep
their own pixel frame.

References
----------
- `SAW 8.2 count outputs
  <https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/analysis/outputs/count-outputs>`_
- `STOmics gene expression format
  <https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/advanced/expression-matrix-format>`_
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal, get_args

import pandas as pd
from spatialdata import SpatialData

from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS
from spatialdata_io.readers._utils.elements import select_elements
from spatialdata_io.readers._utils.errors import SourceIdentity, reading, warn_user
from spatialdata_io.readers._utils.geometry.policy import validate_invalid_geometry_policy
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.provenance import set_reader_provenance
from spatialdata_io.readers.stereoseq._analysis import population_stem, read_analyses
from spatialdata_io.readers.stereoseq._cells import read_cells
from spatialdata_io.readers.stereoseq._geometry import make_points, make_polygons
from spatialdata_io.readers.stereoseq._layout import Element, discover_layout
from spatialdata_io.readers.stereoseq._rasters import read_image, read_mask
from spatialdata_io.readers.stereoseq._square import SquareCounts, read_square
from spatialdata_io.readers.stereoseq._tables import analysis_table, finalize_positions, link_table, select_cells
from spatialdata_io.readers.stereoseq._transforms import transformations

if TYPE_CHECKING:
    import anndata as ad
    import dask.dataframe as dd
    import geopandas as gpd
    from spatialdata.transformations import BaseTransformation

    from spatialdata_io.readers._utils.geometry.policy import InvalidGeometryPolicy
    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.table.owned import SparseDuplicateSummary
    from spatialdata_io.readers.stereoseq._cells import CellCounts
    from spatialdata_io.readers.stereoseq._layout import CountRole, Population, StereoseqLayout


def _choice[T: str](value: T, name: str, choices: tuple[T, ...]) -> T:
    """Check a string option against its supported values."""
    if not isinstance(value, str):
        message = f"{name} must be one of {list(choices)}; found {type(value).__name__}."
        raise TypeError(message)
    if value not in choices:
        message = f"{name} must be one of {list(choices)}; found {value!r}."
        raise ValueError(message)
    return value


def _sequence[T](values: Sequence[T], name: str) -> tuple[T, ...]:
    """Freeze a public sequence option after rejecting bare strings and scalars."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        message = f"{name} must be a sequence, not a scalar or string."
        raise TypeError(message)
    return tuple(values)


def _dataset_id(value: str | None) -> str | None:
    """Validate a sample selector; it selects files and never names elements."""
    if value is None:
        return None
    if not isinstance(value, str):
        message = f"dataset_id must be a string; found {type(value).__name__}."
        raise TypeError(message)
    if not value or value in {".", ".."} or any(character in value for character in "/\\\0"):
        message = "dataset_id must be a nonempty sample filename component."
        raise ValueError(message)
    return value


def _bin_selection(
    values: Sequence[int] | Literal["all"] | None, *, selected: bool, discover_all: bool
) -> tuple[int, ...] | Literal["all"]:
    """Normalize the requested bins to sorted distinct positive sizes or the all-bins selector."""
    if discover_all and values is None:
        return "all"
    if selected != (values is not None):
        message = "Select bins and supply bin_sizes together."
        raise ValueError(message)
    if values is None:
        return ()
    if isinstance(values, str) and values == "all":
        return "all"

    bins = _sequence(values, "bin_sizes")
    if any(isinstance(size, bool) or not isinstance(size, int) for size in bins):
        message = "bin_sizes must contain positive integers, or be the scalar 'all'."
        raise TypeError(message)

    if not bins or any(size <= 0 for size in bins) or len(set(bins)) != len(bins):
        message = "bin_sizes must contain distinct positive integers."
        raise ValueError(message)
    return tuple(sorted(bins))


def _path(value: str | Path, name: str) -> str | Path:
    """Check the type of an artifact option before resolving it against the root."""
    if not isinstance(value, (str, Path)):
        message = f"{name} must contain filesystem paths; found {type(value).__name__}."
        raise TypeError(message)
    return value


def _paths(
    elements: frozenset[Element],
    square: str | Path | None,
    cells: str | Path | None,
    adjusted: str | Path | None,
    analyses: Sequence[str | Path] | None,
) -> tuple[dict[CountRole, Path], tuple[Path, ...]]:
    """Validate path syntax and product dependencies without consulting the working directory.

    Each explicit GEF path requires its own population. Analyses always
    need an explicit list of distinct H5AD paths. Leave relative paths
    unresolved until the dataset root is known.
    """
    overrides: dict[CountRole, Path] = {}
    options: tuple[tuple[CountRole, str, str | Path | None], ...] = (
        ("bins", "square_counts_file", square),
        ("cells", "cell_counts_file", cells),
        ("adjusted_cells", "adjusted_cell_counts_file", adjusted),
    )
    for role, option, file in options:
        if file is None:
            continue
        if role not in elements:
            message = f"{option} requires {role}."
            raise ValueError(message)
        overrides[role] = Path(_path(file, option))

    files = (
        ()
        if analyses is None
        else tuple(Path(_path(f, "analysis_files")) for f in _sequence(analyses, "analysis_files"))
    )
    if (
        ("analyses" in elements) != (analyses is not None)
        or (analyses is not None and not files)
        or len(set(files)) != len(files)
    ):
        message = "Select analyses and supply distinct, nonempty analysis_files together."
        raise ValueError(message)
    return overrides, files


def _check_available(layout: StereoseqLayout, *, require_bins: bool, require_cells: bool, require_raster: bool) -> None:
    """Enforce explicit resolution, geometry and raster choices after discovery."""
    if require_bins and layout.square is None:
        message = "bin_sizes requires an available square GEF."
        raise ValueError(message)
    if require_cells and not layout.cells:
        message = "Polygon cell_geometry requires cells or adjusted_cells."
        raise ValueError(message)
    if not layout.images and require_raster:
        message = "Non-default scale_factors and chunks require a raster product."
        raise ValueError(message)


def _products(elements: Sequence[Element] | Literal["all"] | None, *, analyses: bool) -> frozenset[Element]:
    """Limit analysis discovery to caller-provided files."""
    selection = select_elements(elements, get_args(Element))
    if selection == "all":
        selected = frozenset[Element](e for e in get_args(Element) if e != "analyses" or analyses)
    else:
        selected = selection or frozenset[Element](("cells",))
    return selected


def stereoseq(  # noqa: PLR0913 - Explicit format and product choices.
    path: str | Path,
    *,
    elements: Sequence[Element] | Literal["all"] | None = None,
    dataset_id: str | None = None,
    bin_sizes: Sequence[int] | Literal["all"] | None = None,
    square_counts_file: str | Path | None = None,
    cell_counts_file: str | Path | None = None,
    adjusted_cell_counts_file: str | Path | None = None,
    analysis_files: Sequence[str | Path] | None = None,
    cell_geometry: Literal["centroid", "polygon"] = "centroid",
    invalid_geometries: Literal["keep", "drop", "raise"] = "keep",
    scale_factors: Sequence[int] | Literal["auto"] = DEFAULT_SCALE_FACTORS,
    chunks: int | tuple[int, int, int] = DEFAULT_CHUNKS,
    path_policy: Literal["strict", "relaxed"] = "strict",
) -> SpatialData:
    """Read transcriptomic Stereo-seq counts, clustering results and registered images.

    Supported layouts include compact numbered outputs, SAW 7.0 and 7.1
    numbered runs, SAW 8.0 through 8.2 task or ``outs`` directories and flat
    exports. Each raw population needs its own GEF. A flat export needs
    explicit count paths. See the :doc:`Stereo-seq guide </readers/stereoseq>`
    for file trees and examples.

    Parameters
    ----------
    path
        Dataset root. Relative caller paths resolve under this directory.
    elements
        Pass ``"all"`` to discover count populations and images for one chip.
        Flat counts and analyses still need explicit paths.
        The default ``("cells",)`` reads the original cell GEF as a table
        and centroid points. An explicit sequence replaces the default.
        Select ``bins``, ``cells``, ``adjusted_cells``, ``analyses``,
        ``registered_images``, ``cell_masks``, ``tissue_masks``, ``distance_masks``,
        ``expression_image`` or ``expression_tissue_mask``. Require every product.
    dataset_id
        Exact chip serial. Inferred when unique. Never renames output keys.
    bin_sizes
        Required for explicitly named bins. With ``elements="all"``, omission
        selects all stored sizes. Distinct positive stored side lengths in DNA
        nanoball grid units or ``"all"``. Output order is numeric.
    square_counts_file
        Select a square GEF explicitly for whole-chip raw counts, a flat
        export or a choice between multiple tissue or full GEFs.
    cell_counts_file
        Original ``*.cellbin.gef`` override.
    adjusted_cell_counts_file
        Expanded ``*.adjusted.cellbin.gef`` override.
    analysis_files
        Distinct native clustering H5AD paths, required only for analyses.
        Absolute caller paths can be outside the dataset.
    cell_geometry
        Choose ``"centroid"`` (default) or ``"polygon"`` for each selected cell population.
    invalid_geometries
        For polygons, ``"keep"`` (default) preserves invalid topology,
        ``"raise"`` fails and ``"drop"`` removes each affected cell and its
        linked row. Analyses, other populations and masks are independent.
    scale_factors
        Pyramid factors for images and labels. Use ``"auto"`` for chunk-based
        levels, an empty sequence for one scale or integer factors of at least two.
    chunks
        Positive scalar or C, Y, X chunk sizes. Labels use the spatial sizes.
    path_policy
        Strict discovery confines relative paths to the root. Relaxed discovery
        permits staged symlinks with external targets.

    Returns
    -------
    SpatialData
        Each ``bin_<N>_table`` links to ``bin_<N>_points`` by zero-based int64
        row in first-occurrence order. ``cell_table`` links by uint64 source
        ID to ``cell_centroids`` or ``cell_boundaries``. Expanded cells use
        the ``adjusted_`` prefix. Each ``<population>_analysis[_r<resolution>]``
        has its own ``_table`` and ``_points`` linked by H5AD observation name.
        Here ``<population>`` is ``cell``, ``adjusted_cell`` or ``bin_<N>``.
        Registered stains yield ``<stain>_registered_image`` and selected
        ``_cell_mask``, ``_tissue_mask`` or ``_distance_mask_<distance>`` labels.
        Unstained files omit the prefix. Expression rasters use their selectors.

    Raises
    ------
    TypeError, ValueError
        For invalid options, incompatible selections or invalid analysis expression.
    FileNotFoundError, NotADirectoryError, IsADirectoryError
        For missing inputs or artifacts of the wrong kind.
    ReaderFormatError
        For malformed, ambiguous or inconsistent inputs or rejected polygons.

    Warns
    -----
    UserWarning
        If selected rasters have no matching calibration and remain in pixels.
        For repaired annotation or stain names, duplicate analysis sparse
        entries and inconsistent declared GEF versions.

    Notes
    -----
    Counts are eager canonical CSR sparse arrays with source feature order.
    Raw GEF tables use ``geneID`` for ``var_names`` when available and keep
    display names in ``var["geneName"]``. Otherwise the index uses ``gene``
    for square bins or ``geneName`` for cells. When reading both sources,
    each analysis feature must match an identity in the corresponding GEF.
    Native X and exons use float32 through 2²⁴ and float64 through 2⁵³.
    Repeated square counts for a feature at one site sum exactly. Repeated
    feature records for one native cell fail. H5AD rows,
    feature order, unrelated layers and embeddings remain independent.
    Analysis expression layers ``counts``, ``exon`` and ``log1p`` become CSR.

    Square points mark the stored upper-left bin positions. Points and
    polygons store native XY. Their ``global`` transform uses
    micrometres per grid site. Tables retain source ``obsm["spatial_grid"]``
    and float64 micrometre ``obsm["spatial"]``. Pixel centres align to grid
    sites. Uncalibrated standalone rasters use ``image_pixels``.
    Images are lazy CYX in source order and dtype. Masks are lazy boolean
    or integer YX labels. Keep inputs accessible for deferred tile or strip reads.
    Use the native mask or ``scale0`` for measurements. A coarser scale can
    omit small objects. Mask values have no inferred link to cell IDs.

    References
    ----------
    https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/analysis/outputs/count-outputs
    https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/advanced/expression-matrix-format

    Examples
    --------
    Select only bin 50 from a task containing multiple stored resolutions.

    >>> from spatialdata_io import stereoseq
    >>> slide = stereoseq("task", elements=("bins",), bin_sizes=(50,))
    >>> list(slide.tables)
    ['bin_50_table']

    In a GEF that stores both IDs and names, look up the first two
    display names by their stable IDs.

    >>> slide.tables["bin_50_table"].var["geneName"].head(2).to_dict()
    {'g_z': 'z', 'g_a': 'a'}

    Select both stored resolutions to compare expression across bin sizes.

    >>> both = stereoseq("task", elements=("bins",), bin_sizes=(1, 50))
    >>> list(both.tables)
    ['bin_1_table', 'bin_50_table']
    """
    selected = _products(elements, analyses=analysis_files is not None)
    serial = _dataset_id(dataset_id)
    bins = _bin_selection(bin_sizes, selected="bins" in selected, discover_all=elements == "all")
    overrides, files = _paths(selected, square_counts_file, cell_counts_file, adjusted_cell_counts_file, analysis_files)

    _choice(cell_geometry, "cell_geometry", ("centroid", "polygon"))
    policy = validate_invalid_geometry_policy(invalid_geometries)
    if cell_geometry == "polygon" and selected.isdisjoint({"cells", "adjusted_cells"}):
        message = "Polygon cell_geometry requires cells or adjusted_cells."
        raise ValueError(message)
    if cell_geometry != "polygon" and policy != "keep":
        message = "invalid_geometries requires polygon cell_geometry."
        raise ValueError(message)

    raster = make_raster_options(scale_factors, chunks)
    custom_raster = raster.scale_factors != DEFAULT_SCALE_FACTORS or raster.chunks != DEFAULT_CHUNKS
    if selected.issubset({"bins", "cells", "adjusted_cells", "analyses"}) and custom_raster:
        message = "Non-default scale_factors and chunks require a raster product."
        raise ValueError(message)

    layout = discover_layout(
        path,
        elements=selected,
        discover_all=elements == "all",
        dataset_id=serial,
        bins=bins,
        overrides=overrides,
        analysis_files=files,
        borders=cell_geometry == "polygon",
        path_policy=path_policy,
    )

    if elements == "all":
        _check_available(
            layout,
            require_bins=bin_sizes is not None,
            require_cells=cell_geometry == "polygon",
            require_raster=custom_raster,
        )

    return _assemble(layout, policy, raster)


def _assemble(layout: StereoseqLayout, policy: InvalidGeometryPolicy, raster: RasterOptions) -> SpatialData:
    """Reconcile selected populations before constructing elements in the shared chip frame."""
    squares = read_square(layout.square) if layout.square is not None else ()
    cells = tuple(read_cells(source) for source in layout.cells)
    populations: dict[Population, SquareCounts | CellCounts] = {s.bin_size: s for s in squares}
    populations.update((c.source.population, c) for c in cells)

    # A contour drop must never hide an analysis row with an unknown owner.
    analyses, pitch = read_analyses(layout.analyses, counts=populations, resolution=layout.pitch)

    frame = transformations(pitch)
    points, shapes, tables = _raw_elements(populations, frame, policy)
    duplicates: list[tuple[Path, list[SparseDuplicateSummary]]] = []
    for analysis in analyses:
        target = analysis.name + "_points"
        index = analysis.table.obs_names
        points[target] = make_points(analysis.coordinates, index, transformations=frame)
        sums: list[SparseDuplicateSummary] = []
        tables[analysis.name + "_table"] = analysis_table(
            analysis, target, from_gef=analysis.population in populations, duplicate_sums=sums
        )
        if sums:
            duplicates.append((analysis.source.file, sums))

    image_frame = transformations(pitch, raster=True)
    images = {}
    labels = {}
    for image in layout.images:
        if image.kind == "image":
            images[image.name] = read_image(image, raster=raster, transformations=image_frame)
        else:
            labels[image.name] = read_mask(image, raster=raster, transformations=image_frame)

    result = SpatialData(images=images, labels=labels, points=points, shapes=shapes, tables=tables)
    if layout.dataset_id is not None:
        result.attrs["stereoseq"] = {"dataset_id": layout.dataset_id}
    set_reader_provenance(result.attrs, reader="stereoseq", format_version=layout.version)
    for file, sums in duplicates:
        warn_user(f"stereoseq {file.name}: " + "; ".join(map(str, sums)))
    return result


def _raw_elements(
    populations: dict[Population, SquareCounts | CellCounts],
    frame: dict[str, BaseTransformation],
    policy: InvalidGeometryPolicy,
) -> tuple[dict[str, dd.DataFrame], dict[str, gpd.GeoDataFrame], dict[str, ad.AnnData]]:
    """Build raw targets in native order after analysis membership is established.

    Square sites use consecutive row numbers. Cell targets use source
    IDs, which can have gaps. Only polygon selection can remove cells.
    Apply the retained IDs to the corresponding table before converting
    its reference positions to micrometres and validating the link.
    """
    points: dict[str, dd.DataFrame] = {}
    shapes: dict[str, gpd.GeoDataFrame] = {}
    tables: dict[str, ad.AnnData] = {}

    for population, product in populations.items():
        name = population_stem(population)
        source = product.source
        context = SourceIdentity("stereoseq", f"{name} counts", source.version)
        table = product.table
        table.obsm["spatial"] = product.coordinates

        if isinstance(product, SquareCounts):
            target = name + "_points"
            index = pd.RangeIndex(table.n_obs)
            points[target] = make_points(product.coordinates, index, transformations=frame)
            position = "source_bin_reference_position"
        else:
            index = pd.Index(product.cell_ids)
            position = "vendor_cell_center"
            if product.borders is None:
                target = name + "_centroids"
                points[target] = make_points(product.coordinates, index, transformations=frame)
            else:
                target = name + "_boundaries"
                with reading(SourceIdentity("stereoseq", "cell borders", source.version), source.file):
                    geometry = make_polygons(
                        product.coordinates, product.borders, index, policy=policy, transformations=frame
                    )
                shapes[target] = geometry
                index = geometry.index
                with reading(context, source.file):
                    table = select_cells(table, index)

        with reading(context, source.file):
            finalize_positions(
                table,
                source.grid.resolution,
                position,
                calibration=f"GEF resolution = {source.grid.resolution} nm per grid unit",
            )
            tables[name + "_table"] = link_table(table, target, index)

    return points, shapes, tables
