"""Assemble a Stellaromics Pyxa RNA region in global micrometres.

The cell-by-gene file supplies expression and feature order. Cell metadata
supplies one XYZ centroid per literal cell ID. The expression table annotates
these centroids even when a cell falls outside the selected mosaic level.
Studio annotations, transcript assignments and segmentation resolve against the
same cell population.

Images and labels can select independent native levels of the OME-NGFF
mosaic. The image reads its pixels lazily from the chosen array. For labels,
the mosaic defines the target grid and the cell metadata calibrates the native
polygons. A single segmentation scan builds the requested shapes and collects
geometry for lazy voxel sampling.

References
----------
https://huggingface.co/datasets/Stellaromics/demo
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal, get_args

from spatialdata import SpatialData

from spatialdata_io._raster_defaults import DEFAULT_SCALE_FACTORS
from spatialdata_io.experimental.pyxa._counts import read_counts
from spatialdata_io.experimental.pyxa._geometry import read_segmentation
from spatialdata_io.experimental.pyxa._images import read_image
from spatialdata_io.experimental.pyxa._labels import label_candidates, make_labels
from spatialdata_io.experimental.pyxa._layout import SEGMENTATION, Element, FullCounts, RnaRegion, discover_layout
from spatialdata_io.experimental.pyxa._metadata import MOSAIC_CONTEXT, MosaicGrids, inspect_mosaic
from spatialdata_io.experimental.pyxa._tables import align_cells, build_cells, label_ranks, read_metadata, read_studio
from spatialdata_io.experimental.pyxa._transcripts import read_transcripts
from spatialdata_io.experimental.pyxa._transforms import calibrate
from spatialdata_io.readers._utils.elements import select_elements
from spatialdata_io.readers._utils.errors import SourceIdentity, reading
from spatialdata_io.readers._utils.geometry.policy import validate_invalid_geometry_policy
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.provenance import set_reader_provenance

if TYPE_CHECKING:
    from collections.abc import Sequence

    import dask.dataframe as dd
    import geopandas as gpd
    from anndata import AnnData
    from xarray import DataArray, DataTree

    from spatialdata_io.experimental.pyxa._layout import ImageOnly
    from spatialdata_io.readers._utils.geometry.policy import InvalidGeometryPolicy
    from spatialdata_io.readers._utils.image.options import RasterOptions


def _check_available(
    layout: ImageOnly | RnaRegion, *, require_image: bool, require_labels: bool, require_geometry: bool
) -> None:
    """Reject explicit levels or policies without a matching product."""
    if layout.mosaic is None and require_image:
        msg = "pyxa: explicit image level or raster options require a mosaic."
        raise ValueError(msg)
    if require_labels and (layout.mosaic is None or layout.mosaic.label_level is None):
        msg = "pyxa: label_level requires segmentation and a mosaic grid."
        raise ValueError(msg)
    if require_geometry and (not isinstance(layout, RnaRegion) or layout.geometry is None):
        msg = "pyxa: invalid_geometries requires a segmentation product."
        raise ValueError(msg)


def _validate_options(
    selected: frozenset[Element], *, analysis: bool, invalid_geometries: InvalidGeometryPolicy
) -> InvalidGeometryPolicy:
    """Check scientific options before looking for RNA files."""
    policy = validate_invalid_geometry_policy(invalid_geometries)
    if not isinstance(analysis, bool):
        msg = "pyxa: analysis must be a boolean."
        raise TypeError(msg)
    if analysis and "cells" not in selected:
        msg = "pyxa: analysis requires cells."
        raise ValueError(msg)
    if policy != "keep" and not selected & SEGMENTATION:
        msg = "pyxa: invalid_geometries requires a segmentation product."
        raise ValueError(msg)

    return policy


def pyxa(  # noqa: PLR0913 - explicit choices select independent source products.
    path: str | Path,
    *,
    elements: Sequence[Element] | Literal["all"] | None = None,
    mosaic_source: str | Path | None = None,
    analysis: bool = False,
    invalid_geometries: Literal["keep", "drop", "raise"] = "keep",
    image_level: int | None = None,
    label_level: int | None = None,
    scale_factors: Sequence[int] | Literal["auto"] = DEFAULT_SCALE_FACTORS,
    chunks: int | tuple[int, int, int] | tuple[int, int, int, int] | None = None,
    path_policy: Literal["strict", "relaxed"] = "strict",
) -> SpatialData:
    """Read selected cells, transcripts, shapes and registered volumes from one Pyxa region.

    By default, read the cell expression table and 3D centroids. See the
    :doc:`Pyxa guide </readers/pyxa>` for an example using the public crop
    and a separate workflow with Studio annotations.

    Parameters
    ----------
    path
        Flat export directory or an instrument region with tables under
        ``ag_output/`` and a mosaic under ``Region/mosaic/``.
    elements
        Pass ``"all"`` to discover products from a single compatible export.
        Labels require both segmentation and a mosaic grid.
        Select distinct products. The default ``None`` loads only ``"cells"``
        (the table and centroid pair). An explicit sequence replaces the
        default and requires every selection. Other choices are ``"transcripts"``,
        ``"cell_boundaries"``, ``"cell_footprints"``, ``"mosaic_image"`` and
        ``"cell_labels"``. An image alone needs no RNA export.
    mosaic_source
        Directory or ZIP override for selected rasters. Relative paths
        resolve against the input root. Absolute paths can be elsewhere.
    analysis
        Set to ``True`` to require ``"cells"`` and a Studio report. Adds
        cluster labels and three UMAP components. Unannotated cells keep
        their counts and have missing analysis values. Disabled by default.
    invalid_geometries
        Keep native outlines (default), drop every plane of an affected cell from all
        segmentation products, or raise. Labels require valid retained
        polygons even off-grid. A footprint must have a usable polygonal union.
        Drops preserve ranks, counts, centroids and transcript assignments.
    image_level
        Stored level of the selected mosaic image. Omission selects level 0
        (finest). Supplying a level requires selecting the image.
    label_level
        Independently select the native sampling grid for cell labels.
        Omission selects level 0. Supplying a level requires selecting labels.
    scale_factors
        Generate coarser scales with the SpatialData models. Each integer
        factor applies to Z, Y and X relative to the preceding scale.
        Explicit factors require a selected raster and must leave every
        spatial axis nonempty. Use ``()`` to keep just the native grid.
        The default ``"auto"`` sizes the pyramid from the output chunks.
    chunks
        Output chunk size at every scale. Use one size for all axes, three
        ``(c, y, x)`` sizes with a default depth of eight, or four ``(c, z, y, x)``
        sizes. ``None`` uses ``(1, 8, 256, 256)``. Labels use the same spatial
        sizes as images.
    path_policy
        Strict discovery (default) requires dataset artifacts to resolve within the root.
        Relaxed discovery also accepts symlinked artifacts stored elsewhere.

    Returns
    -------
    SpatialData
        With ``"cells"``, match the table and centroids by ID. Count and
        metadata files may list the same cells in different orders.

        * ``points["cell_centroids"]`` contains one XYZ point in global
          micrometres per metadata row, indexed by literal cell ID.
        * ``tables["table"]`` holds a canonical CSR sparse array with count-file
          row order and feature-header order, including zero-count cells and
          controls. Counts use float32 through 2²⁴ and float64 through 2⁵³.
          Its categorical ``region`` names the centroid points and ``cell_id``
          identifies the instance. ``obsm["spatial"]`` is float64 XY in
          micrometres and ``obs["Z_um"]`` retains the physical depth.

        ``points["transcripts"]`` contains XYZ points in global micrometres
        in file order. It retains the full categorical ``Gene`` panel and
        each ``cell_id``, including coincident records with different owners.
        IDs ending in ``_-1`` have ``assigned=False``.

        ``shapes["cell_boundaries"]`` retains one native XY (multi)polygon
        per source row with signed ``ZIndex``. ``shapes["cell_footprints"]`` projects a
        whole cell through depth. Their coordinate system is ``global`` when
        paired centroids verify both XY scales, otherwise ``segmentation_pixels``.
        A verified Z scale adds plane centres in ``Z_um``.

        ``images["mosaic_image"]`` is a CZYX volume in native unsigned dtype
        with the source channel names and the selected level's
        registration in global micrometres. ``labels["cell_labels"]`` is uint32
        ZYX on the selected native grid. Sampling requires verified X, Y
        and Z segmentation scales. Positive labels are one-based ranks of
        lexicographically sorted metadata cell IDs. Select ``"cells"`` too
        for the lookup in ``obs["label_id"]``. Some ranks may be absent.
        Each voxel centre samples its half-open native Z slab. Coverage includes
        the outer and hole boundaries and the interior of each polygon component.
        The highest label ID wins where multiple cells cover a centre. Zero means
        no eligible cell covers the centre. The table retains every cell.
        For label lookups, use the native grid (``scale0`` in a pyramid).
        Generated coarser levels can omit small objects.

        Result attributes record the reader, package version and
        the revision suffix when RNA artifacts are selected.

    Raises
    ------
    TypeError, ValueError
        If an option has the wrong type or an unsupported value.
    ReaderFormatError
        If the selected layout is ambiguous or unsupported, or its contents
        violate the export contract. Transcript row errors surface when the
        affected partition is computed.
    FileNotFoundError, NotADirectoryError, IsADirectoryError
        If a required or selected artifact is missing or has the wrong kind.

    Warns
    -----
    UserWarning
        If mosaic axes omit units and the reader uses the Stellaromics
        micrometre convention. See ``attrs["pyxa"]["assumed_micrometre_axes"]`` for the affected axes.

    Notes
    -----
    Projected metadata, selected expression and requested shapes are eager.
    Transcripts require a complete count header and matching cell IDs in
    the count and metadata files.
    Segmentation needs only metadata IDs, paired XYZ and the plane source.
    Labels additionally require the mosaic grid, without image pixels. Image pixels
    and transcript records remain path-backed and are read on compute. Keep
    those original sources available for the lifetime of the lazy elements.
    A label request scans the segmentation once and retains candidate geometry
    in memory at source precision. Shapes requested in the same call share the
    scan. Label tasks sample chunks of up to ``(8, 256, 256)`` using the in-memory
    geometry. Input files are read-only. Use the vendor transcript assignments
    for per-cell RNA counts.

    References
    ----------
    https://huggingface.co/datasets/Stellaromics/demo

    Examples
    --------
    Read cell expression and the slice polygons together with a coarser native
    image level. Select one source plane for an XY overlay.

    >>> from spatialdata_io.experimental import pyxa
    >>> region = pyxa("region", elements=("cells", "cell_boundaries", "mosaic_image"), image_level=1)
    >>> planes = region.shapes["cell_boundaries"]
    >>> first_slice = planes.loc[planes["ZIndex"] == planes["ZIndex"].min()]
    >>> first_slice["ZIndex"].unique().tolist()
    [-1]

    For expression and XYZ centroids alone, use the default selection.

    >>> cells = pyxa("region")
    >>> list(cells.tables), list(cells.points)
    (['table'], ['cell_centroids'])
    """
    selection = select_elements(elements, get_args(Element))
    if selection is None:
        selected = frozenset[Element](("cells",))
    elif selection == "all":
        selected = frozenset[Element](get_args(Element))
    else:
        selected = selection

    policy = _validate_options(selected, analysis=analysis, invalid_geometries=invalid_geometries)

    require_image = image_level is not None
    require_labels = label_level is not None
    image_level = _level(image_level, "image_level", "mosaic_image", selected)
    label_level = _level(label_level, "label_level", "cell_labels", selected)
    raster = make_raster_options(scale_factors, chunks, allow_volume=True)
    if mosaic_source is not None and not isinstance(mosaic_source, str | Path):
        msg = "pyxa: mosaic_source must be a filesystem path."
        raise TypeError(msg)
    if (
        image_level is None
        and label_level is None
        and (mosaic_source is not None or chunks is not None or raster.scale_factors != DEFAULT_SCALE_FACTORS)
    ):
        msg = "pyxa: mosaic_source, chunks and explicit scale_factors require mosaic_image or cell_labels."
        raise ValueError(msg)

    layout = discover_layout(
        path,
        elements=selected,
        discover_all=selection == "all",
        analysis=analysis,
        mosaic_source=mosaic_source,
        image_level=image_level,
        label_level=label_level,
        path_policy=path_policy,
    )
    if selection == "all":
        _check_available(
            layout,
            require_image=require_image or chunks is not None or raster.scale_factors != DEFAULT_SCALE_FACTORS,
            require_labels=require_labels,
            require_geometry=policy != "keep",
        )
    grids = inspect_mosaic(layout.mosaic) if layout.mosaic is not None else MosaicGrids(None, None)
    images = {"mosaic_image": read_image(grids.image, raster=raster)} if grids.image is not None else {}

    if isinstance(layout, RnaRegion):
        result = _read_region(layout, selected, grids, images, policy=policy, raster=raster)
        version = layout.format_version
    else:
        result = SpatialData(images=images)
        version = None

    if grids.assumed_um_axes:
        result.attrs["pyxa"] = {"assumed_micrometre_axes": list(grids.assumed_um_axes)}

    set_reader_provenance(result.attrs, reader="pyxa", format_version=version)
    return result


def _level(value: int | None, name: str, product: Element, selected: frozenset[Element]) -> int | None:
    """Resolve the native level only for a selected raster."""
    if value is None:
        return 0 if product in selected else None
    if isinstance(value, bool) or not isinstance(value, int):
        msg = f"pyxa: {name} must be an integer."
        raise TypeError(msg)
    if value < 0 or product not in selected:
        msg = f"pyxa: {name} must be nonnegative and requires {product}."
        raise ValueError(msg)
    return value


def _read_region(  # noqa: PLR0913 - resolved artifacts, inspected grids and product options.
    layout: RnaRegion,
    selected: frozenset[Element],
    grids: MosaicGrids,
    images: dict[str, DataArray | DataTree],
    *,
    policy: InvalidGeometryPolicy,
    raster: RasterOptions,
) -> SpatialData:
    """Keep the complete cell population for centroid links, event owners and label ranks.

    Counts and metadata may differ in order. Resolve cell identity before
    building any shape, then use the same metadata row positions for
    segmentation and label ranks. Only segmentation products consume
    the geometry exclusions. The table still links to every centroid.
    """
    points: dict[str, dd.DataFrame] = {}
    tables: dict[str, AnnData] = {}
    shapes: dict[str, gpd.GeoDataFrame] = {}
    labels: dict[str, DataArray | DataTree] = {}

    grid = grids.labels
    factors = None if grid is None else raster.pyramid_scale_factors(grid.shape, element="cell_labels")

    version = layout.format_version
    metadata_source = SourceIdentity("pyxa", "cell metadata", version)
    with reading(metadata_source, layout.metadata.path):
        metadata = read_metadata(layout.metadata)
    studio = None
    expression = None
    order = None
    features: tuple[str, ...] = ()
    source = layout.expression
    if source is not None:
        features = tuple(source.counts.schema.names[1:])
        with reading(SourceIdentity("pyxa", "count matrix", version), source.counts.path):
            expression, ids = read_counts(source.counts, expression=isinstance(source, FullCounts))
        with reading(metadata_source, layout.metadata.path):
            order = align_cells(metadata.index, ids)
        if isinstance(source, FullCounts) and source.studio is not None:
            with reading(SourceIdentity("pyxa", "Studio annotations", version), source.studio.path):
                studio = read_studio(source.studio, ids)
        if source.transcripts is not None:
            points["transcripts"] = read_transcripts(
                source.transcripts, counts=source.counts, cell_ids=metadata.index, version=version
            )

    ranks = None
    if layout.geometry is not None:
        with reading(metadata_source, layout.metadata.path):
            calibration = calibrate(metadata)
        builder = None
        if grid is not None and layout.mosaic is not None:
            with reading(metadata_source, layout.metadata.path):
                ranks = label_ranks(metadata.index)
                scale = calibration.zyx_scale()
            with reading(MOSAIC_CONTEXT, layout.mosaic.path):
                builder = label_candidates(grid, scale, ranks)

        with reading(SourceIdentity("pyxa", "segmentation geometries", version), layout.geometry):
            shapes, excluded = read_segmentation(
                layout.geometry,
                cell_ids=metadata.index,
                calibration=calibration,
                planes="cell_boundaries" in selected,
                footprints="cell_footprints" in selected,
                policy=policy,
                label_tiles=builder,
            )

        if builder is not None and grid is not None:
            labels["cell_labels"] = make_labels(
                builder, excluded, grid, scale_factors=factors, chunks=raster.label_chunks(volume=True)
            )

    if expression is not None:
        with reading(SourceIdentity("pyxa", "cell table", version), layout.metadata.path):
            tables["table"], points["cell_centroids"] = build_cells(
                expression, features, metadata, order=order, studio=studio, ranks=ranks
            )

    return SpatialData(tables=tables, points=points, shapes=shapes, images=images, labels=labels)
