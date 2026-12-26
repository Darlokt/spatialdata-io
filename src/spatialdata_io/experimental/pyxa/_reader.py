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

import pandas as pd
from spatialdata import SpatialData

from spatialdata_io._raster_defaults import DEFAULT_SCALE_FACTORS
from spatialdata_io.experimental.pyxa import _tables
from spatialdata_io.experimental.pyxa._counts import read_counts
from spatialdata_io.experimental.pyxa._geometry import read_segmentation
from spatialdata_io.experimental.pyxa._images import read_image
from spatialdata_io.experimental.pyxa._labels import label_candidates, make_labels
from spatialdata_io.experimental.pyxa._layout import (
    MOSAIC_CONTEXT,
    SEGMENTATION,
    Element,
    FullCounts,
    RnaRegion,
    discover_layout,
)
from spatialdata_io.experimental.pyxa._metadata import MosaicGrids, inspect_mosaic
from spatialdata_io.experimental.pyxa._transcripts import read_transcripts
from spatialdata_io.experimental.pyxa._transforms import calibrate
from spatialdata_io.readers._utils.elements import select_elements
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers._utils.geometry.policy import validate_invalid_geometry_policy
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.provenance import set_reader_provenance

if TYPE_CHECKING:
    from collections.abc import Sequence

    import dask.dataframe as dd
    import numpy as np
    from anndata import AnnData
    from numpy.typing import NDArray

    from spatialdata_io.experimental.pyxa._layout import ImageOnly
    from spatialdata_io.readers._utils.geometry.policy import InvalidGeometryPolicy
    from spatialdata_io.readers._utils.image.options import RasterOptions


def _validate_options(
    selection: frozenset[Element] | Literal["all"],
    *,
    analysis: bool,
    mosaic_source: str | Path | None,
    image_level: int | None,
    label_level: int | None,
) -> None:
    """Check caller types and native level numbers before inspecting the export."""
    if not isinstance(analysis, bool):
        msg = "pyxa: analysis must be a boolean."
        raise TypeError(msg)
    if analysis and selection != "all" and "cells" not in selection:
        msg = "pyxa: analysis requires cells."
        raise ValueError(msg)
    if mosaic_source is not None and not isinstance(mosaic_source, str | Path):
        msg = "pyxa: mosaic_source must be a filesystem path."
        raise TypeError(msg)

    for name, level in (("image_level", image_level), ("label_level", label_level)):
        if level is None:
            continue
        if isinstance(level, bool) or not isinstance(level, int):
            msg = f"pyxa: {name} must be an integer."
            raise TypeError(msg)
        if level < 0:
            msg = f"pyxa: {name} must be nonnegative."
            raise ValueError(msg)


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

        ``attrs["spatialdata_io"]`` records the reader and package version.
        Selecting RNA or segmentation files adds their revision suffix as
        ``format_version``, including when requesting labels alone.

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
        micrometre convention. The affected axes are listed in
        ``attrs["spatialdata_io"]["dataset"]["assumed_micrometre_axes"]``.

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
    selection = select_elements(elements, get_args(Element)) or frozenset[Element]({"cells"})
    policy = validate_invalid_geometry_policy(invalid_geometries)
    _validate_options(
        selection, analysis=analysis, mosaic_source=mosaic_source, image_level=image_level, label_level=label_level
    )
    raster = make_raster_options(scale_factors, chunks, allow_volume=True)

    def check_products(*, image: bool, labels: bool, segmentation: bool) -> None:
        """Check explicit choices before I/O, or the available products after discovery."""
        if image_level is not None and not image:
            msg = "pyxa: image_level requires mosaic_image."
            raise ValueError(msg)
        if label_level is not None and not labels:
            msg = "pyxa: label_level requires cell_labels with segmentation and a mosaic grid."
            raise ValueError(msg)
        if policy != "keep" and not segmentation:
            msg = "pyxa: invalid_geometries requires a segmentation product."
            raise ValueError(msg)
        if not (image or labels) and (
            mosaic_source is not None or chunks is not None or raster.scale_factors != DEFAULT_SCALE_FACTORS
        ):
            msg = "pyxa: mosaic_source, chunks and explicit scale_factors require mosaic_image or cell_labels."
            raise ValueError(msg)

    if selection != "all":
        check_products(
            image="mosaic_image" in selection,
            labels="cell_labels" in selection,
            segmentation=bool(selection & SEGMENTATION),
        )

    layout = discover_layout(
        path,
        elements=selection,
        analysis=analysis,
        mosaic_source=mosaic_source,
        image_level=image_level,
        label_level=label_level,
        path_policy=path_policy,
    )
    if selection == "all":
        check_products(
            image=layout.mosaic is not None,
            labels=layout.mosaic is not None and layout.mosaic.label_level is not None,
            segmentation=isinstance(layout, RnaRegion) and layout.geometry is not None,
        )
    return _read_products(layout, policy=policy, raster=raster)


def _read_products(
    layout: ImageOnly | RnaRegion, *, policy: InvalidGeometryPolicy, raster: RasterOptions
) -> SpatialData:
    """Validate raster extents first and share one metadata population across all RNA products."""
    grids = inspect_mosaic(layout.mosaic) if layout.mosaic is not None else MosaicGrids(None, None)
    images = {"mosaic_image": read_image(grids.image, raster=raster)} if grids.image is not None else {}
    grid = grids.labels
    factors = None if grid is None else raster.pyramid_scale_factors(grid.shape, element="cell_labels")

    shapes = None
    labels = {}
    version = tables = points = None
    if isinstance(layout, RnaRegion):
        version = layout.format_version
        metadata_source = SourceIdentity("pyxa", "cell metadata", version)
        with reading(metadata_source, layout.metadata.path):
            metadata = _tables.read_metadata(layout.metadata)
            ranks = _tables.label_ranks(metadata.index) if grid is not None else None

        tables, points = _read_expression(layout, metadata, ranks)

        if (geometry := layout.geometry) is not None:
            with reading(metadata_source, layout.metadata.path):
                calibration = calibrate(metadata)
            builder = None
            if grid is not None and ranks is not None and layout.mosaic is not None:
                with reading(metadata_source, layout.metadata.path):
                    scale = calibration.zyx_scale()
                with reading(MOSAIC_CONTEXT, layout.mosaic.path):
                    builder = label_candidates(grid, scale, ranks)

            with reading(SourceIdentity("pyxa", "segmentation geometries", version), geometry.path):
                shapes, excluded = read_segmentation(
                    geometry, cell_ids=metadata.index, calibration=calibration, policy=policy, label_tiles=builder
                )
            if builder is not None and grid is not None:
                labels["cell_labels"] = make_labels(
                    builder, excluded, grid, scale_factors=factors, chunks=raster.label_chunks(volume=True)
                )

    result = SpatialData(tables=tables, points=points, shapes=shapes, images=images, labels=labels)
    provenance = set_reader_provenance(result.attrs, reader="pyxa", format_version=version)
    if grids.assumed_um_axes:
        provenance["dataset"] = {"assumed_micrometre_axes": list(grids.assumed_um_axes)}
    return result


def _read_expression(
    layout: RnaRegion, metadata: pd.DataFrame, ranks: NDArray[np.uint32] | None
) -> tuple[dict[str, AnnData], dict[str, dd.DataFrame]]:
    """Check both count axes even when only transcripts need the population and panel."""
    points: dict[str, dd.DataFrame] = {}
    tables: dict[str, AnnData] = {}
    source = layout.expression
    if source is None:
        return tables, points

    version = layout.format_version
    count_source = SourceIdentity("pyxa", "count matrix", version)
    with reading(count_source, source.counts.path):
        expression, ids = read_counts(source.counts, expression=isinstance(source, FullCounts))
        features = pd.Index(source.counts.schema.names[1:])
        with reading(SourceIdentity("pyxa", "cell metadata", version), layout.metadata.path):
            order = _tables.align_cells(metadata.index, ids)

    studio = None
    if isinstance(source, FullCounts) and source.studio is not None:
        with reading(SourceIdentity("pyxa", "Studio annotations", version), source.studio.path):
            studio = _tables.read_studio(source.studio, ids)
    if source.transcripts is not None:
        try:
            points["transcripts"] = read_transcripts(
                source.transcripts, features=features, cell_ids=metadata.index, version=version
            )
        except ReaderFormatError as error:
            # Only the panel can fail eagerly. Transcript records are checked in their own tasks.
            add_source_note(error, count_source, source.counts.path)
            raise
    if expression is not None:
        with reading(SourceIdentity("pyxa", "cell table", version), layout.metadata.path):
            tables["table"], points[_tables.CENTROIDS] = _tables.build_cells(
                expression, features, metadata, order=order, studio=studio, ranks=ranks
            )
    return tables, points
