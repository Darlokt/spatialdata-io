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
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from spatialdata import SpatialData

from spatialdata_io._raster_defaults import DEFAULT_SCALE_FACTORS
from spatialdata_io.experimental.pyxa._images import read_image
from spatialdata_io.experimental.pyxa._labels import read_segmentation
from spatialdata_io.experimental.pyxa._layout import discover_layout
from spatialdata_io.experimental.pyxa._metadata import MosaicGrids, inspect_mosaic
from spatialdata_io.experimental.pyxa._tables import read_cells
from spatialdata_io.experimental.pyxa._transcripts import read_transcripts
from spatialdata_io.experimental.pyxa._transforms import calibrate
from spatialdata_io.readers._utils.geometry.policy import validate_invalid_geometry_policy
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.provenance import set_reader_provenance

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import geopandas as gpd
    from xarray import DataArray, DataTree


def pyxa(  # noqa: PLR0913 - explicit choices select independent source products.
    path: str | Path,
    *,
    include_transcripts: bool = False,
    include_studio: bool = False,
    boundaries: Literal["none", "planes", "footprints", "both"] = "none",
    image_level: int | None = None,
    label_level: int | None = None,
    scale_factors: Sequence[int] | Literal["auto"] = DEFAULT_SCALE_FACTORS,
    chunks: int | tuple[int, int, int] | tuple[int, int, int, int] | None = None,
    mosaic_path: str | Path | None = None,
    invalid_geometries: Literal["keep", "drop", "raise"] = "keep",
    path_policy: Literal["strict", "relaxed"] = "strict",
) -> SpatialData:
    """Read RNA counts and 3D cell centroids from one versioned Stellaromics Pyxa export.

    Parameters
    ----------
    path
        Flat export directory or an instrument region with tables under
        ``ag_output/`` and a mosaic under ``Region/mosaic/``. Both require matching
        ``cell_by_gene_v<N>.csv`` and ``cell_metadata_v<N>.csv`` files.
    include_transcripts
        Include every assigned and unassigned record from ``cell_assigned_gene_v<N>.csv``.
    include_studio
        Join ``Cluster`` and 3D ``X_umap`` from the subset in ``pyxa_studio_v<N>.csv``.
    boundaries
        Read slices, whole-cell XY footprint unions, or both from
        ``segmentation_geometries_v<N>.parquet``. By default omit geometry.
    image_level
        Zero-based stored level of the TCZYX unsigned integer mosaic, finest first.
        The default omits the image. Each level carries its own physical origin and spacing.
    label_level
        Sample native cell outlines on this zero-based mosaic grid (0 is finest)
        and return one lazy label volume. Select independently of ``image_level``.
        The default omits cell labels.
    scale_factors
        Generate coarser scales with the SpatialData models. Each integer
        factor applies to Z, Y and X relative to the preceding scale.
        Explicit factors require an image or label level and must leave every
        spatial axis nonempty.
        The default ``"auto"`` sizes the pyramid from the output chunks.
    chunks
        Output chunk size at every scale. Use one size for all axes, three
        ``(c, y, x)`` sizes with a default depth of eight, or four ``(c, z, y, x)``
        sizes. ``None`` uses ``(1, 8, 256, 256)``. Labels use the same spatial
        sizes as images.
    mosaic_path
        Directory or stored-member ZIP override for either selected level. Relative
        paths resolve against the input root. Absolute paths can be elsewhere.
    invalid_geometries
        Keep native polygons, drop every plane of a cell with invalid geometry,
        or raise. A requested footprint must have a usable polygonal union.
        Labels require valid source polygons. Choose ``"drop"`` to exclude an
        affected cell from all segmentation products, even if its invalid plane
        lies outside the selected grid. The cell keeps its centroid and counts,
        and its label ID when labels are requested.
    path_policy
        Strict discovery requires dataset artifacts to resolve within the root.
        Relaxed discovery also accepts symlinked artifacts stored elsewhere.

    Returns
    -------
    SpatialData
        The two required elements describe the same cells.

        * ``points["cell_centroids"]`` contains one XYZ point in global
          micrometres per metadata row, indexed by literal cell ID.
        * ``tables["table"]`` holds a canonical CSR sparse array with count-file
          row order and feature-header order, including zero-count cells and
          controls. Counts use float32 through 2²⁴ and float64 through 2⁵³.
          Its categorical ``region`` names the centroid points and ``cell_id``
          identifies the instance. ``obsm["spatial"]`` is float64 XY in
          micrometres and ``obs["Z_um"]`` retains the physical depth.

        ``points["transcripts"]`` preserves file order, the complete categorical
        ``Gene`` panel and each record's ``cell_id``, including coincident
        records assigned to different cells.
        ``shapes["cell_boundaries_z"]`` retains one native XY (multi)polygon
        per source cell and plane. ``shapes["cell_footprints"]`` projects a
        whole cell through depth. Their coordinate system is ``global`` when
        paired centroids verify both XY scales, otherwise ``segmentation_pixels``.
        A verified Z scale adds plane centres in ``Z_um``.

        ``images["mosaic_image"]`` is a CZYX volume in native unsigned dtype
        with the source channel names and the selected level's
        registration in global micrometres. ``labels["cell_labels"]`` is uint32
        ZYX on the selected native grid. Positive labels identify cells via
        ``obs["label_id"]``, their one-based ranks in lexicographic cell ID order.
        Each voxel centre samples its half-open native Z slab. Coverage includes
        the outer and hole boundaries and the interior of each polygon component.
        The highest label ID wins where multiple cells cover a centre. Zero means
        no eligible cell covers the centre. The table retains every cell.
        When coarser levels are generated, the raster is a multiscale tree with the selected
        native grid at ``scale0`` and lazily generated coarser scales.
        Result attributes record the reader, package version and
        the numeric revision suffix of the selected RNA artifacts.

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

    Notes
    -----
    Cell metadata, expression and requested shapes are eager. Image pixels
    and transcript records remain path-backed and are read on compute. Keep
    those original sources available for the lifetime of the lazy elements.
    A label request scans the segmentation once and retains candidate geometry
    in memory at source precision. Shapes requested in the same call share the
    scan. Label tasks sample chunks of up to ``(8, 256, 256)`` using the in-memory
    geometry. Input files are read-only. Use the vendor transcript assignments
    for per-cell RNA counts.

    Examples
    --------
    Read cell expression and the slice polygons together with a coarser native
    image level. Select one source plane for an XY overlay.

    >>> from spatialdata_io.experimental import pyxa
    >>> region = pyxa("region", boundaries="planes", image_level=1)
    >>> planes = region.shapes["cell_boundaries_z"]
    >>> slice_52 = planes.loc[planes["ZIndex"] == 52]
    """
    raster = make_raster_options(scale_factors, chunks, allow_volume=True)
    if raster.scale_factors not in (DEFAULT_SCALE_FACTORS, ()) and image_level is None and label_level is None:
        message = "scale_factors require image_level or label_level."
        raise ValueError(message)
    policy = validate_invalid_geometry_policy(invalid_geometries)

    layout = discover_layout(
        path,
        include_transcripts=include_transcripts,
        include_studio=include_studio,
        boundaries=boundaries,
        image_level=image_level,
        label_level=label_level,
        mosaic_path=mosaic_path,
        path_policy=path_policy,
    )
    grids = inspect_mosaic(layout.mosaic) if layout.mosaic is not None else MosaicGrids(None, None)
    images = {"mosaic_image": read_image(grids.image, raster=raster)} if grids.image is not None else {}
    label_factors = (
        None if grids.labels is None else raster.pyramid_scale_factors(grids.labels.shape, element="cell_labels")
    )

    cells = read_cells(layout.counts, layout.metadata, layout.studio, with_label_ids=grids.labels is not None)
    points = {"cell_centroids": cells.centroids}
    if layout.transcripts is not None:
        points["transcripts"] = read_transcripts(
            layout.transcripts, features=cells.features, cell_ids=cells.instance_ids
        )

    # Native segmentation calibration comes from the centroids. Mosaic grids
    # carry independent registration from their NGFF metadata.
    shapes: dict[str, gpd.GeoDataFrame] = {}
    labels: dict[str, DataArray | DataTree] = {}
    if layout.geometry is not None:
        calibration = calibrate(cells.metadata, layout.metadata.path, context=layout.metadata.context)
        shapes, labels = read_segmentation(
            layout.geometry,
            cell_ids=cells.instance_ids,
            grid=grids.labels,
            calibration=calibration,
            boundaries=boundaries,
            policy=policy,
            scale_factors=label_factors,
            chunks=raster.label_chunks(volume=True),
        )

    result = SpatialData(
        tables={"table": cells.table},
        points=points,
        shapes=shapes,
        images=images,
        labels=labels,
    )
    set_reader_provenance(result.attrs, reader="pyxa", format_version=layout.format_version)
    return result
