"""Assemble the selected Spatial Genomics seqFISH ROIs into one SpatialData object.

Each ROI has its own physical frame and transcript vocabulary. Geometry
drops apply to aligned polygons, circles and table rows. The source mask
and transcript assignments retain their original cell IDs.

References
----------
Example export, https://exampledata.scverse.org/spatialdata/raw_data/seqfish-2-test-dataset.zip
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, get_args

import numpy as np
from spatialdata import SpatialData
from spatialdata.models import ShapesModel

from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS
from spatialdata_io.readers._utils.elements import select_elements
from spatialdata_io.readers._utils.errors import SourceIdentity, reading
from spatialdata_io.readers._utils.geometry.policy import validate_invalid_geometry_policy
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.provenance import set_reader_provenance
from spatialdata_io.readers.seqfish._geometry import make_circles, read_boundaries, retained_rows
from spatialdata_io.readers.seqfish._layout import DEFAULT_ELEMENTS, Element, TableFiles, discover_layout
from spatialdata_io.readers.seqfish._rasters import inspect_dapi, inspect_labels, read_image, read_labels
from spatialdata_io.readers.seqfish._schemas import BOUNDARIES_CONTEXT, CELLS_CONTEXT
from spatialdata_io.readers.seqfish._tables import make_table, read_cells, read_counts
from spatialdata_io.readers.seqfish._transcripts import inspect_transcripts, read_transcripts

if TYPE_CHECKING:
    from pathlib import Path

    from anndata import AnnData
    from dask.dataframe import DataFrame
    from geopandas import GeoDataFrame
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.geometry.policy import InvalidGeometryPolicy
    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.metadata.json import JsonValue
    from spatialdata_io.readers.seqfish._layout import EventFiles, RoiLayout
    from spatialdata_io.readers.seqfish._tables import Counts


@dataclass(slots=True)
class _Elements:
    """Own the selected products as each independent ROI is read."""

    images: dict[str, DataArray | DataTree] = field(default_factory=dict)
    labels: dict[str, DataArray | DataTree] = field(default_factory=dict)
    points: dict[str, DataFrame] = field(default_factory=dict)
    shapes: dict[str, GeoDataFrame] = field(default_factory=dict)
    tables: dict[str, AnnData] = field(default_factory=dict)


def _selection[T: str](values: Sequence[T], name: str) -> tuple[T, ...]:
    """Require a nonempty sequence of distinct names in caller order."""
    if isinstance(values, str | bytes) or not isinstance(values, Sequence):
        message = f"{name} must be a sequence of strings."
        raise TypeError(message)
    items = tuple(values)
    if not all(isinstance(item, str) for item in items):
        message = f"{name} must contain only strings."
        raise TypeError(message)
    if not items or len(set(items)) != len(items):
        message = f"{name} must be nonempty and contain no duplicates."
        raise ValueError(message)
    return items


def _validate_options(
    elements: frozenset[Element],
    rois: tuple[str, ...] | None,
    table_target: str | None,
    policy: InvalidGeometryPolicy,
    options: RasterOptions,
) -> None:
    """Reject missing link targets and options that have no selected consumer."""
    if rois is not None and any(r in (".", "..") or any(c in r for c in "/\\\x00") for r in rois):
        message = "rois must be literal filename prefixes without paths or NUL."
        raise ValueError(message)

    if table_target is not None:
        if not isinstance(table_target, str):
            message = "table_target must be a string or None."
            raise TypeError(message)
        if table_target not in ("cell_labels", "cell_boundaries", "cell_circles"):
            message = "table_target must be cell_labels, cell_boundaries, cell_circles or None."
            raise ValueError(message)
        if "table" in elements and table_target not in elements:
            message = f"Select table_target {table_target!r} in elements or set table_target=None."
            raise ValueError(message)
        if "table" not in elements and table_target != "cell_labels":
            message = "A shape table_target requires the table element."
            raise ValueError(message)

    if policy != "keep" and "cell_boundaries" not in elements:
        message = "invalid_geometries requires cell_boundaries."
        raise ValueError(message)
    if not elements.intersection(("dapi_image", "cell_labels")) and (
        options.chunks != DEFAULT_CHUNKS or options.scale_factors != DEFAULT_SCALE_FACTORS
    ):
        message = "Non-default scale_factors or chunks require dapi_image or cell_labels."
        raise ValueError(message)


def seqfish(  # noqa: PLR0913 - Public reader choices are explicit.
    path: str | Path,
    *,
    elements: Sequence[Element] | Literal["all"] | None = None,
    rois: Sequence[str] | None = None,
    table_target: Literal["cell_labels", "cell_boundaries", "cell_circles"] | None = "cell_labels",
    invalid_geometries: Literal["keep", "drop", "raise"] = "keep",
    scale_factors: Sequence[int] | Literal["auto"] = DEFAULT_SCALE_FACTORS,
    chunks: int | tuple[int, int, int] = DEFAULT_CHUNKS,
    path_policy: Literal["strict", "relaxed"] = "strict",
) -> SpatialData:
    """Read independent regions of interest (ROIs) from a flat Spatial Genomics seqFISH export.

    This reader expects pixel-index polygons. Some GenePS exports with the
    same filenames already use micrometres for polygons. Reading those files
    here would apply calibration twice. Filenames cannot distinguish them.
    See the :doc:`seqFISH guide </readers/seqfish>` for calibration and
    table linkage options.

    Parameters
    ----------
    path
        Directory containing the selected ROIs. Filenames are case-sensitive.
        For example, a standalone table for ``Roi1`` requires
        ``Roi1_CellxGene.csv`` and ``Roi1_CellCoordinates.csv``.
    elements
        Pass ``"all"`` to discover products independently for each ROI.
        Coordinates supply circles even when counts are absent.
        By default require ``table``, ``dapi_image``, ``cell_labels``,
        ``transcripts`` and ``cell_boundaries``. An explicit selection
        replaces these defaults. All selected products must exist for every
        selected ROI. ``cell_circles`` is opt-in. Use a nonempty sequence
        of distinct names.
    rois
        Exact filename prefixes in reading order. By default infer prefixes
        from the primary files of selected elements and sort lexically.
        Either cell CSV identifies a table. A dependency alone does not
        identify a product.
    table_target
        Select ``cell_labels`` (default), ``cell_boundaries`` or
        ``cell_circles`` to link the table to that selected product.
        Pass ``None`` for an unlinked table. Without a table only the
        default or ``None`` is accepted.
    invalid_geometries
        Keep invalid topology, raise, or drop the polygon and corresponding
        circle and table row after reconciling all original IDs. Labels and
        transcript assignments stay intact. Non-default policies require
        boundaries. At least one polygon must survive.
    scale_factors
        Generated pyramid factors of at least two, empty for native only.
        ``"auto"`` uses output chunks. Pyramids require labels of at most
        32 bits. Non-default raster options require a raster output.
    chunks
        Scalar or ``(c, y, x)`` sizes. Labels use the spatial sizes.
    path_policy
        ``"strict"`` confines links to the dataset root. ``"relaxed"``
        permits externally staged link targets.

    Returns
    -------
    spatialdata.SpatialData
        Each key is ``<element>_<repaired ROI prefix>``, even for one ROI.

        - ``table`` uses both cell CSVs. The eager CSR array follows count
          row and feature header order, with exact float32 through 2**24
          and float64 through 2**53. Positional observation names retain
          gaps after drops. Observations always hold area (µm²) and uint64
          ``instance_id``. A linked table also has categorical ``region``.
          ``obsm["spatial"]`` holds float64 XY centroids in µm.
        - ``dapi_image`` is lazy CYX in the source dtype with OME channel
          names or IDs. ``cell_labels`` is lazy integer YX on the DAPI
          grid. Each declared mask spacing must agree with DAPI.
        - ``transcripts`` projects TranscriptList as lazy XY points in µm.
          Categorical ``name`` follows the CellxGene header. Optional
          uint64 ``cell`` (zero unassigned) requires the count IDs.
          Optional ``z_raw`` is an uncalibrated uint64 plane index.
        - ``cell_boundaries`` retains GeoJSON polygons and nullable scalar
          annotations. ``cell_circles`` uses CellCoordinates centroids and
          radius ``sqrt(area / pi)``. Each retained circle requires positive
          area. Shapes are indexed by positive cell ID
          in table order, otherwise coordinate order for circles and shared
          boundaries, otherwise source boundary order.

        ``attrs["spatialdata_io"]["dataset"]["source"]["rois"]`` records
        each prefix, discriminator, frame and, for points, the ordered
        feature vocabulary. There is no reliable export version.

    Raises
    ------
    TypeError, ValueError
        Invalid choices or malformed sources. Format errors identify the
        artifact. Transcript row errors surface on computation or write.
    FileNotFoundError, NotADirectoryError, IsADirectoryError
        A required path is missing or of the wrong kind.

    Warns
    -----
    UserWarning
        An ROI prefix needs repair to form a storage key.

    Notes
    -----
    One ROI uses ``global`` in µm. Multiple ROIs use independent
    ``roi_<discriminator>`` frames. Raster XY shifts by -0.5 before
    scaling by the DAPI OME physical sizes. Boundary vertices scale
    directly. Physical centroids and events use identity. Only top-left
    TIFF orientation is supported.

    Counts require a blank or ``label`` ID header and one feature per
    remaining column. Each count record must fit a 1 MiB source block.
    Tables and shapes are eager. Keep files available until lazy data are
    computed or written. A crop can decode a whole output chunk. Label
    IDs are checked for dtype capacity without scanning pixels.

    References
    ----------
    Spatial Genomics, https://spatialgenomics.com/data/
    Example export, https://exampledata.scverse.org/spatialdata/raw_data/seqfish-2-test-dataset.zip

    Examples
    --------
    Read counts for one ROI without linking the table to a spatial element.

    >>> from spatialdata_io import seqfish
    >>> counts = seqfish("dataset", elements=("table",), rois=("Roi1",), table_target=None)
    >>> list(counts.tables)
    ['table_Roi1']
    >>> counts.attrs["spatialdata_io"]["dataset"]["source"]["rois"]
    [{'prefix': 'Roi1', 'discriminator': 'Roi1', 'frame': 'global'}]

    Include the cell circles and link the table to them.

    >>> cells = seqfish("dataset", elements=("table", "cell_circles"), rois=("Roi1",), table_target="cell_circles")
    >>> list(cells.shapes)
    ['cell_circles_Roi1']
    """
    selection = select_elements(elements, get_args(Element))
    selected = frozenset(DEFAULT_ELEMENTS) if selection is None else selection
    prefixes = None if rois is None else _selection(rois, "rois")
    policy = validate_invalid_geometry_policy(invalid_geometries)
    options = make_raster_options(scale_factors=scale_factors, chunks=chunks)
    _validate_options(
        frozenset(get_args(Element)) if selected == "all" else selected, prefixes, table_target, policy, options
    )

    layout = discover_layout(path, selected, rois=prefixes, path_policy=path_policy)
    if selected == "all":
        available = frozenset(kind for roi in layout.rois for kind in roi.elements)
        _validate_options(available, prefixes, table_target, policy, options)
        for roi in layout.rois:
            if "table" in roi.elements and table_target is not None and table_target not in roi.elements:
                message = (
                    f"ROI {roi.prefix!r} has no table target {table_target!r}. Choose an available target or None."
                )
                raise ValueError(message)

    output = _Elements()
    records: list[JsonValue] = []
    for roi in layout.rois:
        features = _read_roi(roi, output, options, policy=policy, table_target=table_target)
        record: dict[str, JsonValue] = {
            "prefix": roi.prefix,
            "discriminator": roi.discriminator,
            "frame": roi.frame,
        }
        if features is not None:
            record["features"] = list(features)
        records.append(record)

    result = SpatialData(
        images=output.images, labels=output.labels, shapes=output.shapes, points=output.points, tables=output.tables
    )
    provenance = set_reader_provenance(result.attrs, reader="seqfish")
    provenance["dataset"] = {"source": {"rois": records}}
    return result


def _read_roi(
    roi: RoiLayout,
    output: _Elements,
    options: RasterOptions,
    *,
    policy: InvalidGeometryPolicy,
    table_target: Literal["cell_labels", "cell_boundaries", "cell_circles"] | None,
) -> tuple[str, ...] | None:
    """Reconcile complete populations before selecting rows or linking a table.

    Add one acquisition to ``output`` and return the feature vocabulary
    when transcripts are requested. Use original IDs for event ownership
    and label capacity. Only the aligned table, circles and polygons share
    the geometry filter.
    """
    files = roi.expression
    pixels = roi.pixels
    grid = None
    labels = None
    if pixels is not None:
        grid = inspect_dapi(pixels.dapi)
        labels = inspect_labels(pixels.labels, grid) if pixels.labels is not None else None
        if "dapi_image" in roi.elements:
            output.images[roi.key("dapi_image")] = read_image(grid, frame=roi.frame, options=options)

    counts = _read_expression(roi, files, output) if files is not None else None
    original_ids = counts.ids if counts is not None else None
    cell_path = files.cells if isinstance(files, TableFiles) else roi.standalone_cells
    cells = None
    if cell_path is not None:
        cells = read_cells(cell_path, ids=original_ids, align=isinstance(files, TableFiles))
        original_ids = cells.index

    keep = None
    if grid is not None and pixels is not None and pixels.boundaries is not None:
        shapes = read_boundaries(
            pixels.boundaries, instance_ids=original_ids, scale=grid.scale, align=cells is not None
        )
        original_ids = shapes.index
        with reading(BOUNDARIES_CONTEXT, pixels.boundaries):
            keep = retained_rows(shapes, policy)
        shapes = shapes if keep is None else shapes.loc[keep]
        output.shapes[roi.key("cell_boundaries")] = ShapesModel.parse(shapes, transformations={roi.frame: grid.scale})

    if grid is not None and labels is not None:
        output.labels[roi.key("cell_labels")] = read_labels(
            labels,
            scale=grid.scale,
            frame=roi.frame,
            options=options,
            max_instance_id=int(original_ids.max()) if original_ids is not None and len(original_ids) else 0,
        )

    if cells is not None and cell_path is not None:
        cells = cells if keep is None else cells.loc[keep]
        xy = cells[["center_x", "center_y"]].to_numpy(dtype=np.float64)
        if "cell_circles" in roi.elements:
            with reading(CELLS_CONTEXT, cell_path):
                output.shapes[roi.key("cell_circles")] = make_circles(cells, xy, frame=roi.frame)

        if isinstance(files, TableFiles) and counts is not None:
            region = roi.key(table_target) if table_target is not None else None
            target = output.shapes[region].index if region is not None and region in output.shapes else None
            with reading(SourceIdentity("seqfish", "table"), files.counts):
                output.tables[roi.key("table")] = make_table(
                    counts, cells, xy, frame=roi.frame, keep=keep, region=region, target=target
                )

    return counts.features if counts is not None and "transcripts" in roi.elements else None


def _read_expression(roi: RoiLayout, files: TableFiles | EventFiles, output: _Elements) -> Counts:
    """Read the full matrix for tables, otherwise only features and any required owner IDs.

    A transcript file with a ``cell`` column requires the complete ID
    projection even when every event happens to be unassigned. The header
    alone supplies the ordered feature vocabulary in the other case.
    """
    events = inspect_transcripts(files.events) if files.events is not None else None
    if isinstance(files, TableFiles):
        counts = read_counts(files.counts, "matrix")
    elif events is not None and "cell" in events.schema.names:
        counts = read_counts(files.counts, "ids")
    else:
        counts = read_counts(files.counts, "features")

    if events is not None:
        output.points[roi.key("transcripts")] = read_transcripts(
            events, features=counts.features, ids=counts.ids, counts=files.counts, frame=roi.frame
        )
    return counts
