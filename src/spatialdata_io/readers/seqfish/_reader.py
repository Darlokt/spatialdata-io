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
    from collections.abc import Iterable
    from pathlib import Path

    from dask.dataframe import DataFrame

    from spatialdata_io.readers._utils.geometry.policy import InvalidGeometryPolicy
    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.metadata.json import JsonValue
    from spatialdata_io.readers.seqfish._layout import EventFiles, RoiLayout
    from spatialdata_io.readers.seqfish._tables import Counts


def _roi_prefixes(rois: Sequence[str] | None) -> tuple[str, ...] | None:
    """Preserve caller order and the valid empty filename prefix."""
    if rois is None:
        return None
    if isinstance(rois, str | bytes) or not isinstance(rois, Sequence):
        message = "rois must be a sequence of strings."
        raise TypeError(message)
    prefixes = tuple(rois)
    if not all(isinstance(prefix, str) for prefix in prefixes):
        message = "rois must contain only strings."
        raise TypeError(message)
    if not prefixes or len(set(prefixes)) != len(prefixes):
        message = "rois must be nonempty and contain no duplicates."
        raise ValueError(message)
    if any(prefix in (".", "..") or any(c in prefix for c in "/\\\x00") for prefix in prefixes):
        message = "rois must be literal filename prefixes without paths or NUL."
        raise ValueError(message)
    return prefixes


def _require_products(
    selections: Iterable[tuple[str | None, frozenset[Element]]],
    table_target: str | None,
    policy: InvalidGeometryPolicy,
    options: RasterOptions,
) -> None:
    """Require each table's own target and at least one consumer per non-default option."""
    elements: set[Element] = set()
    for prefix, selected in selections:
        if "table" in selected and table_target is not None and table_target not in selected:
            source = "Selection" if prefix is None else f"ROI {prefix!r}"
            message = f"{source} has no table target {table_target!r}. Include it or set table_target=None."
            raise ValueError(message)
        elements.update(selected)

    if "table" not in elements and table_target not in (None, "cell_labels"):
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
    selected = select_elements(elements, get_args(Element)) or frozenset(DEFAULT_ELEMENTS)
    prefixes = _roi_prefixes(rois)
    policy = validate_invalid_geometry_policy(invalid_geometries)
    options = make_raster_options(scale_factors=scale_factors, chunks=chunks)
    if table_target is not None and not isinstance(table_target, str):
        message = "table_target must be a string or None."
        raise TypeError(message)
    if table_target not in (None, "cell_labels", "cell_boundaries", "cell_circles"):
        message = f"Invalid table_target {table_target!r}."
        raise ValueError(message)

    if selected != "all":
        _require_products([(None, selected)], table_target, policy, options)
    layout = discover_layout(path, selected, rois=prefixes, path_policy=path_policy)
    if selected == "all":
        _require_products(((roi.prefix, roi.elements) for roi in layout.rois), table_target, policy, options)

    result = SpatialData()
    records: list[JsonValue] = [
        _read_roi(roi, result, options, policy=policy, table_target=table_target) for roi in layout.rois
    ]
    provenance = set_reader_provenance(result.attrs, reader="seqfish")
    provenance["dataset"] = {"source": {"rois": records}}
    return result


def _read_roi(
    roi: RoiLayout,
    output: SpatialData,
    options: RasterOptions,
    *,
    policy: InvalidGeometryPolicy,
    table_target: Literal["cell_labels", "cell_boundaries", "cell_circles"] | None,
) -> dict[str, JsonValue]:
    """Build one ROI and describe its frame and original transcript vocabulary."""
    record: dict[str, JsonValue] = {"prefix": roi.prefix, "discriminator": roi.discriminator, "frame": roi.frame}
    files = roi.expression
    pixels = roi.pixels
    grid = None
    labels = None
    if pixels is not None:
        grid = inspect_dapi(pixels.dapi)
        labels = inspect_labels(pixels.labels, grid) if pixels.labels is not None else None
        if "dapi_image" in roi.elements:
            output.images[roi.key("dapi_image")] = read_image(grid, frame=roi.frame, options=options)

    counts, points = _read_expression(files, roi.frame)
    if points is not None and counts is not None:
        output.points[roi.key("transcripts")] = points
        record["features"] = list(counts.features)

    original_ids = counts.ids if counts is not None else None
    # Count IDs alone constrain membership. Only a table requires count-row order.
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

    if cells is None or cell_path is None:
        return record

    cells = cells if keep is None else cells.loc[keep]
    xy = cells[["center_x", "center_y"]].to_numpy(dtype=np.float64)
    if "cell_circles" in roi.elements:
        with reading(CELLS_CONTEXT, cell_path):
            output.shapes[roi.key("cell_circles")] = make_circles(cells, xy, frame=roi.frame)

    if isinstance(files, TableFiles) and counts is not None:
        region = roi.key(table_target) if table_target is not None else None
        target = output.shapes[region].index if region is not None and table_target != "cell_labels" else None
        with reading(SourceIdentity("seqfish", "table"), files.counts):
            table = make_table(counts, cells, xy, frame=roi.frame, keep=keep, region=region, target=target)
            output.validate_table_in_spatialdata(table)
            output.tables[roi.key("table")] = table
    return record


def _read_expression(files: TableFiles | EventFiles | None, frame: str) -> tuple[Counts | None, DataFrame | None]:
    """Share one count projection between the table and any lazy transcript partitions."""
    if files is None:
        return None, None
    events = inspect_transcripts(files.events) if files.events is not None else None
    if isinstance(files, TableFiles):
        counts = read_counts(files.counts, "matrix")
    elif events is not None and "cell" in events.schema.names:
        counts = read_counts(files.counts, "ids")
    else:
        counts = read_counts(files.counts, "features")

    if events is None:
        return counts, None
    return counts, read_transcripts(events, features=counts.features, ids=counts.ids, counts=files.counts, frame=frame)
