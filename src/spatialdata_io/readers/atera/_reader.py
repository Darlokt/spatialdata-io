"""Assemble one native Atera ROI with final linkage to the selected cell population.

The cells archive supplies the identities shared by segmentation and
expression. A mask-linked table addresses one-based label ordinals. A
boundary-linked table addresses the packed cell IDs retained by the geometry
policy. Link the finished table after both populations are known. Optional
cell and box queries select native CSR rows while retaining full-store mask
ordinals. Post-run stains use the full-resolution DAPI registration
independently of the chosen morphology level. Raster pixels and transcript
rows stay path-backed.

References
----------
- `10x Genomics, Atera output bundle
  <https://www.10xgenomics.com/support/software/atera-onboard-analysis/latest/analysis/output-understanding-outputs>`_
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from contextlib import nullcontext
from typing import TYPE_CHECKING, Literal, get_args

from spatialdata import SpatialData

from spatialdata_io._raster_defaults import DEFAULT_SCALE_FACTORS
from spatialdata_io.readers._utils.elements import select_elements
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note
from spatialdata_io.readers._utils.geometry.policy import validate_invalid_geometry_policy
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.image.tiff.selection import validate_tiff_index
from spatialdata_io.readers._utils.provenance import set_reader_provenance
from spatialdata_io.readers.atera._cells import read_cells
from spatialdata_io.readers.atera._counts import open_counts
from spatialdata_io.readers.atera._images import build_images
from spatialdata_io.readers.atera._layout import (
    BOUNDARIES,
    DEFAULT_ELEMENTS,
    RASTERS,
    Element,
    GriddedCellSelection,
    TableQuery,
    TableTarget,
    discover_layout,
)
from spatialdata_io.readers.atera._tables import read_table
from spatialdata_io.readers.atera._transcripts import read_transcripts

if TYPE_CHECKING:
    from pathlib import Path

    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers.atera._cells import Cells
    from spatialdata_io.readers.atera._layout import AteraLayout

_BBOX_SIZE = 4


def _bbox(
    value: tuple[float, float, float, float] | None,
    option: str,
) -> tuple[float, float, float, float] | None:
    """Normalize a finite, positive-area XY window while preserving an omitted query."""
    if value is None:
        return None
    if not isinstance(value, tuple) or len(value) != _BBOX_SIZE or any(type(v) not in (int, float) for v in value):
        message = f"{option} requires four numbers (xmin, ymin, xmax, ymax)."
        raise TypeError(message)
    try:
        xmin, ymin, xmax, ymax = map(float, value)
    except OverflowError as error:
        message = f"{option} coordinates must be finite."
        raise ValueError(message) from error
    if not all(map(math.isfinite, (xmin, ymin, xmax, ymax))) or xmin >= xmax or ymin >= ymax:
        message = f"{option} must have finite coordinates and positive width and height."
        raise ValueError(message)
    return xmin, ymin, xmax, ymax


def _cell_ids(values: Sequence[int] | None) -> tuple[int, ...] | None:
    """Require distinct packed int64 cell IDs and reject the unassigned sentinel."""
    if values is None:
        return None
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        message = "table_cell_ids requires a sequence of packed integer cell IDs."
        raise TypeError(message)
    ids = tuple(values)
    if any(type(v) is not int for v in ids):
        message = "table_cell_ids requires integers."
        raise TypeError(message)
    if not ids or any(v == -1 or not -(2**63) <= v < 2**63 for v in ids) or len(set(ids)) != len(ids):
        message = "table_cell_ids requires distinct packed int64 cell IDs and excludes the unassigned sentinel -1."
        raise ValueError(message)
    return ids


def _names(values: Sequence[str] | None, option: str) -> tuple[str, ...] | None:
    """Keep distinct nonempty names in caller order with their original spelling."""
    if values is None:
        return None
    if (
        isinstance(values, (str, bytes))
        or not isinstance(values, Sequence)
        or not all(isinstance(v, str) for v in values)
    ):
        message = f"{option} requires a sequence of names."
        raise TypeError(message)
    names = tuple(values)
    if not names or any(not value.strip() for value in names) or len(set(names)) != len(names):
        message = f"{option} requires distinct nonempty names."
        raise ValueError(message)
    return names


def _cell_boundary_grid(
    level: int | None, bbox: tuple[float, float, float, float] | None, *, include: bool
) -> GriddedCellSelection | None:
    """Validate the native detail level and its optional box window for enabled cell outlines."""
    if level is None:
        if bbox is not None:
            message = "cell_boundary_bbox requires a cell_boundary_level."
            raise ValueError(message)
        return None
    if not include:
        message = "cell_boundary_level requires cell_boundaries."
        raise ValueError(message)
    if type(level) is not int:
        message = "cell_boundary_level requires an integer."
        raise TypeError(message)
    if level < 0:
        message = "cell_boundary_level must be nonnegative."
        raise ValueError(message)
    return GriddedCellSelection(level, _bbox(bbox, "cell_boundary_bbox"))


def _table_query(  # noqa: PLR0913
    selected: frozenset[Element],
    *,
    target: TableTarget | None,
    table_cell_ids: Sequence[int] | None,
    table_bbox: tuple[float, float, float, float] | None,
    feature_types: Sequence[str] | Literal["all"] | None,
    feature_ids: Sequence[str] | None,
) -> TableQuery | None:
    """Resolve table linkage and allow at most one row filter and one feature filter.

    Without a table, accept only the untouched defaults and return
    ``None``. An explicit table target must also be selected. Keep
    feature IDs separate from feature types because only some selections
    can use the column-oriented matrix.
    """
    if target is not None and not isinstance(target, str):
        message = "table_target requires a target name or None."
        raise TypeError(message)
    if target not in (None, "cell_labels", "cell_boundaries"):
        message = "table_target must be 'cell_labels', 'cell_boundaries' or None."
        raise ValueError(message)

    if "table" not in selected:
        if target != "cell_labels" or any(
            v is not None for v in (table_cell_ids, table_bbox, feature_types, feature_ids)
        ):
            message = "Row or feature selection and nondefault table_target require table."
            raise ValueError(message)
        return None
    if target is not None and target not in selected:
        message = "Select the requested table_target in elements or set table_target=None."
        raise ValueError(message)

    if feature_types is not None and feature_ids is not None:
        message = "Choose one of feature_types and feature_ids."
        raise ValueError(message)
    if table_cell_ids is not None and table_bbox is not None:
        message = "Choose one of table_cell_ids and table_bbox."
        raise ValueError(message)

    types = (
        "all" if isinstance(feature_types, str) and feature_types == "all" else _names(feature_types, "feature_types")
    )
    if isinstance(types, tuple) and "all" in types:
        message = "Pass feature_types='all' alone to include all types."
        raise ValueError(message)

    return TableQuery(
        target, _cell_ids(table_cell_ids), _bbox(table_bbox, "table_bbox"), types, _names(feature_ids, "feature_ids")
    )


def _raster_options(  # noqa: PLR0913
    selected: frozenset[Element],
    *,
    focus: int,
    volume: int,
    he_alignment: str,
    scale_factors: Sequence[int] | Literal["auto"],
    chunks: int | tuple[int, int, int] | tuple[int, int, int, int] | None,
) -> RasterOptions:
    """Check that each raster refinement has an applicable output."""
    if not isinstance(he_alignment, str):
        message = "he_alignment must be a string."
        raise TypeError(message)
    if he_alignment not in ("auto", "affine", "similarity") or (he_alignment != "auto" and "he_image" not in selected):
        message = "he_alignment must be auto, affine or similarity. Explicit fits require he_image."
        raise ValueError(message)
    for name, level in (("morphology_focus", focus), ("morphology_3d", volume)):
        validate_tiff_index(level, parameter=f"{name}_level", optional=False)
        if level and name not in selected:
            message = f"{name}_level requires {name}."
            raise ValueError(message)
    raster = make_raster_options(scale_factors, chunks, allow_volume=True)
    if selected.isdisjoint(RASTERS) and (chunks is not None or raster.scale_factors != DEFAULT_SCALE_FACTORS):
        message = "chunks and scale_factors require a selected image or mask."
        raise ValueError(message)
    return raster


def _products(elements: Sequence[Element] | Literal["all"] | None) -> frozenset[Element]:
    """Allow queries for all candidate roles until the manifest resolves their availability."""
    selection = select_elements(elements, get_args(Element))
    if selection == "all":
        return frozenset(get_args(Element))
    return DEFAULT_ELEMENTS if selection is None else selection


def _check_available(layout: AteraLayout, cells: Cells | None, *, require_shapes: bool, require_raster: bool) -> None:
    """Enforce active geometry and raster options on the resolved archive contents."""
    if require_shapes and (cells is None or not cells.shapes):
        message = "invalid_geometries requires a boundary element."
        raise ValueError(message)
    if not (layout.morphology or layout.volume or layout.aligned or (cells and cells.labels)):
        if require_raster:
            message = "chunks and scale_factors require a selected image or mask."
            raise ValueError(message)
        if layout.counts is None and layout.transcripts is None and not (cells and cells.shapes):
            message = "Expected a supported ROI product. Found no available elements."
            failure = ReaderFormatError(message)
            add_source_note(failure, SourceIdentity("atera", "elements", layout.version), layout.root.path)
            raise failure


def atera(  # noqa: PLR0913
    path: str | Path,
    *,
    elements: Sequence[Element] | Literal["all"] | None = None,
    table_cell_ids: Sequence[int] | None = None,
    table_bbox: tuple[float, float, float, float] | None = None,
    cell_boundary_bbox: tuple[float, float, float, float] | None = None,
    he_alignment: Literal["auto", "similarity", "affine"] = "auto",
    feature_types: Sequence[str] | Literal["all"] | None = None,
    feature_ids: Sequence[str] | None = None,
    transcript_feature_names: Sequence[str] | None = None,
    table_target: Literal["cell_labels", "cell_boundaries"] | None = "cell_labels",
    cell_boundary_level: int | None = None,
    invalid_geometries: Literal["keep", "drop", "raise"] = "keep",
    morphology_focus_level: int = 0,
    morphology_3d_level: int = 0,
    scale_factors: Sequence[int] | Literal["auto"] = DEFAULT_SCALE_FACTORS,
    chunks: int | tuple[int, int, int] | tuple[int, int, int, int] | None = None,
    path_policy: Literal["strict", "relaxed"] = "strict",
) -> SpatialData:
    """Read one native 10x Genomics Atera ROI into SpatialData.

    The default read pairs a 2D focus image with a cell mask. See the
    :doc:`Atera guide </readers/atera>` for the native ROI layout and how
    to select cells, expression features and transcripts independently.

    Parameters
    ----------
    path
        Extracted ROI directory containing the native ``experiment.spatial`` manifest.
    elements
        Pass ``"all"`` to read declared products, available archive layers
        and post-run images. Required manifest references must resolve.
        A sequence replaces the default ``("morphology_focus", "cell_labels")``.
        Select ``table`` with its target or use ``table_target=None``. Select
        ``transcripts``, ``nucleus_labels``, ``cell_boundaries``, ``nucleus_boundaries``,
        ``morphology_3d``, ``he_image`` and ``if_image`` independently.
    table_cell_ids
        Select distinct packed cell IDs from the matrix. Rows keep matrix order.
        Mutually exclusive with ``table_bbox``.
    table_bbox
        Select cells whose native bounding boxes overlap this XY window with positive area.
        Specify ``(xmin, ymin, xmax, ymax)`` in global micrometres. This selects only table rows.
    cell_boundary_bbox
        Select gridded cell outline owners by positive-area overlap with their source boxes.
        Specify ``(xmin, ymin, xmax, ymax)`` in global micrometres. Requires a gridded level.
    he_alignment
        ``"auto"`` uses the H&E matrix when present and fits a similarity when only
        keypoints are available. Choose ``"similarity"`` for a 10x Explorer-style fit or
        ``"affine"`` for a general fit from matching keypoints, even if a matrix exists.
        An explicit fit requires ``he_image`` and usable keypoints.
    feature_types
        Select table columns by exact matrix type, for example ``("Gene Expression",)``
        (the default). Pass ``"all"`` to retain every type, including controls.
        An explicit selection of only control feature types can use the optional CSC archive when reading all rows.
    feature_ids
        Pass distinct strings from ``var["feature_id"]`` (also ``var_names``), for
        example ``("ENSG00000103460",)`` for TOX3. Matching is exact. Gene symbols
        in ``var["feature_name"]`` can repeat and are not resolved to IDs.
        Columns keep matrix order. Mutually exclusive with ``feature_types``.
    transcript_feature_names
        Select molecules by exact names in the transcript archive, for example
        ``("TOX3",)``. Each name must match exactly one entry. Requires
        ``transcripts`` and leaves the table unchanged.
    table_target
        Included cell labels or boundaries annotated by the table. Use ``None`` for an unlinked table.
    cell_boundary_level
        Use a stored gridded cell outline detail level instead of full-resolution cell polygons.
        Requires ``cell_boundaries``. Zero selects the finest gridded detail.
    invalid_geometries
        Preserve, remove or reject invalid polygons. Removing a cell polygon also removes its
        boundary-linked table row. Nucleus polygons have independent identities.
    morphology_focus_level
        Stored XY resolution of the 2D focus image (CYX), finest first.
        Channel names and order come from the linked OME series.
    morphology_3d_level
        Stored XY resolution of the separate 3D stack (CZYX), finest first. All stored Z planes
        are retained. Both images keep their uint16 intensities.
    scale_factors
        Integer factors of at least two, one per generated pyramid level for each selected raster.
        The base is the selected native image resolution or mask. Factors reduce all spatial axes,
        including Z for generated volume levels. Empty returns a single scale for each raster.
        The default ``"auto"`` sizes the pyramid from the output chunks.
    chunks
        Output chunk size at every scale. Use one size for all axes, three
        ``(c, y, x)`` sizes with a default depth of eight, or four ``(c, z, y, x)``
        sizes. ``None`` uses the rank-specific CYX ``(1, 1024, 1024)`` or CZYX
        ``(1, 8, 256, 256)`` defaults. Labels omit C.
    path_policy
        Strict contains manifest paths within the ROI. Relaxed permits external symlink targets for
        those paths. Linked OME files must resolve alongside their entry TIFF.

    Returns
    -------
    SpatialData
        By default, ``morphology_focus`` and ``cell_labels`` in global micrometres.
        Masks are lazy uint32 YX arrays. Optional ``nucleus_labels`` use independent nucleus ordinals. Cell and
        nucleus outlines are returned as ``cell_boundaries`` and ``nucleus_boundaries``.
        ``table`` keeps barcode and feature-ID order and the native integer count dtype.
        Its canonical CSR sparse array links through the one-based cell mask ordinal or the packed cell ID of a
        boundary. When present, the matrix's centroid columns supply XY in global
        micrometres for ``obsm["spatial"]``, independently of image calibration.
        ``transcripts`` contains float32 XYZ points in global micrometres
        with stable source row ordinals. ``morphology_3d`` uses the separately
        calibrated ``morphology_3d_um`` frame. Post-run ``he_image`` and ``if_image``
        use global µm when registered and independent pixel frames otherwise.
        For these images, ``attrs["atera"]["image_registration"]`` records
        source, frame, units and any fit model or landmark checks.

    Raises
    ------
    FileNotFoundError
        A required selected artifact is absent.
    ReaderFormatError
        Native metadata or selected arrays violate the format. Point payload errors surface on compute.
    ValueError
        A selection is inconsistent, ambiguous or unavailable.
    TypeError
        An option has the wrong type.

    Warns
    -----
    UserWarning
        If native OME spacing or the mask transform supplies a missing
        manifest pixel size. The reader records the source and value in
        ``attrs["atera"]["pixel_calibration"]``.
        If a post-run image stays in its own pixel frame or the reader
        automatically fits keypoints in the absence of an alignment matrix.
        Paired H&E keypoints are unreadable or malformed, or their median
        residual against the supplied matrix exceeds 10 morphology pixels.
        The reader keeps the supplied transform.

    Notes
    -----
    The native layout uses Zarr v2 ZIPs and OME-TIFF images. Shape coordinates
    keep the original XY values with a positive half-mask-pixel translation.
    Windows restrict table rows or gridded cell outlines independently. A table
    linked to boundaries keeps the intersection. Empty linked tables and empty
    shape sets fail. An unlinked query can return zero rows.

    The manifest identifies the selected artifacts. The result records its
    declared format as ``spatialdata_io_format_version`` and its producer label,
    when present, as ``atera_analysis_sw_version``. Counts and shapes are
    materialized during the call. Keep source files available until lazy
    images, masks and transcripts have been computed or written.

    References
    ----------
    - `10x Genomics, Atera output files
      <https://www.10xgenomics.com/support/software/atera-onboard-analysis/latest/analysis/output-understanding-outputs>`_
    - `10x Genomics, Image alignment in 10x Explorer
      <https://www.10xgenomics.com/support/software/tenx-explorer/latest/tutorials/image-alignment>`_

    Examples
    --------
    Select TOX3 by its matrix ID and check the corresponding display name.

    >>> from spatialdata_io import atera
    >>> sdata = atera("ROI", elements=("table", "cell_labels"), feature_ids=("ENSG00000103460",))
    >>> table = sdata.tables["table"]
    >>> table.var["feature_name"].to_dict()
    {'ENSG00000103460': 'TOX3'}
    >>> ids = table.obs[["cell_id", "label_id"]]
    >>> ids.head(2).to_dict("list")
    {'cell_id': [8589934600, 4294967301], 'label_id': [3, 1]}

    Use a packed cell ID from the table to read just that cell's expression
    without loading a mask.

    >>> cell_id = int(ids["cell_id"].iloc[0])
    >>> subset = atera("ROI", elements=("table",), table_target=None, table_cell_ids=(cell_id,))
    >>> subset.tables["table"].obs["cell_id"].tolist()
    [8589934600]

    If you know only the symbol, look up all matching IDs in a table
    containing the panel's gene expression features, such as the one above.

    >>> features = subset.tables["table"].var
    >>> features.index[features["feature_name"] == "TOX3"].tolist()
    ['ENSG00000103460']

    To select individual molecules in the transcript archive, pass the
    name directly. Inspect the first matching molecule in this ROI.

    >>> molecules = atera("ROI", elements=("transcripts",), transcript_feature_names=("TOX3",))
    >>> molecules.points["transcripts"].head(1)["feature_name"].tolist()
    ['TOX3']
    """
    selected = _products(elements)
    table = _table_query(
        selected,
        target=table_target,
        table_cell_ids=table_cell_ids,
        table_bbox=table_bbox,
        feature_types=feature_types,
        feature_ids=feature_ids,
    )

    grid = _cell_boundary_grid(cell_boundary_level, cell_boundary_bbox, include="cell_boundaries" in selected)
    policy = validate_invalid_geometry_policy(invalid_geometries)
    if policy != "keep" and selected.isdisjoint(BOUNDARIES):
        message = "invalid_geometries requires a boundary element."
        raise ValueError(message)

    features = _names(transcript_feature_names, "transcript_feature_names")
    if features is not None and "transcripts" not in selected:
        message = "transcript_feature_names requires transcripts."
        raise ValueError(message)

    raster = _raster_options(
        selected,
        focus=morphology_focus_level,
        volume=morphology_3d_level,
        he_alignment=he_alignment,
        scale_factors=scale_factors,
        chunks=chunks,
    )

    layout = discover_layout(
        path,
        selected,
        discover_all=elements == "all",
        table=table,
        grid=grid,
        he_alignment=he_alignment,
        focus_level=morphology_focus_level,
        volume_level=morphology_3d_level,
        path_policy=path_policy,
    )

    if features is not None and layout.transcripts is None:
        message = "transcript_feature_names requires transcripts."
        raise ValueError(message)

    primary = open_counts(layout.counts) if layout.counts is not None else nullcontext()
    with primary as counts:
        cells = None
        if layout.cells is not None:
            cells = read_cells(
                layout.cells,
                layout.elements,
                raster=raster,
                invalid_geometries=policy,
                counts=counts,
                grid=grid,
            )

        if elements == "all":
            _check_available(
                layout,
                cells,
                require_shapes=policy != "keep",
                require_raster=chunks is not None or raster.scale_factors != DEFAULT_SCALE_FACTORS,
            )

        # Transcript assignments refer to the full population, even for a projected table.
        tables = {}
        if counts is not None:
            tables["table"] = read_table(counts, cells)
            population = counts.cells
        else:
            population = cells.cell_ids if cells is not None else None

    images, image_attrs = build_images(layout, cells, raster)

    points = {}
    if layout.transcripts is not None:
        points["transcripts"] = read_transcripts(layout.transcripts, features=features, cell_ids=population)

    result = SpatialData(
        images=images,
        labels=cells.labels if cells is not None else None,
        shapes=cells.shapes if cells is not None else None,
        points=points,
        tables=tables,
    )

    if image_attrs:
        result.attrs["atera"] = image_attrs
    if layout.analysis_version is not None:
        result.attrs["atera_analysis_sw_version"] = layout.analysis_version

    set_reader_provenance(result.attrs, reader="atera", format_version=layout.version)
    return result
