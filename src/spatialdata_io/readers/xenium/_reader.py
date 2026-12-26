"""Read selected Xenium elements in the calibrated morphology frame.

Discovery resolves the format and the shared sources of a read. Matrix axes,
cells and native segmentation identities must agree before the shape policy
can remove any cell. The full population remains available to transcript
tasks and secondary analysis. Only the surviving rows participate in the
final table link. No pixel or transcript task runs during assembly.

References
----------
- `10x Genomics, Xenium output files at a glance
  <https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/xoa-output-at-a-glance>`_
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, get_args

from spatialdata import SpatialData

from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS
from spatialdata_io.readers._explorer.images import add_post_run_images, publish_metadata
from spatialdata_io.readers._utils.counts.mtx import MtxFiles
from spatialdata_io.readers._utils.elements import select_elements
from spatialdata_io.readers._utils.errors import ReaderFormatError, add_source_note, reading
from spatialdata_io.readers._utils.geometry.policy import validate_invalid_geometry_policy
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.provenance import set_reader_provenance
from spatialdata_io.readers.xenium._analysis import read_analysis
from spatialdata_io.readers.xenium._cells import Segmentation, read_cells_store
from spatialdata_io.readers.xenium._counts import read_counts, read_feature_index
from spatialdata_io.readers.xenium._explorer_transcripts import read_explorer_transcripts
from spatialdata_io.readers.xenium._geometry import read_shapes
from spatialdata_io.readers.xenium._images import build_morphology
from spatialdata_io.readers.xenium._labels import build_labels
from spatialdata_io.readers.xenium._layout import DEFAULT_ELEMENTS, Element, PointsSource, TableSource, discover_layout
from spatialdata_io.readers.xenium._metadata import read_metadata
from spatialdata_io.readers.xenium._tables import TableData, read_cells, reconcile_cells
from spatialdata_io.readers.xenium._transcripts import read_transcripts

if TYPE_CHECKING:
    from pathlib import Path

    from spatialdata_io.readers.xenium._counts import FeatureIndex, FeatureSelection
    from spatialdata_io.readers.xenium._layout import TableTarget, XeniumLayout
    from spatialdata_io.readers.xenium._metadata import GenePanel, ProteinPanel
    from spatialdata_io.readers.xenium._tables import Cells


def _feature_types(value: object) -> FeatureSelection:
    """Validate feature types, preserving the distinct meanings of ``None`` and ``"all"``."""
    if value is None or (isinstance(value, str) and value == "all"):
        return value
    if isinstance(value, str) or not isinstance(value, Sequence):
        message = "feature_types must be None, 'all' or a sequence of feature-type names."
        raise TypeError(message)
    selected = tuple(value)
    if not all(isinstance(name, str) for name in selected):
        message = "feature_types must contain feature-type names."
        raise TypeError(message)
    if not selected or not all(selected) or len(set(selected)) != len(selected):
        message = "feature_types must contain distinct nonempty feature-type names."
        raise ValueError(message)
    return selected


def _validate_selection(
    selected: frozenset[Element] | Literal["all"] | None,
    table_target: TableTarget | None,
    features: FeatureSelection,
    *,
    analysis: bool,
) -> None:
    """Reject inconsistent requests before opening the bundle."""
    requested = DEFAULT_ELEMENTS if selected is None else selected
    if not isinstance(analysis, bool):
        message = "analysis must be a boolean."
        raise TypeError(message)
    if table_target is not None and not isinstance(table_target, str):
        message = "table_target must be a string or None."
        raise TypeError(message)
    if table_target not in (None, "cell_labels", "cell_boundaries", "cell_circles"):
        message = f"Invalid table_target {table_target!r}."
        raise ValueError(message)

    if requested != "all":
        _require_table(requested, table_target, features, analysis=analysis)
        if "table" in requested and table_target is not None and table_target not in requested:
            message = f"Select table_target={table_target!r} in elements, or pass table_target=None."
            raise ValueError(message)


def _require_table(
    requested: frozenset[Element], table_target: TableTarget | None, features: FeatureSelection, *, analysis: bool
) -> None:
    """Apply table-only options once the selection has been resolved."""
    if "table" not in requested and (analysis or features is not None or table_target not in (None, "cell_labels")):
        message = "analysis, feature_types and shape table_target options require the table element."
        raise ValueError(message)


def _validate_sources(
    selected: frozenset[Element] | Literal["all"] | None, transcripts_source: str, he_alignment: str
) -> None:
    """Check optional source choices before discovery."""
    for option, value, choices, element in (
        ("transcripts_source", transcripts_source, ("auto", "explorer"), "transcripts"),
        ("he_alignment", he_alignment, ("auto", "similarity", "affine"), "he_image"),
    ):
        if not isinstance(value, str):
            message = f"{option} must be a string."
            raise TypeError(message)
        if value not in choices:
            message = f"{option} must be one of {choices}, found {value!r}."
            raise ValueError(message)
        if value != "auto" and isinstance(selected, frozenset) and element not in selected:
            message = f"{option}={value!r} requires {element} in elements."
            raise ValueError(message)


def _segmentation(layout: XeniumLayout) -> Segmentation:
    """Read mask metadata, adding cell IDs for cross-checks and summary columns for tables."""
    if layout.cells_store is None:
        return Segmentation(None, None)
    requested = layout.requested
    mode: Literal["masks", "identities", "table"] = "masks"
    if "table" in requested:
        mode = "table"
    elif isinstance(layout.expression, PointsSource) or not requested.isdisjoint(
        ("cell_boundaries", "nucleus_boundaries", "cell_circles")
    ):
        mode = "identities"
    experiment = layout.experiment
    return read_cells_store(
        layout.cells_store,
        experiment.family,
        pixel_size=experiment.pixel_size,
        context=experiment.context("cells.zarr.zip"),
        mode=mode,
    )


def _resolve_elements(layout: XeniumLayout, native: Segmentation, target: TableTarget | None) -> frozenset[Element]:
    """Resolve candidate masks and verify the table target for elements="all"."""
    requested = layout.requested
    if not layout.discover_all:
        return requested

    # Ranger imports can contain placeholder masks with no corresponding polygon set.
    masks = native.masks.sources if native.masks is not None else {}
    requested = requested.difference(f"{role}_labels" for role in ("cell", "nucleus") if role not in masks)
    if "table" in requested and target is not None and target not in requested:
        message = f"Expected the selected table target or table_target=None. Found no usable {target}."
        failure = ReaderFormatError(message)
        add_source_note(failure, layout.experiment.context("table target"), layout.root.path)
        raise failure

    if not requested and not layout.aligned:
        message = "Expected at least one supported Xenium product. Found no available elements."
        failure = ReaderFormatError(message)
        add_source_note(failure, layout.experiment.context("elements"), layout.root.path)
        raise failure
    return requested


def _read_expression(
    layout: XeniumLayout,
    features: FeatureSelection,
    genes: GenePanel | None,
    proteins: ProteinPanel | None,
) -> tuple[TableData | None, Cells | None, FeatureIndex | None]:
    """Read cells and feature axes once, loading expression only for a selected table."""
    context = layout.experiment.context
    source = layout.expression
    if isinstance(source, TableSource):
        with reading(context("cells table"), source.cells.file):
            cells = read_cells(source.cells)
        counts = read_counts(
            source.matrix, features, proteins, context=context("cell-feature matrix"), gene_panel=genes
        )
        return TableData(cells, counts, source.analysis), cells, counts.axes

    cells = axes = None
    if isinstance(source, PointsSource):
        with reading(
            context("cell-feature matrix"), None if isinstance(source.matrix, MtxFiles) else source.matrix.file
        ):
            axes = read_feature_index(source.matrix)
    if layout.circle_cells is not None:
        with reading(context("cells table"), layout.circle_cells.file):
            cells = read_cells(layout.circle_cells, circles_only=True)
    return None, cells, axes


def xenium(  # noqa: PLR0913, RUF100 - Explicit supported products and format options form the public contract.
    path: str | Path,
    *,
    elements: Sequence[Element] | Literal["all"] | None = None,
    transcripts_source: Literal["auto", "explorer"] = "auto",
    feature_types: Sequence[str] | Literal["all"] | None = None,
    table_target: Literal["cell_labels", "cell_boundaries", "cell_circles"] | None = "cell_labels",
    invalid_geometries: Literal["keep", "drop", "raise"] = "keep",
    he_alignment: Literal["auto", "similarity", "affine"] = "auto",
    analysis: bool = False,
    scale_factors: Sequence[int] | Literal["auto"] = DEFAULT_SCALE_FACTORS,
    chunks: int | tuple[int, int, int] = DEFAULT_CHUNKS,
    path_policy: Literal["strict", "relaxed"] = "strict",
) -> SpatialData:
    """Read a 10x Genomics Xenium output bundle.

    Use the directory containing ``experiment.xenium``. The
    :doc:`Xenium guide </readers/xenium>` shows the supported Xenium Onboard
    Analysis (XOA) 1.0 to 4.x and Xenium Ranger layouts, including partial
    deposits with CSV files and Matrix Market counts.

    Parameters
    ----------
    path
        Xenium output directory containing ``experiment.xenium``.
    elements
        Pass ``"all"`` to discover available products, including cell circles
        and a declared MIP. A table still requires its selected target.
        Name specific products from the Returns section or omit for the
        table, both masks, both polygon sets, transcripts, morphology focus
        and any H&E and IF images present. Select cell_circles separately for
        area-preserving centroid circles, or morphology_mip for the XOA 1.x
        maximum-intensity projection. Explicit requests never add other
        elements. Mask-only reads skip cell identities and summary arrays.
        Combining masks with circles, transcripts or polygons also checks
        the native cell identities against the selected sources.
    transcripts_source
        "auto" reads assigned and unassigned events from Parquet or CSV
        with matrix axes. A legacy gzip-only CSV forms one lazy partition
        limited to 128 MiB of decompressed input with a 64 KiB header limit.
        "explorer" requires transcripts and reads only
        level zero of transcripts.zarr.zip (4.2, 5.0 or 5.2). No matrix is
        needed for these events. They have XYZ, qv, transcript_id, fov_name,
        codeword_index and feature_name in archive order, without cell
        assignments or nucleus overlap. Archive provenance is stored under
        ``attrs["spatialdata_io"]["elements"]["transcripts"]["source"]``,
        including ``encoding="explorer"`` and ``archive_version``.
    feature_types
        Matrix column types in ``X``, for example ``("Gene Expression",)``.
        To select individual genes, subset the returned table by
        ``var_names`` (feature names) or ``var["gene_ids"]`` (source IDs).
        ``None`` selects Gene Expression and, when
        present, Protein Expression. ``"all"`` keeps every type. A sequence
        selects exactly those types, each of which must exist. Order follows
        the source matrix. A nondefault selection requires ``table``.
    table_target
        Element the table annotates: ``"cell_labels"`` (instance column
        ``label_id``), ``"cell_boundaries"`` or ``"cell_circles"`` (instance
        column ``cell_id``). ``None`` returns an unlinked table. The target must
        be returned. Without a table only the default or None is accepted.
    invalid_geometries
        Boundary polygons are simplified by 10x and some are not valid
        geometries. ``"keep"`` preserves invalid polygons and ``"raise"``
        rejects them. With ``"drop"``, an invalid cell boundary removes that
        cell's polygon, circle, nucleus polygons and table row. An invalid
        nucleus boundary removes only that polygon. Only selected boundaries
        are checked. Rings with fewer than four coordinates require ``"drop"``.
        Each selected boundary layer must retain at least one polygon.
        Labels and transcripts keep their original values.
    he_alignment
        ``"auto"`` uses the supplied H&E matrix when present and fits a
        similarity when only keypoints are available.
        Choose ``"similarity"`` or ``"affine"`` to fit from keypoints even when
        a matrix exists. An explicit fit requires ``he_image``, an H&E TIFF
        and usable keypoints.
    analysis
        Require a table and add 10x secondary analysis from ``analysis/``
        or ``analysis.tar.gz``. Clusterings become categorical ``obs`` columns
        named by method, PCA and UMAP projections become ``obsm`` arrays.
        Supplied differential-expression reports retain their original
        feature subsets in ``uns["diffexp"][method]``, regardless of table filters.
    scale_factors
        Integer factors of at least two, one per generated pyramid level of the
        images and labels; empty for a single scale.
        The default ``"auto"`` sizes the pyramid from the output chunks.
    chunks
        One positive size for every axis or three ``c, y, x`` sizes of the
        images; labels use the ``y`` and ``x`` sizes. By default one channel per
        chunk and square 1024-pixel tiles.
    path_policy
        By default symlinks must resolve inside the bundle. Choose
        ``"relaxed"`` for externally stored files, for example in git-annex.
        Keep the source files accessible and unchanged until all lazy
        elements have been computed or written.

    Returns
    -------
    spatialdata.SpatialData
        The requested elements. The Xenium morphology coordinate system is
        ``global`` in micrometres with its origin at the top-left corner of the
        morphology image. The native pitch comes from ``experiment.xenium``
        or the selected morphology or mask if the field is missing.

        - Images ``morphology_focus`` and ``morphology_mip``: lazy ``c, y, x``
          in the source dtype with OME channel names, ``Scale(pixel_size)``.
        - Images ``he_image`` and ``if_image``: lazy ``c, y, x`` in the source
          dtype. A matrix or H&E keypoints register the image to ``global``.
          Otherwise it has an ``Identity()`` transform to its own full-resolution
          pixel frame, ``he_image_pixels`` or ``if_image_pixels``.
        - Labels ``cell_labels`` and ``nucleus_labels``: lazy uint32 masks
          scaled by the inverse XY gains from ``masks/homogeneous_transform``.
          These can differ slightly from the nominal morphology pixel size.
        - Shapes ``cell_boundaries`` (index ``cell_id``) and
          ``nucleus_boundaries`` (index ``label_id``, column ``cell_id``):
          source vertices traced through pixel centres, registered by a
          half-pixel ``Translation``.
        - Shapes ``cell_circles``: index ``cell_id``, column ``radius``,
          ``Identity()``.
        - Points ``transcripts``: lazy float32 XYZ positions in micrometres.
          For regular sources these come
          with categorical ``feature_name`` in matrix order, source ``cell_id``
          including unassigned molecules, ``qv`` and other annotations.
        - Table ``table`` with the selected features and cell annotations.

        The table has an eager CSR array ``X`` in source feature order and
        matrix barcodes as ``obs_names``. Integer counts use float32 through
        ``2**24`` and float64 up to ``2**53``. Protein scaling can promote
        ``X`` to float64 to represent the divisor exactly. Duplicate HDF5
        entries raise an error.

        - ``obs``: the cells-table columns in source order, plus ``label_id``
          (uint32) and the nucleus centroids when ``cells.zarr.zip`` is
          present. Optional float64 ``z_level`` preserves the native per-cell
          level and must agree with any nonmissing cells-file values.
          Cells-table column names that SpatialData does not accept are renamed with a warning.
        - ``obsm["spatial"]``: float64 cell centroids in µm, described in
          ``uns["spatialdata_io_positions"]``.
        - ``var``: every selected source feature annotation, such as
          ``gene_ids``, ``feature_types`` and ``genome``. Feature names must
          be unique. Unusable annotation names are renamed with a warning.
          When present, ``protein_panel.json`` adds ``long_name``, ``clone``
          and ``codeword_index`` for selected proteins. Conflicting source
          columns raise an error. A supported
          ``gene_panel.json`` adds ``gene_coverage_base`` and
          ``gene_coverage_current`` for gene features, matched by ID and name.

        Under ``attrs["spatialdata_io"]``, ``dataset["source"]`` contains selected
        experiment fields, optional metrics and panel identities. Inspect
        ``elements["table"]["source"]["protein"]`` for applied protein scaling.
        For each post-run image, ``elements[image_key]["registration"]`` records
        ``transform_source``, frame, units and any fit model or landmark checks.
        Unknown metrics retain their text, with empty fields stored as
        ``None`` and absolute paths excluded. Provenance records the format
        version when known. Tables and shapes are eager. Pixel reads and
        transcript row validation run when you compute or write the data.

    Raises
    ------
    TypeError, ValueError
        If options are invalid or inconsistent.
    FileNotFoundError, NotADirectoryError, IsADirectoryError
        If a required artifact is missing or of the wrong kind.
    ReaderFormatError
        If the bundle violates its documented contract, including unsupported
        versions, ambiguous twins,
        identity or label mismatches, malformed tables, geometry or images, or
        protein without the HDF5 scaling factor. The error includes the format
        version when known.

    Warns
    -----
    UserWarning
        If native OME spacing or the mask transform supplies a missing
        manifest pixel size. The reader records ``calibration_source`` and
        ``pixel_size_um`` in ``attrs["spatialdata_io"]["dataset"]["pixel_calibration"]``.
        If a post-run image stays in its own pixel frame or the reader
        automatically fits keypoints in the absence of an alignment matrix.
        If cells-table columns, HDF5 feature annotations or analysis
        clustering methods are renamed to usable SpatialData column names.
        Also if paired H&E keypoints are unreadable or malformed, or their median
        residual against the supplied matrix exceeds 10 morphology pixels.
        The reader keeps the supplied transform in that case.

    Notes
    -----
    For Parquet and CSV, to compare transcript points with Gene Expression counts, keep rows
    with ``qv >= 20`` whose assigned cell ID and gene name occur in the
    selected table. Count by cell and feature in table order. See
    :ref:`Comparing transcripts with counts <xenium-transcripts>`.

    Protein Expression measures mean stain intensity per cell after removal
    of the 100-count offset. The reader divides once by the HDF5
    ``protein_scaling_factor``. Transcript points cannot recover that intensity.

    References
    ----------
    - `10x Genomics, Understanding Xenium outputs
      <https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/xoa-output-understanding-outputs>`_

    Examples
    --------
    Read counts linked to the cell mask without loading the other products.

    >>> from spatialdata_io import xenium
    >>> sdata = xenium("outs", elements=("table", "cell_labels"))
    >>> cells = sdata.tables["table"].obs[["cell_id", "label_id"]]
    >>> cells.head(2).to_dict("list")
    {'cell_id': ['aaaaaaab-1', 'ffkpbaba-1'], 'label_id': [1, 2]}

    For gene expression alone, select the matrix type and disable linkage.
    Then look up a gene by name in the returned table.

    >>> counts = xenium("outs", elements=("table",), feature_types=("Gene Expression",), table_target=None)
    >>> counts.tables["table"].n_obs, list(counts.labels)
    (4, [])
    >>> counts.tables["table"].var.loc["GeneA", "gene_ids"]
    'ENSG00000000001'
    """
    selected = select_elements(elements, get_args(Element))
    _validate_sources(selected, transcripts_source, he_alignment)
    features = _feature_types(feature_types)
    _validate_selection(selected, table_target, features, analysis=analysis)
    policy = validate_invalid_geometry_policy(invalid_geometries)
    raster = make_raster_options(scale_factors, chunks)

    layout = discover_layout(
        path,
        selected,
        transcripts_source=transcripts_source,
        analysis=analysis,
        he_alignment=he_alignment,
        path_policy=path_policy,
    )
    experiment = layout.experiment
    context = experiment.context
    if layout.discover_all:
        _require_table(layout.requested, table_target, features, analysis=analysis)
    native = _segmentation(layout)
    requested = _resolve_elements(layout, native, table_target)
    declarations, genes, proteins = read_metadata(layout, features)
    labels = build_labels(layout, native.masks, requested, raster)

    images, recovered = build_morphology(layout, raster, labels, native.masks.spacing_xy if native.masks else None)
    pixel_size = recovered["pixel_size_um"] if recovered else experiment.pixel_size
    records = add_post_run_images(
        images, layout.aligned, pixel_size=pixel_size, raster=raster, context=context("post-run images")
    )

    table_data, cells, axes = _read_expression(layout, features, genes, proteins)
    with reading(context("cell population")):
        population = reconcile_cells(cells, axes, native.cells, family=experiment.family)
    shapes, keep = read_shapes(layout, native.cells, population, cells, pixel_size=pixel_size, policy=policy)

    # Transcripts keep their original assignments, including cells removed by the geometry policy.
    source = layout.expression
    points = {}
    if layout.explorer_transcripts is not None:
        points["transcripts"], archive = read_explorer_transcripts(
            layout.explorer_transcripts,
            features=axes.features if axes is not None else None,
            context=context("Explorer transcripts"),
        )
        records["transcripts"] = {"source": archive}
    elif source is not None and source.transcripts is not None and axes is not None and population is not None:
        points["transcripts"] = read_transcripts(
            source.transcripts,
            features=axes.features,
            feature_path=axes.feature_path,
            cells=population,
            context=context("transcripts"),
        )

    tables = {}
    if table_data is not None:
        if table_data.counts.protein is not None:
            records["table"] = {"source": {"protein": table_data.counts.protein}}

        extra = (
            read_analysis(
                table_data.analysis,
                table_data.counts.axes.barcodes,
                table_data.counts.feature_ids,
                context=context("analysis"),
            )
            if table_data.analysis is not None
            else None
        )
        with reading(context("cells table"), table_data.cells.path):
            tables["table"] = table_data.assemble(extra, native.cells, keep, target=table_target, shapes=shapes)

    result = SpatialData(images=images, labels=labels, points=points, shapes=shapes, tables=tables)
    metadata = set_reader_provenance(result.attrs, reader="xenium", format_version=experiment.version)
    publish_metadata(metadata, source=declarations, recovered=recovered, elements=records)
    return result
