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
from spatialdata_io.readers._utils.geometry.policy import validate_invalid_geometry_policy
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.provenance import set_reader_provenance
from spatialdata_io.readers.xenium._cells import Segmentation, read_cells_store
from spatialdata_io.readers.xenium._counts import read_counts, read_feature_index
from spatialdata_io.readers.xenium._geometry import read_shapes
from spatialdata_io.readers.xenium._images import build_images
from spatialdata_io.readers.xenium._labels import build_labels
from spatialdata_io.readers.xenium._layout import DEFAULT_ELEMENTS, Element, PointsSource, TableSource, discover_layout
from spatialdata_io.readers.xenium._metadata import read_metadata
from spatialdata_io.readers.xenium._tables import TableData, read_cells, reconcile_cells
from spatialdata_io.readers.xenium._transcripts import read_transcripts

if TYPE_CHECKING:
    from pathlib import Path

    from spatialdata_io.readers.xenium._counts import FeatureSelection
    from spatialdata_io.readers.xenium._layout import TableTarget, XeniumLayout


def _elements(value: Sequence[Element] | None) -> frozenset[Element] | None:
    """Distinguish standard discovery from an explicit list of required elements."""
    if value is None:
        return None
    if isinstance(value, str) or not isinstance(value, Sequence) or not all(isinstance(item, str) for item in value):
        message = "elements must be a sequence of element names."
        raise TypeError(message)
    names = frozenset(value)
    if not names or len(names) != len(value):
        message = "elements must contain distinct names and cannot be empty."
        raise ValueError(message)
    unknown = names.difference(get_args(Element))
    if unknown:
        message = f"Unknown Xenium elements {sorted(unknown)!r}."
        raise ValueError(message)
    return names


def _feature_types(value: object) -> FeatureSelection:
    """Freeze explicit feature names while retaining the default and all-feature selectors."""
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
    selected: frozenset[Element] | None,
    table_target: TableTarget | None,
    features: FeatureSelection,
    *,
    analysis: bool,
    he_alignment: str,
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
    if "table" not in requested:
        if analysis or features is not None or table_target not in (None, "cell_labels"):
            message = "analysis, feature_types and shape table_target options require the table element."
            raise ValueError(message)
    elif table_target is not None and table_target not in requested:
        message = f"Select table_target={table_target!r} in elements, or pass table_target=None."
        raise ValueError(message)
    if not isinstance(he_alignment, str):
        message = "he_alignment must be a string."
        raise TypeError(message)
    if he_alignment not in ("auto", "affine", "similarity") or (
        he_alignment != "auto" and selected is not None and "he_image" not in selected
    ):
        message = "he_alignment must be auto, affine or similarity. Explicit fits require he_image."
        raise ValueError(message)


def _segmentation(layout: XeniumLayout, requested: frozenset[Element]) -> Segmentation:
    """Select the smallest native projection that covers the requested elements."""
    if layout.cells_store is None:
        return Segmentation({}, None)
    mode: Literal["masks", "identities", "table"] = "masks"
    if "table" in requested:
        mode = "table"
    elif not requested.isdisjoint(("cell_boundaries", "nucleus_boundaries", "cell_circles", "transcripts")):
        mode = "identities"
    experiment = layout.experiment
    return read_cells_store(
        layout.cells_store,
        experiment.family,
        pixel_size=experiment.pixel_size,
        context=experiment.context("cells.zarr.zip"),
        mode=mode,
    )


def xenium(  # noqa: PLR0913, RUF100 - Explicit supported products and format options form the public contract.
    path: str | Path,
    *,
    elements: Sequence[Element] | None = None,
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

    Supports Xenium Onboard Analysis (XOA) 1.0 to 4.x bundles and Xenium Ranger
    outputs, in three families selected by the ``experiment.xenium`` format
    version: integer cell IDs (XOA 1.0-1.2), hexadecimal cell IDs with
    ``seg_mask_value`` (1.3-1.9) and polygon sets (2.0 onwards). Stripped
    deposits with CSV twins and MatrixMarket counts are read too. The Xenium
    format guide has the directory trees and examples. See also
    `10x Genomics, Understanding Xenium outputs
    <https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/xoa-output-understanding-outputs>`_.

    Parameters
    ----------
    path
        Xenium output directory containing ``experiment.xenium``.
    elements
        Exact required element names from the Returns section. Omit for the
        table, both masks, both polygon sets, transcripts, morphology focus
        and any H&E and IF images present. Select cell_circles separately for
        area-preserving centroid circles, or morphology_mip for the XOA 1.x
        maximum-intensity projection. Explicit requests never add other
        elements. Mask-only reads skip cell identities and summary arrays.
        Combining masks with circles, transcripts or polygons also checks
        the native cell identities against the selected sources.
    feature_types
        Feature types in ``X``. ``None`` selects Gene Expression and, when
        present, Protein Expression; ``"all"`` keeps every type; a sequence
        selects exactly those types, each of which must exist. Order follows
        the source matrix. A nondefault selection requires ``table``.
    table_target
        Element the table annotates: ``"cell_labels"`` (instance column
        ``label_id``), ``"cell_boundaries"`` or ``"cell_circles"`` (instance
        column ``cell_id``); ``None`` returns an unlinked table. The target must
        be returned. Without a table only the default or None is accepted.
    invalid_geometries
        Boundary polygons are simplified by 10x and some are not valid
        geometries. The policy applies to the returned polygons. ``"keep"``
        returns them unchanged; ``"drop"`` removes a cell whose polygon is
        invalid together with its circle, nucleus polygons and table row, and an
        invalid nucleus polygon alone; ``"raise"`` rejects them. Without
        ``cell_boundaries`` no cell is dropped. Rings with fewer than four
        coordinates (Xenium Ranger imports) cannot be represented and require
        ``"drop"``. Labels and transcripts are never modified.
    he_alignment
        ``"auto"`` uses the H&E matrix when present and fits a general affine when only
        keypoints are available. For ``<sample>_he_image.ome.tif``, the reader accepts
        ``<sample>_he_imagealignment.csv`` as a matrix or a named keypoint table,
        ``<sample>_he_alignment.csv`` as a matrix, and ``<sample>_keypoints.csv``
        as a keypoint table. Choose ``"similarity"`` for a 10x Explorer-style fit
        or ``"affine"`` for a general fit from matching keypoints, even if a
        matrix exists. An explicit fit requires ``he_image``,
        an H&E TIFF and usable keypoints.
    analysis
        Require a table and add 10x secondary analysis from ``analysis/``
        or ``analysis.tar.gz``. Clusterings become categorical ``obs`` columns
        named by method, PCA and UMAP projections become ``obsm`` arrays.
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
        morphology image. ``pixel_size`` is the ``experiment.xenium`` value.

        - Images ``morphology_focus`` and ``morphology_mip``: lazy ``c, y, x``
          in the source dtype with OME channel names, ``Scale(pixel_size)``.
        - Images ``he_image`` and ``if_image``: lazy ``c, y, x`` in the source
          dtype. A matrix or H&E keypoints register the image to ``global``.
          Otherwise it has an ``Identity()`` transform to its own full-resolution
          pixel frame, ``he_image_pixels`` or ``if_image_pixels``.
        - Labels ``cell_labels`` and ``nucleus_labels``: lazy uint32 masks,
          ``Scale(pixel_size)``.
        - Shapes ``cell_boundaries`` (index ``cell_id``) and
          ``nucleus_boundaries`` (index ``label_id``, column ``cell_id``):
          source vertices traced through pixel centres, registered by a
          half-pixel ``Translation``.
        - Shapes ``cell_circles``: index ``cell_id``, column ``radius``,
          ``Identity()``.
        - Points ``transcripts``: lazy, ``Identity()``, with NumPy ``x, y, z``
          (float32 µm), categorical ``feature_name`` (count-matrix features in
          source order), ``cell_id`` with the vendor unassigned sentinel,
          ``qv`` and the other documented columns, all Arrow-backed
          (``uint64[pyarrow]`` ``transcript_id``, ``float[pyarrow]`` ``qv``,
          ...).
        - Table ``table``: see below.

        Shape cell-ID indexes and annotations retain Arrow integer or text
        storage; nucleus mask-label indexes retain their NumPy integer type.

        The table has an eager canonical CSR ``X`` in source feature order,
        float32 through 2**24, otherwise float64 through 2**53; already decoded
        floating values are not widened. Duplicate HDF5 entries fail.
        ``obs_names`` are the matrix barcodes.

        - ``obs``: the cells-table columns in source order, plus ``label_id``
          (uint32) and the nucleus centroids when ``cells.zarr.zip`` is
          present. Cells-table column names that SpatialData does not accept
          are renamed with a warning.
        - ``obsm["spatial"]``: float64 cell centroids in µm, described in
          ``uns["spatialdata_io_positions"]``.
        - ``var``: every selected source feature annotation, such as
          ``gene_ids``, ``feature_types`` and ``genome``. Feature names must
          be unique; unusable annotation names are renamed with a warning.
          Selected protein features add ``long_name``, ``clone``
          and ``codeword_index`` from ``protein_panel.json``; source columns
          with those names raise instead of being overwritten. A supported
          ``gene_panel.json`` adds ``gene_coverage_base`` and
          ``gene_coverage_current`` for gene features, matched by ID and name.

        ``attrs["xenium"]`` contains selected experiment fields, optional
        metrics and panel identities, and the applied protein scaling.
        Unknown metrics retain their literal text. Provenance records the
        format version when known. Pixels and transcripts stay lazy. The
        table and shapes are eager.

    Raises
    ------
    TypeError, ValueError
        If options are invalid or inconsistent.
    FileNotFoundError, NotADirectoryError, IsADirectoryError
        If a required artifact is missing or of the wrong kind.
    ReaderFormatError
        If the bundle violates its documented contract, including unsupported
        versions, ambiguous twins, gzip-only transcripts,
        identity or label mismatches, malformed tables, geometry or images, or
        protein without the HDF5 scaling factor. Its context names the detected
        format version.

    Warns
    -----
    UserWarning
        If cells-table columns, HDF5 feature annotations or analysis
        clustering methods are renamed to usable SpatialData column names.
        Also if paired H&E keypoints are unreadable or malformed, or their median
        residual against the supplied matrix exceeds 10 morphology pixels.
        The reader keeps the supplied transform in that case.

    Notes
    -----
    Protein Expression values are the mean stain intensity per cell after the
    100-count offset was removed, divided once by the value of the HDF5
    ``protein_scaling_factor``. The count matrix
    contains assigned transcripts with ``qv >= 20``; filter points with
    ``points[points.qv >= 20]`` to match.
    """
    selected = _elements(elements)
    requested = DEFAULT_ELEMENTS if selected is None else selected
    features = _feature_types(feature_types)
    _validate_selection(selected, table_target, features, analysis=analysis, he_alignment=he_alignment)
    policy = validate_invalid_geometry_policy(invalid_geometries)
    raster = make_raster_options(scale_factors, chunks)

    layout = discover_layout(path, selected, analysis=analysis, he_alignment=he_alignment, path_policy=path_policy)
    experiment = layout.experiment
    context = experiment.context
    source = layout.expression
    attrs, genes, proteins = read_metadata(layout, features, table=isinstance(source, TableSource))
    native = _segmentation(layout, requested)
    labels = build_labels(layout, native.masks, requested, raster)
    images = build_images(layout, raster, labels)

    table_data = cells = axes = None
    if isinstance(source, TableSource):
        cells = read_cells(source.cells, context=context("cells table"))
        counts = read_counts(
            source.matrix, features, proteins, context=context("cell-feature matrix"), gene_panel=genes
        )
        table_data = TableData(cells, counts, source.analysis)
        axes = counts.axes
        if counts.protein is not None:
            attrs["protein"] = counts.protein
    else:
        if isinstance(source, PointsSource):
            axes = read_feature_index(source.matrix, context=context("cell-feature matrix"))
        if layout.circle_cells is not None:
            cells = read_cells(layout.circle_cells, context=context("cells table"), circles_only=True)

    population = reconcile_cells(cells, axes, native.cells, experiment=experiment)
    shapes, keep = read_shapes(
        layout, native.cells, population, cells, circles="cell_circles" in requested, policy=policy
    )
    points = {}
    if source is not None and source.transcripts is not None and axes is not None and population is not None:
        points["transcripts"] = read_transcripts(
            source.transcripts,
            experiment.family,
            features=axes.features,
            cells=population,
            context=context("transcripts"),
        )
    tables = {}
    if table_data is not None:
        tables["table"] = table_data.assemble(experiment, native.cells, keep, target=table_target, shapes=shapes)

    result = SpatialData(images=images, labels=labels, points=points, shapes=shapes, tables=tables)
    result.attrs["xenium"] = attrs
    set_reader_provenance(result.attrs, reader="xenium", format_version=experiment.version)
    return result
