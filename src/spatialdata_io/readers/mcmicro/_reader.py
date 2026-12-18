"""Read one MCMICRO sample with explicit image, segmentation and measurement selection.

Registration metadata establishes spacing for corrected images and crops.
The selected panel fixes channel and feature order. A table request emits
every mask with measured instances, even when the caller omits segmentations.
An explicit segmentation request also retains unmeasured masks.

References
----------
- `MCMICRO pipeline outputs <https://mcmicro.org/io.html>`_
- `nf-core/mcmicro 2.0.0 outputs <https://nf-co.re/mcmicro/2.0.0/docs/output>`_
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast, get_args

from spatialdata import SpatialData

from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS
from spatialdata_io.readers._utils.elements import select_elements
from spatialdata_io.readers._utils.errors import SourceIdentity, reading, warn_user
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.provenance import set_reader_provenance
from spatialdata_io.readers.mcmicro._layout import (
    Element,
    Layout,
    Microarray,
    Segmentation,
    Selection,
    WholeSlide,
    discover_layout,
)
from spatialdata_io.readers.mcmicro._metadata import read_markers
from spatialdata_io.readers.mcmicro._rasters import (
    Raster,
    inspect_image,
    inspect_labels,
    read_image,
    read_labels,
    read_mask,
)
from spatialdata_io.readers.mcmicro._schemas import MARKERS_CONTEXT, MarkerPanel, validate_reduction
from spatialdata_io.readers.mcmicro._tables import Quantification, build_table, read_measurements

if TYPE_CHECKING:
    import numpy as np

    from spatialdata_io.readers._utils.metadata.json import JsonValue


def _identifier(name: str, value: object) -> None:
    """Require a nonblank string while preserving its exact spelling."""
    if not isinstance(value, str):
        msg = f"{name} must be a string."
        raise TypeError(msg)
    if not value.strip():
        msg = f"{name} cannot be blank."
        raise ValueError(msg)


def _sequence(name: str, values: Sequence[str] | Sequence[int] | None) -> None:
    """Check distinct selectors, requiring positive integer IDs for cores."""
    if values is None:
        return
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        msg = f"{name} must be a sequence."
        raise TypeError(msg)
    for value in values:
        if name == "core_ids":
            if isinstance(value, bool) or not isinstance(value, int):
                msg = "core_ids must contain integers."
                raise TypeError(msg)
            if value <= 0:
                msg = "core_ids must be positive."
                raise ValueError(msg)
        else:
            _identifier(name, value)
    if not values or len(set(values)) != len(values):
        msg = f"{name} requires a nonempty sequence without duplicates."
        raise ValueError(msg)


def _selection(
    elements: Sequence[Element] | Literal["all"] | None,
    dataset_id: str | None,
    core_ids: Sequence[int] | None,
    methods: Sequence[str] | None,
) -> Selection:
    """Distinguish optional run defaults from explicitly required products and groups."""
    selection = select_elements(elements, get_args(Element))
    # Workflow declarations already select every applicable family by default.
    required = None if selection == "all" else selection
    selected = required or frozenset[Element](get_args(Element))

    if dataset_id is not None:
        _identifier("dataset_id", dataset_id)
    _sequence("core_ids", core_ids)
    if core_ids and not selected.intersection({"core_images", "tissue_masks", "segmentations", "table"}):
        msg = "core_ids requires a core product."
        raise ValueError(msg)

    _sequence("segmentation_methods", methods)
    if methods and not selected.intersection({"segmentations", "table"}):
        msg = "segmentation_methods requires segmentations or table."
        raise ValueError(msg)
    return Selection(required, dataset_id, tuple(core_ids or ()), tuple(methods or ()))


def _validate_sources(selection: Selection, pipeline: str | None, markers_file: str | Path | None) -> None:
    """Check the requested workflow and restrict marker overrides to products that use a panel."""
    if pipeline is not None:
        _identifier("pipeline", pipeline)
        if pipeline not in ("labsyspharm", "nf_core"):
            msg = "pipeline must be labsyspharm or nf_core."
            raise ValueError(msg)
    if markers_file is not None:
        if not isinstance(markers_file, Path):
            _identifier("markers_file", markers_file)
        if selection.elements and not selection.elements.difference({"segmentations", "tissue_masks"}):
            msg = "markers_file requires an image or table."
            raise ValueError(msg)


def _inspect(
    layout: Layout,
) -> tuple[dict[str, tuple[Raster, MarkerPanel]], list[tuple[int | None, Segmentation, Raster]], MarkerPanel | None]:
    """Return selected images, mask grids and the effective measurement panel.

    The registration establishes native spacing. Backsub changes the panel
    inherited by downstream products. Each TMA crop retains that spacing
    but supplies its own origin and extent for its instance masks.
    """
    images: dict[str, tuple[Raster, MarkerPanel]] = {}
    labels: list[tuple[int | None, Segmentation, Raster]] = []
    if layout.registration is None:
        return images, labels, None

    selected = layout.elements
    panel = (
        read_markers(layout.registration.panel, panel_format=layout.registration.panel_format)
        if layout.registration.panel
        else None
    )
    name = "tma_map" if layout.workflow.tma else "image"
    parent = inspect_image(layout.registration.image, name=name, frame="global", panel=panel)
    if "registered_image" in selected and panel:
        images["registered_image"] = (parent, panel)

    if layout.corrected:
        if layout.corrected.panel:
            reduced = read_markers(layout.corrected.panel, panel_format=layout.corrected.panel_format)
            with reading(MARKERS_CONTEXT, layout.corrected.panel):
                validate_reduction(panel, reduced, nf_core=layout.workflow.pipeline == "nf_core")
            panel = reduced
        else:
            panel = None
        parent = inspect_image(
            layout.corrected.image,
            name=name,
            frame="global",
            panel=panel,
            parent=parent,
            backsub=layout.workflow.pipeline,
        )
        if "background_subtracted_image" in selected and panel:
            images["background_subtracted_image"] = (parent, panel)

    if isinstance(layout.sources, WholeSlide):
        labels.extend((None, mask, inspect_labels(mask.path, parent.grid)) for mask in layout.sources.masks)
    else:
        for core in layout.sources.cores:
            name = f"core_{core.number}"
            crop = inspect_image(core.image, name=name, frame=name, panel=panel, parent=parent)
            if "core_images" in selected and panel:
                images[f"{name}_image"] = (crop, panel)
            labels.extend((core.number, mask, inspect_labels(mask.path, crop.grid)) for mask in core.masks)
    return images, labels, panel


def _region(core: int | None, mask: Segmentation, *, corrected: bool) -> dict[str, JsonValue]:
    """Record the mask compartment and the source of its grid even when the image is omitted."""
    role = "background_subtracted_image" if corrected else "registered_image"
    record: dict[str, JsonValue] = {
        "method": mask.method,
        "mask": mask.name,
        "product": mask.product,
        "compartment": mask.compartment,
        "source": role,
    }
    if core is not None:
        record["core_id"] = core
        record["source"] = f"core_{core}_image"
        record["parent"] = role
    return record


def mcmicro(  # noqa: PLR0913, RUF100 - Explicit public selection and shared raster options.
    path: str | Path,
    *,
    elements: Sequence[Element] | Literal["all"] | None = None,
    dataset_id: str | None = None,
    core_ids: Sequence[int] | None = None,
    segmentation_methods: Sequence[str] | None = None,
    pipeline: Literal["labsyspharm", "nf_core"] | None = None,
    markers_file: str | Path | None = None,
    scale_factors: Sequence[int] | Literal["auto"] = DEFAULT_SCALE_FACTORS,
    chunks: int | tuple[int, int, int] = DEFAULT_CHUNKS,
    path_policy: Literal["strict", "relaxed"] = "strict",
) -> SpatialData:
    """Read one MCMICRO whole slide or tissue microarray with linked MCQuant measurements.

    Select one labsyspharm MCMICRO or nf-core/mcmicro 2.0.0 registration.
    Request ``table`` explicitly if you need MCQuant measurements. The
    default can return a slide without measurements. See the
    :doc:`MCMICRO guide </readers/mcmicro>` for run layouts and panel selection.

    Parameters
    ----------
    path
        Run directory containing ``qc/params.yml`` or an nf-core
        ``pipeline_info/params_*.json`` report.
    elements
        Pass ``"all"`` to discover every applicable workflow product.
        For this reader the default already performs this discovery.
        Products to require. Choose ``registered_image``,
        ``background_subtracted_image``, ``core_images``, ``tissue_masks``,
        ``segmentations`` or ``table``. A table includes the instance masks
        it measures. The default reads registration, declared correction,
        TMA cores and tissue masks, plus available segmentations and tables.
    dataset_id
        Exact registration ID without the TIFF or terminal ``.ome`` suffix.
        Required when several samples are present.
    core_ids
        Positive TMA core numbers. Defaults to all numbered cores.
    segmentation_methods
        Exact method IDs. For nf-core's ``deepcell_mesmer`` directory, pass
        ``("mesmer",)``. For labsyspharm, use the part before the first
        hyphen in each segmentation directory name. Defaults to all methods.
        An explicit table selection requires measured rows for each requested
        core, method or pair.
    pipeline
        Producer family. Defaults to automatic detection. Select one family
        explicitly when both declarations are present.
    markers_file
        Original wide marker CSV, absolute or relative to ``path``. By
        default use ``markers.csv`` or the nf-core prelude report. Backsub
        always uses its own reduced panel.
    scale_factors
        Successive spatial downsampling factors. Use ``()`` for native
        resolution only. The default ``"auto"`` follows the spatial chunks.
    chunks
        Scalar or CYX chunk sizes. The default is ``(1, 1024, 1024)``.
        Labels use the spatial components.
    path_policy
        ``"strict"`` confines dataset artifacts to the run directory.
        ``"relaxed"`` permits staged links to external files.

    Returns
    -------
    SpatialData
        Lazy CYX images retain source dtype. Keys are ``registered_image``,
        ``background_subtracted_image`` and ``core_<n>_image``. Integer YX
        labels use ``core_<n>_tissue_mask`` or ``<method>_<product>_labels``
        with an additional ``core_<n>_`` prefix for TMA instances.
        The eager ``table`` stores float64 CSR means in panel order. Rows
        follow numeric core, lexical method and product, then CSV order.
        Each links one mask instance by ``region`` and uint64 ``CellID``.
        ``attrs["mcmicro"]["regions"]`` records the source product and
        compartment for every emitted instance label.

    Raises
    ------
    TypeError, ValueError
        An option has the wrong type or conflicts with the selection.
    ReaderFormatError, RasterFormatError
        The selected artifacts are inconsistent, missing a required
        measurement, ambiguous or malformed.
    OSError
        A required artifact cannot be opened.

    Warns
    -----
    UserWarning
        If a selected acquisition lacks complete XY calibration and remains in pixels.
        An output name needs sanitizing or Backsub has copied X spacing to Y.

    Notes
    -----
    Keep input TIFFs available until all lazy computations finish. Complete
    registration spacing maps the slide to ``global`` in micrometres. Otherwise
    the slide uses ``image_pixels`` or ``tma_map_pixels``. A core uses ``core_<n>``
    in micrometres or ``core_<n>_pixels``. Tissue masks use independent grids.
    ``spatial_pixels`` stores zero-based XY index centroids. With complete
    calibration on every measured grid, ``spatial`` stores micrometres at
    ``(xy + 0.5) * spacing_xy_um``. Cores retain separate local origins.
    A mask named ``cell`` can contain nuclei under S3segmenter defaults.

    References
    ----------
    - `MCMICRO input and output <https://mcmicro.org/io.html>`_
    - `nf-core/mcmicro 2.0.0 published results
      <https://nf-co.re/mcmicro/2.0.0/docs/output>`_
    - `S3segmenter mask products
      <https://github.com/HMS-IDAC/S3segmenter/blob/1.5.6/S3segmenter.py#L535-L549>`_
    - `MCQuant measurement fields
      <https://github.com/labsyspharm/quantification/blob/1.6.0/mcquant/SingleCellDataExtraction.py>`_

    Examples
    --------
    Read the registered image alone for the nf-core sample ``patient-2``.

    >>> from spatialdata_io import mcmicro
    >>> image = mcmicro("run", elements=("registered_image",))
    >>> list(image.images)
    ['registered_image']

    Include the measured masks and count the objects associated with each mask.

    >>> slide = mcmicro(
    ...     "run", elements=("registered_image", "table"), dataset_id="patient-2", segmentation_methods=("mesmer",)
    ... )
    >>> slide.tables["table"].obs["region"].value_counts().to_dict()
    {'mesmer_nucleus_labels': 1}
    """
    selection = _selection(elements, dataset_id, core_ids, segmentation_methods)
    _validate_sources(selection, pipeline, markers_file)
    options = make_raster_options(scale_factors, chunks)

    layout = discover_layout(
        path,
        selection=selection,
        pipeline=pipeline,
        markers_file=markers_file,
        path_policy=path_policy,
    )
    images, targets, panel = _inspect(layout)

    # Native inspection guarantees integer masks. TIFF storage types are generic.
    sources = [
        Quantification(mask.csv, mask.key, source.grid, cast("np.dtype[np.integer]", source.level.storage.dtype))
        for _, mask, source in targets
        if mask.csv
    ]
    measurements = read_measurements(sources, panel, layout.workflow.quantification) if sources and panel else []
    measured = {m.source.key for m in measurements}
    if selection.elements and "table" in selection.elements:
        groups = {(n, m.method) for n, m, _ in targets if m.key in measured}
        with reading(SourceIdentity("mcmicro", "measurements"), layout.root.path / layout.sample):
            selection.require(groups, "measurements")

    labels = {}
    regions: dict[str, JsonValue] = {}
    for number, mask, source in targets:
        if "segmentations" in layout.elements or mask.key in measured:
            labels[mask.key] = read_labels(source, options)
            regions[mask.key] = _region(number, mask, corrected=layout.corrected is not None)
    if isinstance(layout.sources, Microarray):
        for number, tissue in layout.sources.tissue:
            labels[f"core_{number}_tissue_mask"] = read_mask(tissue, name=f"core_{number}_mask", options=options)

    result = SpatialData(
        images={key: read_image(image, markers.features, options) for key, (image, markers) in images.items()},
        labels=labels,
        tables={"table": build_table(measurements, panel)} if measurements and panel else {},
    )

    grids = [image.grid for image, _ in images.values()]
    grids.extend(source.grid for _, mask, source in targets if mask.key in labels)
    if any(grid.spacing_um is None for grid in grids):
        warn_user(
            "mcmicro: incomplete registered image XY spacing. Uncalibrated grids remain in pixels. "
            "Check OME PhysicalSizeX and PhysicalSizeY in the registration image."
        )

    set_reader_provenance(result.attrs, reader="mcmicro")
    metadata: dict[str, JsonValue] = {
        "pipeline": layout.workflow.pipeline,
        "dataset_id": layout.sample,
        "regions": regions,
    }
    if layout.workflow.revision:
        metadata["revision"] = layout.workflow.revision
    result.attrs["mcmicro"] = metadata
    return result
