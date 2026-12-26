"""Read one MCMICRO sample with explicit image, segmentation and measurement selection.

Registration metadata establishes spacing for corrected images and crops.
Each image retains its own panel in C order. A table request emits
every mask with measured instances, even when the caller omits segmentations.
An explicit segmentation request also retains unmeasured masks.

References
----------
- `MCMICRO pipeline outputs <https://mcmicro.org/io.html>`_
- `nf-core/mcmicro 2.0.0 outputs <https://nf-co.re/mcmicro/2.0.0/docs/output>`_
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast, get_args

from spatialdata import SpatialData

from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS
from spatialdata_io.readers._utils.elements import select_elements
from spatialdata_io.readers._utils.errors import SourceIdentity, reading, warn_user
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.provenance import set_reader_provenance
from spatialdata_io.readers.mcmicro._layout import (
    CORE_PRODUCTS,
    MASK_PRODUCTS,
    PANEL_PRODUCTS,
    Element,
    Layout,
    Microarray,
    Segmentation,
    Selection,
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
from spatialdata_io.readers.mcmicro._schemas import MARKER_NAME, MARKERS_CONTEXT, MarkerPanel, validate_reduction
from spatialdata_io.readers.mcmicro._tables import Quantification, build_table, read_measurements

if TYPE_CHECKING:
    import numpy as np
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.metadata.json import JsonValue
    from spatialdata_io.readers.mcmicro._rasters import ImageGrid


def _identifier(name: str, value: object) -> None:
    """Require a nonblank string while preserving its exact spelling."""
    if not isinstance(value, str):
        msg = f"{name} must be a string."
        raise TypeError(msg)
    if not value.strip():
        msg = f"{name} cannot be blank."
        raise ValueError(msg)


def _sequence[T: (str, int)](name: str, values: Sequence[T] | None) -> tuple[T, ...]:
    """Check distinct selectors, requiring positive integer IDs for cores."""
    if values is None:
        return ()
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        msg = f"{name} must be a sequence."
        raise TypeError(msg)
    items = tuple(values)
    for value in items:
        if name == "core_ids":
            if isinstance(value, bool) or not isinstance(value, int):
                msg = "core_ids must contain integers."
                raise TypeError(msg)
            if value <= 0:
                msg = "core_ids must be positive."
                raise ValueError(msg)
        else:
            _identifier(name, value)
    if not items or len(set(items)) != len(items):
        msg = f"{name} requires a nonempty sequence without duplicates."
        raise ValueError(msg)
    return items


def _selection(
    elements: Sequence[Element] | Literal["all"] | None,
    dataset_id: str | None,
    core_ids: Sequence[int] | None,
    methods: Sequence[str] | None,
) -> Selection:
    """Distinguish optional run defaults from explicitly required products and groups."""
    selection = select_elements(elements, get_args(Element))
    # Workflow declarations already select every applicable family by default.
    required = selection if isinstance(selection, frozenset) else frozenset[Element]()

    if dataset_id is not None:
        _identifier("dataset_id", dataset_id)
    request = Selection(
        required, dataset_id, _sequence("core_ids", core_ids), _sequence("segmentation_methods", methods)
    )
    if request.cores and request.products.isdisjoint(CORE_PRODUCTS):
        msg = "core_ids requires a core product."
        raise ValueError(msg)

    if request.methods and request.products.isdisjoint(MASK_PRODUCTS):
        msg = "segmentation_methods requires segmentations or table."
        raise ValueError(msg)
    return request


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
        if selection.products.isdisjoint(PANEL_PRODUCTS):
            msg = "markers_file requires an image or table."
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class _Inspection:
    """Pair visible images by role or core number with their own panels.

    The final panel also supplies the features for every measured region.
    """

    images: dict[str | int, tuple[Raster, MarkerPanel]]
    targets: dict[Segmentation, Raster]
    panel: MarkerPanel | None
    uncalibrated: bool


def _inspect(layout: Layout) -> _Inspection:
    """Inherit registration spacing and the last full-resolution panel on every crop."""
    selected = layout.selection.products
    images: dict[str | int, tuple[Raster, MarkerPanel]] = {}
    name = "tma_map" if layout.workflow.tma else "image"
    parent = None
    panel = None
    for role, source in (("registered_image", layout.registration), ("background_subtracted_image", layout.corrected)):
        if source is None:
            continue
        original = panel
        panel = read_markers(source.panel, panel_format=source.panel_format) if source.panel else None
        backsub = layout.workflow.pipeline if parent else None
        if backsub and panel:
            with reading(MARKERS_CONTEXT, source.panel):
                validate_reduction(original, panel, nf_core=backsub == "nf_core")
        parent = inspect_image(source.image, name=name, frame="global", panel=panel, parent=parent, backsub=backsub)
        if role in selected and panel:
            images[role] = (parent, panel)

    if parent is None:  # Independent tissue masks need no registered grid.
        return _Inspection({}, {}, None, uncalibrated=False)

    grids: dict[int | None, ImageGrid] = {None: parent.grid}
    if isinstance(layout.sources, Microarray):
        for number, path in layout.sources.cores:
            name = f"core_{number}"
            crop = inspect_image(path, name=name, frame=name, panel=None, parent=parent)
            grids[number] = crop.grid
            if "core_images" in selected and panel:
                images[number] = (crop, panel)

    targets = {mask: inspect_labels(mask.path, grids[mask.core]) for mask in layout.sources.masks}
    return _Inspection(images, targets, panel, uncalibrated=parent.grid.spacing_um is None)


def _channel_fields(panel: MarkerPanel) -> list[tuple[str, str, dict[str, JsonValue]]]:
    """Pair C labels with declared markers and decimal plane identifiers in source order."""
    frame = panel.var
    fields = ("cycle", "cycle_number", "channel_number")
    columns = {key: frame[key].tolist() for key in fields if key in frame}
    rows = []
    for i, (name, marker) in enumerate(zip(panel.features, frame[MARKER_NAME], strict=True)):
        # Wide panels can contain free text even under the cycle and channel headings.
        source: dict[str, JsonValue] = {key: values[i] for key, values in columns.items() if values[i].isdecimal()}
        rows.append((name, marker, source))
    return rows


def _read_images(
    inspected: _Inspection, options: RasterOptions, parent_role: str, elements: dict[str, JsonValue]
) -> dict[str, DataArray | DataTree]:
    """Build lazy images and publish their panels, including crops with an omitted parent."""
    images = {}
    previous = None
    rows: list[tuple[str, str, dict[str, JsonValue]]] = []
    for role, (raster, panel) in inspected.images.items():
        # Consecutive crops share one input panel but own their editable metadata.
        if panel is not previous:
            rows = _channel_fields(panel)
            previous = panel

        channels: list[JsonValue] = []
        for name, marker, source in rows:
            channel: dict[str, JsonValue] = {"name": name, "source_name": marker, "marker": marker}
            if source:
                channel["source"] = source.copy()
            channels.append(channel)

        record: dict[str, JsonValue] = {"channels": channels}
        if isinstance(role, int):
            key = f"core_{role}_image"
            record.update(core_id=str(role), parent_grid_role=parent_role)
        else:
            key = role
        images[key] = read_image(raster, panel.features, options)
        elements[key] = record
    return images


def _mask_record(mask: Segmentation, parent_role: str) -> dict[str, JsonValue]:
    """Describe the measured grid even when the caller omits its image."""
    record: dict[str, JsonValue] = {
        "method": mask.method,
        "compartment": mask.compartment,
        "source": {"mask": mask.name, "product": mask.product},
    }
    if mask.core is None:
        record["grid_role"] = parent_role
    else:
        record["grid_role"] = "core_image"
        record["core_id"] = str(mask.core)
        record["parent_grid_role"] = parent_role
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
        ``attrs["spatialdata_io"]["dataset"]`` identifies the sample and workflow.
        ``attrs["spatialdata_io"]["elements"]`` records each image's channels,
        core identities and the source grid and compartment of each instance mask.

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
        If the reader uses a registration with incomplete XY calibration,
        an output name needs sanitizing or Backsub has copied X spacing to Y.

    Notes
    -----
    Keep input TIFFs available until all lazy computations finish. Complete
    registration spacing maps the slide to ``global`` in micrometres. Otherwise
    the slide uses ``image_pixels`` or ``tma_map_pixels``. A core uses ``core_<n>``
    in micrometres or ``core_<n>_pixels``. Tissue masks use independent grids
    and remain in pixels without a warning if their spacing is incomplete.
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
    >>> products = image.attrs["spatialdata_io"]["elements"]
    >>> [channel["name"] for channel in products["registered_image"]["channels"]]
    ['A', 'B', 'C']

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
        path, selection=selection, pipeline=pipeline, markers_file=markers_file, path_policy=path_policy
    )
    return _read_products(layout, options)


def _read_products(layout: Layout, options: RasterOptions) -> SpatialData:
    """Inspect native grids, retain measured regions and build lazy rasters before linkage."""
    selection = layout.selection
    inspected = _inspect(layout)
    panel = inspected.panel

    # Native inspection guarantees integer masks. TIFF storage types are generic.
    sources = [
        Quantification(mask.csv, mask.key, source.grid, cast("np.dtype[np.integer]", source.level.storage.dtype))
        for mask, source in inspected.targets.items()
        if mask.csv
    ]
    measurements = read_measurements(sources, panel, layout.workflow.quantification) if panel else []
    measured = {m.source.key for m in measurements}
    if "table" in selection.required:
        with reading(SourceIdentity("mcmicro", "measurements"), layout.root.path):
            selection.require((m for m in inspected.targets if m.key in measured), "measurements")

    parent_role = "background_subtracted_image" if layout.corrected else "registered_image"
    elements: dict[str, JsonValue] = {}
    images = _read_images(inspected, options, parent_role, elements)

    labels = {}
    for mask, source in inspected.targets.items():
        if "segmentations" in selection.products or mask.key in measured:
            labels[mask.key] = read_labels(source, options)
            elements[mask.key] = _mask_record(mask, parent_role)

    if isinstance(layout.sources, Microarray):
        for number, tissue in layout.sources.tissue:
            key = f"core_{number}_tissue_mask"
            labels[key] = read_mask(tissue, name=f"core_{number}_mask", options=options)
            elements[key] = {"core_id": str(number)}

    result = SpatialData(
        images=images,
        labels=labels,
        tables={"table": build_table(measurements, panel)} if measurements and panel else {},
    )

    if inspected.uncalibrated:
        warn_user(
            "mcmicro: incomplete registered image XY spacing. Uncalibrated grids remain in pixels. "
            "Check OME PhysicalSizeX and PhysicalSizeY in the registration image."
        )

    workflow: dict[str, JsonValue] = {"pipeline": layout.workflow.pipeline}
    if layout.workflow.revision:
        workflow["revision"] = layout.workflow.revision

    metadata = set_reader_provenance(result.attrs, reader="mcmicro")
    metadata["dataset"] = {"dataset_id": layout.sample, "source": workflow}
    metadata["elements"] = elements
    return result
