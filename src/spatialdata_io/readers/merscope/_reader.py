"""Read one Vizgen MERSCOPE region, optionally with a VPT re-segmentation, into SpatialData.

Boundaries, transcripts and cell centroids are natively in micrometres and
always use ``global`` with identity. Mosaics join ``global`` only through the
region's micron-to-mosaic calibration. Without it they stay in
``mosaic_pixels``. A VPT reanalysis replaces the cell population, but
instrument events keep their original assignments when VPT supplies no
reassigned events.

References
----------
https://vizgen.github.io/vizgen-postprocessing/analysis_vignettes/segmentation_heart_dataset_cellpose2.html
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal, get_args

from spatialdata import SpatialData

from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS
from spatialdata_io.readers._utils.elements import select_elements
from spatialdata_io.readers._utils.errors import warn_user
from spatialdata_io.readers._utils.geometry.policy import validate_invalid_geometry_policy
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.provenance import set_reader_provenance
from spatialdata_io.readers.merscope._counts import read_count_schema
from spatialdata_io.readers.merscope._geometry import read_boundaries
from spatialdata_io.readers.merscope._images import read_images
from spatialdata_io.readers.merscope._layout import Element, MerscopeLayout, discover_layout
from spatialdata_io.readers.merscope._tables import build_table, read_cells
from spatialdata_io.readers.merscope._transcripts import build_transcripts, project_transcripts

if TYPE_CHECKING:
    from geopandas import GeoDataFrame

    from spatialdata_io.readers._utils.geometry.policy import InvalidGeometryPolicy
    from spatialdata_io.readers._utils.image.options import RasterOptions


def _validate_identity(slide_id: str | None, region_id: str | None) -> None:
    """Keep acquisition labels literal and exclude paths from published attributes."""
    for name, value in (("slide_id", slide_id), ("region_id", region_id)):
        if value is None:
            continue
        if not isinstance(value, str):
            message = f"{name} must be a string or None."
            raise TypeError(message)
        if not value or any(char in value for char in ("\x00", "/", "\\")):
            message = f"{name} must be nonempty and contain no NUL or path separators."
            raise ValueError(message)


def _validate_z_layers(
    z_layers: Sequence[int], *, parameter: Literal["boundary_z_layers", "mosaic_z_layers"]
) -> tuple[int, ...]:
    """Return the requested unique nonnegative plane indexes in caller order."""
    if isinstance(z_layers, str | bytes) or not isinstance(z_layers, Sequence):
        message = f"{parameter} must be an ordered sequence of nonnegative integer indexes."
        raise TypeError(message)
    planes = tuple(z_layers)
    if any(isinstance(z, bool) or not isinstance(z, int) for z in planes):
        message = f"{parameter} must contain integer indexes."
        raise TypeError(message)
    if not planes or any(z < 0 for z in planes):
        message = f"{parameter} must contain nonnegative integer indexes."
        raise ValueError(message)
    if len(set(planes)) != len(planes):
        message = f"{parameter} cannot contain duplicate indexes."
        raise ValueError(message)
    if parameter == "boundary_z_layers" and any(z >= 2**64 for z in planes):
        message = "boundary_z_layers must contain indexes representable as uint64."
        raise ValueError(message)
    return planes


def _validate_stains(stains: Sequence[str] | None) -> frozenset[str] | None:
    """Normalize the requested channels for discovery."""
    if stains is None:
        return None
    if isinstance(stains, str | bytes) or not isinstance(stains, Sequence):
        message = "stains must be a sequence of stain names or None."
        raise TypeError(message)
    if any(not isinstance(stain, str) for stain in stains):
        message = "stains must contain strings."
        raise TypeError(message)

    selected_stains = frozenset(stains)
    if not selected_stains or "" in selected_stains or len(selected_stains) != len(stains):
        message = "stains must contain one or more unique, nonempty names."
        raise ValueError(message)
    return selected_stains


def _read_products(layout: MerscopeLayout, policy: InvalidGeometryPolicy, options: RasterOptions) -> SpatialData:
    """Retain the complete population for deferred assignment checks, even after footprint drops.

    Only events from the current segmentation can share the table's
    count header and assignment index. Original instrument events loaded
    beside VPT cells use their own feature vocabulary, even if the vendor
    reuses some of the cell identifiers.
    """
    images = {} if layout.images is None else read_images(layout.images, options=options)

    source = layout.transcripts
    events = None
    shared_counts = None
    if source is not None:
        vocabulary = read_count_schema(source.vocabulary)
        events = (source, project_transcripts(source.path), tuple(vocabulary.names[1:]))
        if source.assignment == "current":
            shared_counts = vocabulary

    boundary = layout.boundaries
    cells = None
    if layout.tables is not None:
        cells = read_cells(
            layout.tables,
            layout.acquisition,
            linked=boundary is not None and boundary.footprints,
            shared_counts=shared_counts,
        )
    population = None if cells is None else cells.observations.index

    footprints = None
    shapes: dict[str, GeoDataFrame] = {}
    if boundary is not None:
        geometry = read_boundaries(
            boundary.path,
            include_footprints=boundary.footprints,
            boundary_z_layers=boundary.layers,
            table_ids=population,
            policy=policy,
        )
        footprints = geometry.footprints
        if footprints is not None:
            shapes["cell_boundaries"] = footprints.shapes
            population = footprints.source_ids
        shapes.update((f"cell_boundaries_z{plane}", slices) for plane, slices in geometry.planes.items())

    points = {}
    if events is not None:
        source, projected, features = events
        points["transcripts"] = build_transcripts(
            source,
            projected,
            features=features,
            cell_population=population if source.assignment == "current" else None,
        )

    tables = {} if cells is None else {"table": build_table(cells, footprints)}
    result = SpatialData(images=images, points=points, shapes=shapes, tables=tables)
    result.attrs["merscope"] = layout.metadata()
    set_reader_provenance(result.attrs, reader="merscope")

    if layout.images is not None and layout.images.transform is None:
        warn_user(
            "merscope: missing images/micron_to_mosaic_pixel_transform.csv. Mosaics remain in "
            "mosaic_pixels, separate from the global micrometre frame of vector data."
        )

    if source is not None and source.assignment == "original":
        warn_user(
            "merscope: VPT detected_transcripts.csv is absent. Using instrument transcripts and their "
            "feature vocabulary. Any original_cell_id values refer to the instrument segmentation."
        )

    return result


def _check_available(
    layout: MerscopeLayout, policy: InvalidGeometryPolicy, *, require_mosaics: bool, vpt: bool
) -> None:
    """Require a consumer for explicit filters after discovery."""
    if require_mosaics and layout.images is None:
        message = "Mosaic options require mosaics."
        raise ValueError(message)
    if policy != "keep" and layout.boundaries is None:
        message = "invalid_geometries requires cell boundaries."
        raise ValueError(message)
    if vpt and not (layout.tables or layout.boundaries or layout.transcripts):
        message = "vpt_directory requires a cell or transcript product."
        raise ValueError(message)


def merscope(  # noqa: PLR0913 - Explicit format choices keep the public boundary typed.
    path: str | Path,
    *,
    elements: Sequence[Element] | Literal["all"] | None = None,
    slide_id: str | None = None,
    region_id: str | None = None,
    vpt_directory: str | Path | None = None,
    boundary_z_layers: Sequence[int] | None = None,
    invalid_geometries: Literal["keep", "drop", "raise"] = "keep",
    mosaic_z_layers: Sequence[int] | None = None,
    stains: Sequence[str] | None = None,
    scale_factors: Sequence[int] | Literal["auto"] = DEFAULT_SCALE_FACTORS,
    chunks: int | tuple[int, int, int] = DEFAULT_CHUNKS,
    path_policy: Literal["strict", "relaxed"] = "strict",
) -> SpatialData:
    """Read a Vizgen MERSCOPE region and, optionally, its VPT re-segmentation.

    Start with one instrument region. To use Cellpose, Cellpose2 or Watershed
    re-segmentation, specify a Vizgen Post-processing Tool (VPT) directory.
    Mosaics still come from the instrument region. Only selected products and
    their dependencies are required. See the :doc:`MERSCOPE guide </readers/merscope>`
    for both layouts. File names do not establish a software release.

    Parameters
    ----------
    path
        Region directory of the instrument output.
    elements
        Pass ``"all"`` to discover available products including footprints
        and occupied indexed boundary planes.
        By default require ``table``, ``cell_boundaries`` (all-plane XY
        footprints), ``transcripts`` and ``mosaics``. A nonempty sequence
        replaces these defaults and requires every named product. Include
        ``cell_boundary_slices`` with ``boundary_z_layers`` for source planes.
    slide_id, region_id
        Literal acquisition labels. Default to the resolved instrument
        directory's parent name and basename respectively. Missing components
        and any dependent label are omitted. No path separators or NUL.
    vpt_directory
        Use VPT cell products and reassigned events when present. Resolve
        relative paths against the region. Absolute paths may be anywhere.
        With no reassignment, retain instrument events and their vocabulary.
        Requires at least one product other than mosaics.
    boundary_z_layers
        Required for explicit ``cell_boundary_slices``. With ``elements="all"``,
        omission includes every occupied indexed plane in numeric order. Unique uint64 plane
        indices in output order. Each must contain an occupied slice.
    invalid_geometries
        For footprints, one invalid slice affects the entire cell. The
        default ``"keep"`` collects its source polygons in a MultiPolygon.
        ``"drop"`` removes the footprint and corresponding table row but
        preserves transcript assignments. ``"raise"`` rejects invalid slices.
        For plane shapes the policy applies to each slice independently.
        Every requested shape element must retain an occupied geometry.
        A nondefault policy requires footprints or slices.
    mosaic_z_layers
        Unique nonnegative indices in output order. Defaults to all planes
        in numerical order, independently of boundary selection.
    stains
        Use the exact stain in each mosaic filename, for example ``"DAPI"``
        from ``mosaic_DAPI_z0.tif``. Pass distinct names. Channels follow
        lexical order regardless of request order. Defaults to all stains
        across selected planes. Every plane must have each stain. Both mosaic selectors and
        nondefault raster options require ``mosaics``.
    scale_factors
        Integer factors of at least two, one per generated image pyramid
        level; empty for a single scale.
        The default ``"auto"`` sizes the pyramid from the output chunks.
    chunks
        One positive size for every image axis, or ``(c, y, x)`` sizes.
    path_policy
        ``"strict"`` keeps discovered paths and relative overrides inside the
        dataset. ``"relaxed"`` allows symlinks to external targets. Absolute
        overrides may point elsewhere. Relative paths cannot escape via ``..``.

    Returns
    -------
    spatialdata.SpatialData
        Selected elements with acquisition labels and source roles in
        ``attrs["merscope"]`` (``slide_id``, ``region_id``, their underscore-joined
        ``dataset_id``, ``analysis`` and, when selected, ``segmentation`` and
        ``event_origin``).

        - ``images["mosaic_z<index>"]``: lazy ``(c, y, x)`` mosaic per
          selected plane in the source dtype; channels are the stains in
          lexical order. In ``global`` through the inverse of the
          micron-to-mosaic affine when that file exists, otherwise only in
          ``mosaic_pixels`` (identity).
        - ``points["transcripts"]``: lazy events with float64 ``x``,
          ``y`` (micrometres) and categorical ``gene`` in count-header order,
          plus, when present, float64 ``z_raw`` (the source ``global_z``
          stack position, not a physical depth), uint64 ``fov`` and
          ``barcode_id``, text ``transcript_id``, and the
          text assignment ``cell_id`` (instance key; ``-1`` unassigned) or
          ``original_cell_id`` (instrument events read beside VPT cells).
        - ``shapes["cell_boundaries"]``: one XY footprint per cell, the
          union of its z slices, indexed by text ``EntityID``, with a
          categorical ``geometry_representation`` (``union_footprint`` or
          ``source_components``).
        - ``shapes["cell_boundaries_z<index>"]``: source polygons for
          the requested plane in source row order, with a unique row index,
          exact text ``EntityID``, uint64 ``ZIndex``, and nullable float64
          ``ZLevel`` in micrometres when supplied.
        - ``tables["table"]``: rows in count-file order, features in
          count-header order. ``X`` is a CSR sparse array of gene counts,
          ``obsm["blank"]`` a CSR array of ``Blank-<n>`` controls including ``Blank-0``, named by
          ``uns["blank_names"]``; both float32 through 2**24, otherwise
          float64 through 2**53. ``obsm["spatial"]`` holds float64
          micrometre centroids; ``obs`` holds the cell metadata (``fov`` and
          ``transcript_count`` as nullable uint64), text
          ``EntityID`` and, when available, categorical ``region``, ``slide``
          and ``dataset_id``. Metadata column names that a SpatialData table
          does not accept (``cell type``) are sanitized with a warning
          (``cell_type``; a name that then collides, ignoring letter case,
          gets a ``_1``, ``_2``, ... suffix). The table links to the
          footprints through ``cells_region`` and ``EntityID`` when they
          are returned, otherwise it is unlinked.

        Points and shapes use ``global`` (micrometres) with identity; table
        centroids are in the same frame.

    Raises
    ------
    TypeError
        If an option has the wrong type.
    ValueError
        If an option is invalid or incompatible with the selected products.
    FileNotFoundError, NotADirectoryError, IsADirectoryError
        If a required artifact is missing or has the wrong kind.
    ReaderFormatError
        If an artifact is ambiguous or malformed, the count, metadata and
        footprint cell populations disagree, a requested polygon plane is
        absent or has no occupied slices, a footprint cell has no occupied
        slice, or a value is invalid (for example a count above 2**53).
        Transcript errors, including unknown genes and violations of the
        assignment rules below, surface when a partition is computed.

    Warns
    -----
    UserWarning
        If mosaics lack registration or VPT events fall back to instrument transcripts.
        If cell metadata column names are sanitized.

    Notes
    -----
    Counts, cell metadata and boundaries are eager. Keep the sources available
    until you compute or write the lazy transcripts and mosaics. The returned
    containers belong to the caller.

    Current transcript assignments are checked against the original footprint
    population or, when footprints are omitted, the original table. If neither
    is requested, there is no population to check. Instrument assignments
    retained beside VPT cells use ``original_cell_id`` and refer to the
    instrument segmentation. When reading slices with a table, even empty
    or dropped slices must belong to cells in the original table.

    References
    ----------
    https://vizgen.github.io/vizgen-postprocessing/output_data_formats/geometry_file_format.html
    https://vizgen.github.io/vizgen-postprocessing/output_data_formats/detected_transcripts_format.html

    Examples
    --------
    Use the first two cell IDs in the table to look up their boundaries.

    >>> from spatialdata_io import merscope
    >>> data = merscope("slide/region", elements=("table", "cell_boundaries"))
    >>> ids = data.tables["table"].obs["EntityID"].head(2)
    >>> data.shapes["cell_boundaries"].loc[ids].index.tolist()
    ['1001', '2002']

    Select two stains on one mosaic plane and inspect their channel order.

    >>> mosaics = merscope(
    ...     "slide/region", elements=("mosaics",), mosaic_z_layers=(0,), stains=("DAPI", "Cyto"), scale_factors=()
    ... )
    >>> mosaics.images["mosaic_z0"].c.values.tolist()
    ['Cyto', 'DAPI']
    """
    selection = select_elements(elements, get_args(Element))
    if selection is None:
        selected = frozenset[Element](("table", "cell_boundaries", "transcripts", "mosaics"))
    else:
        selected = frozenset[Element](get_args(Element)) if selection == "all" else selection

    _validate_identity(slide_id, region_id)
    if vpt_directory is not None:
        if not isinstance(vpt_directory, str | Path):
            message = "vpt_directory must be a path or None."
            raise TypeError(message)
        if selected == {"mosaics"}:
            message = "vpt_directory requires a cell or transcript product."
            raise ValueError(message)

    if selection != "all" and ("cell_boundary_slices" in selected) != (boundary_z_layers is not None):
        message = "Select cell_boundary_slices and boundary_z_layers together."
        raise ValueError(message)
    planes = () if boundary_z_layers is None else _validate_z_layers(boundary_z_layers, parameter="boundary_z_layers")
    policy = validate_invalid_geometry_policy(invalid_geometries)
    if policy != "keep" and not planes and "cell_boundaries" not in selected:
        message = "invalid_geometries requires cell_boundaries or cell_boundary_slices."
        raise ValueError(message)

    layers = None if mosaic_z_layers is None else _validate_z_layers(mosaic_z_layers, parameter="mosaic_z_layers")
    channels = _validate_stains(stains)
    options = make_raster_options(scale_factors, chunks)
    require_mosaics = (
        layers is not None
        or channels is not None
        or options.scale_factors != DEFAULT_SCALE_FACTORS
        or options.chunks != DEFAULT_CHUNKS
    )
    if require_mosaics and "mosaics" not in selected:
        message = "mosaic_z_layers, stains and nondefault scale_factors or chunks require mosaics."
        raise ValueError(message)

    layout = discover_layout(
        path,
        elements=selected,
        discover_all=selection == "all",
        slide_id=slide_id,
        region_id=region_id,
        vpt_directory=vpt_directory,
        boundary_z_layers=planes,
        mosaic_z_layers=layers,
        stains=channels,
        path_policy=path_policy,
    )
    if selection == "all":
        _check_available(layout, policy, require_mosaics=require_mosaics, vpt=vpt_directory is not None)
    return _read_products(layout, policy, options)
