"""Convert one library or table between legacy AnnData and SpatialData.

Reader tables reserve ``spatial`` for physical XY. Standalone AnnData uses
that key for the active pixel or physical basis. Every move updates its
declaration on an owned copy. Only centroid export reads spatial targets.

References
----------
- https://squidpy.scverse.org/en/stable/api/squidpy.read.visium.html
- https://squidpy.scverse.org/en/stable/api/squidpy.read.vizgen.html
- https://scanpy.scverse.org/en/stable/api/generated/scanpy.pl.spatial.html
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import pandas as pd
from anndata import AnnData
from spatialdata import SpatialData
from spatialdata.models import PointsModel, TableModel
from spatialdata.transformations import Identity

from spatialdata_io.converters.legacy_anndata._centroids import centroid_coordinates, linked_targets
from spatialdata_io.converters.legacy_anndata._images import has_embedded_images, read_images, select_library
from spatialdata_io.converters.legacy_anndata._schemas import (
    LOCATIONS,
    coordinate_array,
    location_ids,
    observed_frames,
    parse_positions,
    point_coordinates,
    raw_varm,
    store_positions,
    table_linkage,
    validate_in_memory,
)
from spatialdata_io.readers._utils.errors import ReaderErrorContext
from spatialdata_io.readers._utils.table.annotations import constant_categorical
from spatialdata_io.readers._utils.table.linkage import parse_linked_table
from spatialdata_io.readers._utils.table.owned import normalize_owned_anndata

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from spatialdata_io._positions import FixedFrame, PositionsMetadata, RowFrames
    from spatialdata_io.converters.legacy_anndata._images import LegacyLibrary
    from spatialdata_io.readers._utils.table.membership import TableLinkage


@dataclass(frozen=True, slots=True)
class FrameSelection:
    """Bind the destination frame to original row ordinals and an optional stored measurement."""

    frame: str
    units: Literal["micrometer", "pixel", "grid", "unknown"]
    rows: NDArray[np.int64] | None = None
    key: str | None = None
    calibration: str | None = None


def from_legacy_anndata(
    adata: AnnData,
    *,
    library_id: str | None = None,
    library_key: str | None = None,
    coordinate_system_units: Literal["pixel", "micrometer"] | None = None,
    rgb: bool | None = None,
) -> SpatialData:
    """Import a spatial AnnData table and the images from one legacy library.

    Parameters
    ----------
    adata
        In-memory AnnData. Its active ``obsm['spatial']`` contains XY in one
        frame after selection. The input remains unchanged.
    library_id
        Library in ``adata.uns['spatial']`` or, without library metadata,
        a value of ``library_key``. Required for multiple libraries.
    library_key
        Observation column associating rows with libraries. Required when
        choosing among multiple libraries. Only matching rows are imported.
    coordinate_system_units
        Units of undeclared XY. Required without images. Supply ``'pixel'``
        for full-resolution indices or ``'micrometer'`` for physical positions.
        Stored images imply pixels. Existing declarations must agree.
    rgb
        Interpret three/four-channel images as RGB(A) when ``None``. Pass
        ``False`` for arbitrary numerical channels or ``True`` for RGB(A).

    Returns
    -------
    spatialdata.SpatialData
        An independent ``table`` and any images named ``<image>_image``.
        The selected library retains its original pixels and scales. Pixel
        XY moves to ``spatial_pixels``. Verified physical XY stays in ``spatial``.
        Rows with positions link to ``locations`` points via
        ``spatialdata_region`` and ``spatialdata_instance_id``.
        IDs are original zero-based row numbers or the validated IDs from
        a prior locations export.
        Observation names are preserved. Empty tables and tables without
        positions remain unlinked. Expression in ``X`` becomes a CSR sparse
        array. Layers and ``raw`` retain their source storage.

    Raises
    ------
    TypeError
        If input storage, RGB option or consumed image metadata is unsupported.
    ValueError
        If coordinates, declarations, library associations, scale factors or
        generated destinations are malformed, conflicting or ambiguous.

    Notes
    -----
    Images are not resampled. For a legacy scale ``s``, their intrinsic raster
    centres map to legacy pixel indices as ``(intrinsic_xy - 0.5) / s``. Scale
    factors describe relative pixel resolution. Each image requires a
    positive finite ``tissue_<image>_scalef``. Use ``hires`` or ``lowres``
    with ``spot_diameter_fullres`` for spot overlays. Physical coordinates
    with legacy images and segmentation masks are unsupported.

    Examples
    --------
    Import an AnnData object ``adata`` with a single Visium library and a stored
    hires image. See :doc:`working with AnnData </user-guide/spatialdata/legacy_anndata>` for multiple libraries.

    >>> from spatialdata_io.converters.legacy_anndata import from_legacy_anndata
    >>> imported = from_legacy_anndata(adata)
    >>> list(imported.images)
    ['hires_image']
    """
    if rgb is not None and not isinstance(rgb, bool):
        message = "rgb must be a boolean or None."
        raise TypeError(message)
    if coordinate_system_units is not None and (
        not isinstance(coordinate_system_units, str) or coordinate_system_units not in ("pixel", "micrometer")
    ):
        msg = "coordinate_system_units must be 'pixel', 'micrometer' or None."
        raise ValueError(msg)

    validate_in_memory(adata)
    metadata = parse_positions(adata)
    library = select_library(adata, library_id=library_id, library_key=library_key)
    ids = _import_ids(adata, metadata, library.rows)
    selected = adata if library.rows is None else adata[library.rows]
    frame = _import_frame(selected, library, metadata, coordinate_system_units)

    table = _own_library(selected, library.name)
    table.uns.pop(TableModel.ATTRS_KEY, None)
    if "spatial" in table.obsm and metadata["coordinates"]["spatial"]["units"] == "pixel":
        _move(table, metadata, "spatial", "spatial_pixels")
    store_positions(table, metadata)
    images = read_images(table, library, frame=frame, rgb=rgb)

    context = ReaderErrorContext("from_legacy_anndata", "table")
    if ids is None:
        normalize_owned_anndata(table, context=context)
        return SpatialData(tables={"table": table}, images=images)

    key = "spatial" if "spatial" in table.obsm else "spatial_pixels"
    # The import schema verified the active array before making the owned copy.
    coordinates = point_coordinates(cast("np.ndarray", table.obsm[key]))
    points = pd.DataFrame({"x": coordinates[:, 0], "y": coordinates[:, 1]}, index=ids)
    locations = PointsModel.parse(points, transformations={frame: Identity()})

    table.obs[LOCATIONS.region_key] = constant_categorical("locations", table.n_obs)
    table.obs[LOCATIONS.instance_key] = ids
    normalize_owned_anndata(table, context=context)
    table = parse_linked_table(table, LOCATIONS, context=context, expected_instance_ids={"locations": points.index})
    return SpatialData(tables={"table": table}, images=images, points={"locations": locations})


def to_legacy_anndata(
    sdata: SpatialData,
    *,
    table_name: str | None = None,
    coordinate_system: str | None = None,
    position_source: Literal["table", "centroids"] = "table",
    coordinate_system_units: Literal["micrometer", "pixel", "grid"] | None = None,
) -> AnnData:
    """Copy a SpatialData table to AnnData with stored positions or recalculated centroids.

    To use the table directly, access ``sdata.tables[table_name]``. Use this
    function for an independent copy or to export positions after registration.

    Parameters
    ----------
    sdata
        SpatialData containing an in-memory table. The input remains unchanged.
    table_name
        Table to export. You can omit this if there is only one table.
    coordinate_system
        Destination frame. Use the primary spatial snapshot by default or
        infer a unique frame across all declarations if it is absent.
        A frame declared by the table selects its rows in their original order.
        Centroid export to a frame defined only on the linked elements uses
        every row and requires ``coordinate_system_units``.
    position_source
        ``'table'`` preserves stored positions without computing spatial
        elements. ``'centroids'`` derives XY centres from linked Shapes, Labels
        or Points in the selected frame, matching region and instance IDs.
        Each referenced target needs a finite, invertible XY transformation
        to the selected frame. Labels can require a complete raster read and
        Points can require a full coordinate scan.
    coordinate_system_units
        Destination units for ``position_source='centroids'``. Required when
        the table has no declaration for the explicitly named frame. Units
        must agree with existing declarations for the frame. The output
        calibration records any caller-declared micrometre units for a new
        frame.

    Returns
    -------
    anndata.AnnData
        Independent table with a CSR sparse array for ``X`` when present.
        The standalone ``obsm['spatial']`` holds the selected pixel or physical
        XY. Check its units in ``uns['spatialdata_io_positions']``. Replaced
        declared positions move to ``spatial_original``. Unverified positions
        move to ``spatial_source``. Grid centroids use ``spatial_centroids``.
        SpatialData images stay separate. Other layers and ``raw`` retain source storage.

    Raises
    ------
    TypeError
        If options, annotations or array storage are unsupported or lazy.
    ValueError
        If table/frame selection, calibration, coordinates, identifiers or
        preservation destinations are malformed or ambiguous.

    Notes
    -----
    Geometry centroids can differ from vendor cell centres. Stored positions
    stay fixed when you register an image or shape. A shared frame name alone
    cannot establish registration. Embedded images require
    a single library and an unambiguous linked pixel basis for overlays.
    A derived pixel basis alongside native ``spatial_pixels`` is for analysis
    only. Importing it would overwrite the original measurement.

    Examples
    --------
    Export stored cell centres from a SpatialData object ``sdata`` with a linked
    cell table. See :doc:`working with AnnData </user-guide/spatialdata/legacy_anndata>` for centroid export.

    >>> from spatialdata_io.converters.legacy_anndata import to_legacy_anndata
    >>> exported = to_legacy_anndata(sdata, table_name="table")
    >>> exported.obsm["spatial"][:2].tolist()
    [[100.0, 101.0], [200.0, 201.0]]

    After registering the linked cell shapes, export their transformed
    centroids in the global frame. The first two rows still refer to the
    same cells.

    >>> registered = to_legacy_anndata(
    ...     sdata, table_name="table", position_source="centroids", coordinate_system="global"
    ... )
    >>> registered.obsm["spatial"][:2].tolist()
    [[26.0, 8.0], [14.0, 17.0]]
    """
    if not isinstance(position_source, str) or position_source not in ("table", "centroids"):
        message = "position_source must be 'table' or 'centroids'."
        raise ValueError(message)
    if coordinate_system is not None and (not isinstance(coordinate_system, str) or not coordinate_system.strip()):
        message = "coordinate_system must be a nonempty string or None."
        raise TypeError(message)
    if coordinate_system_units is not None:
        if not isinstance(coordinate_system_units, str) or coordinate_system_units not in (
            "micrometer",
            "pixel",
            "grid",
        ):
            message = "coordinate_system_units must be 'micrometer', 'pixel', 'grid' or None."
            raise ValueError(message)
        if position_source != "centroids":
            message = "coordinate_system_units is supported only with position_source='centroids'."
            raise ValueError(message)

    source = _table(sdata, table_name)
    validate_in_memory(source)
    metadata = parse_positions(source)
    centroids = position_source == "centroids"
    selection = _frame_selection(
        source, metadata, coordinate_system, units=coordinate_system_units, centroids=centroids
    )
    return _export_table(sdata, source, metadata, selection, centroids=centroids)


def _own_library(selected: AnnData, name: str | None) -> AnnData:
    """Copy the selected observations without copying other libraries' pixel buffers."""
    libraries = selected.uns.get("spatial", {})
    if name is None or len(libraries) <= 1:
        return selected.copy()

    # Observation slicing leaves uns intact. Filter it before the deep copy.
    uns = dict(selected.uns)
    uns["spatial"] = {name: libraries[name]}
    # Compatibility TODO (AnnData)
    # Pass the Raw copy directly once all supported constructors type it as an input (0.14+).
    raw = None if selected.raw is None else selected.raw.copy()
    # In-memory validation established that both annotation frames are pandas.
    table = AnnData(
        obs=cast("pd.DataFrame", selected.obs).copy(),
        var=cast("pd.DataFrame", selected.var).copy(),
        uns=deepcopy(uns),
        raw=None if raw is None else {"X": raw.X, "var": raw.var, "varm": raw_varm(raw)},
    )
    # AnnData 0.13 includes X in layers[None]. Copying both would duplicate X.
    table.layers.update(selected.layers.copy())
    table.obsm.update(selected.obsm.copy())
    table.varm.update(selected.varm.copy())
    table.obsp.update(selected.obsp.copy())
    table.varp.update(selected.varp.copy())
    return table


def _legacy_position(prefix: str, units: Literal["micrometer", "pixel"] | None, *, has_images: bool) -> FixedFrame:
    """Name an acquisition-local frame and record the evidence for physical units."""
    if units is None:
        if not has_images:
            msg = "Undeclared XY without images requires coordinate_system_units='pixel' or 'micrometer'."
            raise ValueError(msg)
        units = "pixel"
    physical = units == "micrometer"
    frame = f"{prefix}_um" if physical else f"{prefix}_pixels"
    description: FixedFrame = {
        "axes": ["x", "y"],
        "units": units,
        "frame": frame,
        "position": "legacy_physical_location" if physical else "legacy_full_resolution_pixel_index",
    }
    if physical:
        description["calibration"] = {frame: "Caller declared coordinate_system_units='micrometer'."}
    return description


def _import_frame(
    selected: AnnData,
    library: LegacyLibrary,
    metadata: PositionsMetadata,
    units: Literal["micrometer", "pixel"] | None,
) -> str:
    """Establish one frame from the selected rows, a legacy preview grid or explicit units."""
    prefix = f"legacy_{library.name}" if library.name is not None else "legacy"
    if "spatial" not in selected.obsm:
        if units is not None:
            msg = "coordinate_system_units requires obsm['spatial']."
            raise ValueError(msg)
        return f"{prefix}_pixels"

    description = metadata["coordinates"].get("spatial")
    if description is None:
        coordinate_array(selected, "spatial")
        description = _legacy_position(prefix, units, has_images=bool(library.images))
        metadata["coordinates"]["spatial"] = description
    elif units is not None and description["units"] != units:
        msg = "coordinate_system_units conflicts with the declared spatial units."
        raise ValueError(msg)

    if description["units"] == "pixel":
        _require_free(selected, "spatial_pixels")
    elif description["units"] != "micrometer":
        msg = "Legacy spatial positions must declare pixel or micrometer units."
        raise ValueError(msg)
    elif library.images:
        msg = "Physical spatial positions with legacy images require an established physical image mapping."
        raise ValueError(msg)

    frames = observed_frames(selected, description)
    if not frames and not library.images:
        return f"{prefix}_empty"
    if len(frames) != 1:
        msg = f"Selected observations do not establish an image frame or single location frame: {frames!r}."
        raise ValueError(msg)
    return frames[0]


def _import_ids(
    source: AnnData, metadata: PositionsMetadata, rows: NDArray[np.int64] | None
) -> NDArray[np.int64] | None:
    """Validate original location IDs before subsetting or use original row ordinals."""
    if not source.n_obs or "spatial" not in source.obsm:
        return None

    attrs = source.uns.get(TableModel.ATTRS_KEY)
    reserved_link = isinstance(attrs, dict) and (
        attrs.get("region_key") == LOCATIONS.region_key or attrs.get("instance_key") == LOCATIONS.instance_key
    )
    if reserved_link or LOCATIONS.region_key in source.obs or LOCATIONS.instance_key in source.obs:
        if TableModel.ATTRS_KEY not in source.uns or "spatial" not in metadata["coordinates"]:
            msg = "Reserved spatialdata_region/spatialdata_instance_id columns are occupied."
            raise ValueError(msg)
        ids = location_ids(source, table_linkage(source))
        return ids if rows is None else ids[rows]

    return np.arange(source.n_obs, dtype=np.int64) if rows is None else rows


def _frame_rows(table: AnnData, description: FixedFrame | RowFrames, frame: str) -> NDArray[np.int64] | None:
    """Use None for the complete population, including a constant row-frame column."""
    if "frame_key" not in description:
        return None
    mask = table.obs[description["frame_key"]].eq(frame).to_numpy(dtype=bool)
    return None if mask.all() else np.flatnonzero(mask)


def _default_frame(frames: dict[str, tuple[str, ...]]) -> str | None:
    """Prefer the primary snapshot and require one observed frame."""
    candidates = set(frames["spatial"]) if "spatial" in frames else {f for values in frames.values() for f in values}
    if not candidates:
        return None
    if len(candidates) != 1:
        msg = f"Select coordinate_system explicitly for observation frames {sorted(candidates)!r}."
        raise ValueError(msg)
    return candidates.pop()


def _frame_selection(
    table: AnnData,
    metadata: PositionsMetadata,
    frame: str | None,
    *,
    units: Literal["micrometer", "pixel", "grid"] | None,
    centroids: bool,
) -> FrameSelection | None:
    """Resolve a population independently of embedding order or storage format.

    A primary snapshot determines the default frame. With no primary,
    all declared snapshots must agree on one frame. Centroids need that
    population but do not require a choice between stored measurements.
    """
    descriptions = metadata["coordinates"]
    frames = {key: observed_frames(table, desc) for key, desc in descriptions.items()}
    frame = frame if frame is not None else _default_frame(frames)
    if frame is None:
        return None

    matches = {key: descriptions[key] for key, values in frames.items() if frame in values}
    if not matches:
        if units is None:
            msg = (
                f"No table position declaration establishes coordinate_system {frame!r}. "
                "For centroid export in a new frame, pass coordinate_system_units."
            )
            raise ValueError(msg)
        evidence = "Caller declared coordinate_system_units='micrometer'." if units == "micrometer" else None
        return FrameSelection(frame, units, calibration=evidence)

    key = None
    if not centroids:
        if len(matches) > 1 and "spatial" not in matches:
            msg = f"Ambiguous stored coordinates in {frame!r}: {sorted(matches)!r}."
            raise ValueError(msg)
        key = "spatial" if "spatial" in matches else next(iter(matches))
    return _declared_frame(table, matches, frame, units, key)


def _declared_frame(
    table: AnnData,
    matches: dict[str, FixedFrame | RowFrames],
    frame: str,
    units: Literal["micrometer", "pixel", "grid"] | None,
    key: str | None,
) -> FrameSelection:
    """Require every declaration of a frame to describe the same population and calibration."""
    declarations = iter(matches.values())
    first = next(declarations)
    rows = _frame_rows(table, first, frame)
    calibration = first.get("calibration", {}).get(frame)
    if units is not None and units != first["units"]:
        msg = f"Conflicting position units for coordinate_system {frame!r}."
        raise ValueError(msg)

    for desc in declarations:
        if desc["units"] != first["units"]:
            msg = f"Conflicting position units for coordinate_system {frame!r}."
            raise ValueError(msg)
        if desc.get("calibration", {}).get(frame) != calibration:
            msg = f"Conflicting calibration for coordinate_system {frame!r}."
            raise ValueError(msg)
        other = _frame_rows(table, desc, frame)
        if rows is not other and (rows is None or other is None or not np.array_equal(rows, other)):
            msg = f"Conflicting row populations for coordinate_system {frame!r}."
            raise ValueError(msg)

    return FrameSelection(frame, first["units"], rows, key, calibration)


def _table(sdata: SpatialData, name: str | None) -> AnnData:
    """Borrow an explicitly named table or the only table in the dataset."""
    if name is None:
        if len(sdata.tables) != 1:
            message = "Specify table_name when SpatialData does not contain exactly one table."
            raise ValueError(message)
        name = next(iter(sdata.tables))
    if not isinstance(name, str) or not name or name not in sdata.tables:
        message = f"Unknown table_name {name!r}; available tables are {tuple(sdata.tables)!r}."
        raise ValueError(message)
    return sdata.tables[name]


def _validate_overlay(
    table: AnnData, metadata: PositionsMetadata, selection: FrameSelection | None, link: TableLinkage | None
) -> None:
    """Require a single pixel measurement linking the selected rows to the embedded previews."""
    if not has_embedded_images(table):
        return
    descriptions = metadata["coordinates"]
    if selection is None and "spatial" not in table.obsm and not descriptions and link is None:
        return

    pixels = [key for key, desc in descriptions.items() if desc["units"] == "pixel"]
    if (
        selection is None
        or selection.units != "pixel"
        or pixels != ["spatial_pixels"]
        or selection.frame not in observed_frames(table, descriptions["spatial_pixels"])
        or (table.n_obs and link != LOCATIONS)
    ):
        msg = "Embedded images require one declared spatial_pixels basis in the linked locations frame."
        raise ValueError(msg)


def _require_free(table: AnnData, key: str) -> None:
    """Reject collisions before copying observations or scanning linked targets."""
    if key in table.obsm:
        msg = f"Cannot preserve positions: destination obsm[{key!r}] is occupied."
        raise ValueError(msg)


def _preservation_key(table: AnnData, metadata: PositionsMetadata, selection: FrameSelection | None) -> str | None:
    """Choose where to retain an existing basis when the export changes its meaning."""
    if "spatial" not in table.obsm:
        return None
    primary = metadata["coordinates"].get("spatial")
    if primary is None or primary["units"] == "unknown":
        return "spatial_source"
    if primary["units"] == "grid":
        return "spatial_grid"
    if selection is None or selection.key == "spatial":
        return None
    return "spatial_original"


def _move(table: AnnData, metadata: PositionsMetadata, source: str, destination: str) -> None:
    """Move a snapshot together with its declaration on the owned table."""
    table.obsm[destination] = table.obsm.pop(source)
    descriptions = metadata["coordinates"]
    if source in descriptions:
        descriptions[destination] = descriptions.pop(source)


def _derive_positions(
    sdata: SpatialData, table: AnnData, metadata: PositionsMetadata, selection: FrameSelection, link: TableLinkage
) -> None:
    """Measure linked targets in table order and record the origin of the new snapshot."""
    targets = linked_targets(sdata, table, link)
    coordinates = centroid_coordinates(targets, frame=selection.frame, n_obs=table.n_obs)
    destination = "spatial_centroids" if selection.units == "grid" else "spatial"
    derived: FixedFrame = {
        "axes": ["x", "y"],
        "units": selection.units,
        "frame": selection.frame,
        "position": f"linked_element_centroid: {', '.join(target.name for target in targets)}",
    }
    if selection.calibration is not None:
        derived["calibration"] = {selection.frame: selection.calibration}
    table.obsm[destination] = coordinates
    metadata["coordinates"][destination] = derived


def _finalize_link(table: AnnData, link: TableLinkage | None) -> None:
    """Restrict the copied declaration to regions still represented in the selected rows."""
    if link is None:
        return
    if not table.n_obs or (link == LOCATIONS and "spatial" not in table.obsm):
        table.uns.pop(TableModel.ATTRS_KEY)
        return
    present = set(table.obs[link.region_key].unique())
    regions = [name for name in link.regions if name in present]
    table.uns[TableModel.ATTRS_KEY]["region"] = regions[0] if len(regions) == 1 else regions


def _export_table(
    sdata: SpatialData,
    source: AnnData,
    metadata: PositionsMetadata,
    selection: FrameSelection | None,
    *,
    centroids: bool,
) -> AnnData:
    """Plan all moves on borrowed data, then apply them once to the selected copy."""
    link = table_linkage(source) if TableModel.ATTRS_KEY in source.uns else None
    if link == LOCATIONS:
        location_ids(source, link)
    _validate_overlay(source, metadata, selection, link)

    preserve = _preservation_key(source, metadata, selection)
    if preserve is not None:
        _require_free(source, preserve)
    if centroids:
        if selection is None or link is None:
            msg = "Centroid export requires an established coordinate frame and spatialdata_attrs linkage."
            raise ValueError(msg)
        if selection.units == "unknown":
            msg = "Centroid export requires a physical, pixel or grid frame; units are unknown."
            raise ValueError(msg)
        if selection.units == "grid":
            _require_free(source, "spatial_centroids")

    rows = selection.rows if selection is not None else None
    table = source.copy() if rows is None else source[rows].copy()
    if preserve is not None:
        _move(table, metadata, "spatial", preserve)
    if centroids and selection is not None and link is not None:
        _derive_positions(sdata, table, metadata, selection, link)
    elif (
        selection is not None and selection.units in ("pixel", "micrometer") and selection.key not in (None, "spatial")
    ):
        _move(table, metadata, selection.key, "spatial")

    store_positions(table, metadata)
    _finalize_link(table, link)
    return normalize_owned_anndata(table)
