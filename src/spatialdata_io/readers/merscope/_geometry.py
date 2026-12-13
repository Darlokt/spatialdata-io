"""Build XY cell footprints and selected source slices from boundary Parquet.

Instrument ``cell_boundaries.parquet`` and VPT ``*_micron_space.parquet`` list
one WKB Polygon or MultiPolygon per row in micrometres. A cell's
footprint is the union of all its slices, so cells absent from z0, holes and
disconnected components survive. A requested z plane keeps its source rows,
including multiple rows for one cell. Both products use the micrometre
``global`` frame and are independent of the selected image planes.
Empty polygons represent unoccupied slices and contribute no geometry.
Each footprint owner and requested plane must have an occupied slice.

Invalid slices follow the invalid-geometry policy per cell: ``"keep"`` returns
the literal components of every slice of that cell as one MultiPolygon
(``geometry_representation == "source_components"``) instead of a union, which
could repair or change it; ``"drop"`` removes the cell; ``"raise"`` fails.
For plane shapes, the policy applies to individual slice rows. Missing,
nonfinite or non-polygonal decoded slices fail under every policy.

References
----------
https://vizgen.github.io/vizgen-postprocessing/output_data_formats/geometry_file_format.html
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import shapely
from shapely.geometry import MultiPolygon
from spatialdata.models import ShapesModel
from spatialdata.transformations import Identity

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError, add_reader_context
from spatialdata_io.readers._utils.geometry.policy import invalid_geometry_mask, raise_invalid_geometries
from spatialdata_io.readers.merscope._schemas import (
    BOUNDARIES,
    GEOMETRY_REPRESENTATION_DTYPE,
    STRING_DTYPE,
    boundary_columns,
    normalize_boundary_ids,
    normalize_boundary_levels,
    normalize_boundary_planes,
    schema_error,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import NDArray

    from spatialdata_io.readers._utils.geometry.policy import InvalidGeometryPolicy
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_SPATIAL_DIMENSIONS = 2
_BOUNDARY_BATCH_ROWS = 4096
_CONTEXT = ReaderErrorContext("merscope", BOUNDARIES)


@dataclass(frozen=True, slots=True)
class CellFootprints:
    """Returned footprints and the complete source population, including dropped cells.

    Use ``shapes.index`` to link retained count rows. Transcript assignments
    still refer to ``source_ids``, even when some footprints were dropped.
    """

    shapes: gpd.GeoDataFrame
    source_ids: pd.Index


@dataclass(frozen=True, slots=True)
class BoundaryProducts:
    """Whole-cell footprints for linkage and independent source shapes by plane."""

    footprints: CellFootprints | None
    planes: dict[int, gpd.GeoDataFrame]


def _decode_slices(wkb: pa.Array, path: ArtifactFile) -> NDArray[np.object_]:
    """Decode finite planar polygons without changing their source topology."""
    try:
        slices = shapely.from_wkb(wkb.to_numpy(zero_copy_only=False))
    except (TypeError, shapely.errors.GEOSException) as error:
        raise ReaderFormatError(
            context=_CONTEXT,
            path=path,
            found="malformed WKB geometry",
            expected="finite planar polygonal WKB slices",
        ) from error
    types = shapely.get_type_id(slices)
    if not (
        (~shapely.is_missing(slices)).all()
        and (shapely.get_coordinate_dimension(slices) == _SPATIAL_DIMENSIONS).all()
        and ((types == shapely.GeometryType.POLYGON) | (types == shapely.GeometryType.MULTIPOLYGON)).all()
        and np.isfinite(shapely.get_coordinates(slices)).all()
    ):
        raise ReaderFormatError(
            context=_CONTEXT,
            path=path,
            found="missing, nonfinite, nonpolygonal or nonplanar geometry",
            expected="finite 2D Polygon or MultiPolygon slices",
        )
    return slices


def _selected_batches(
    source: pq.ParquetFile,
    columns: tuple[str, ...],
    path: ArtifactFile,
    *,
    include_footprints: bool,
    boundary_z_layers: tuple[int, ...] | None,
) -> Iterator[tuple[pa.RecordBatch, pa.Array]]:
    """Keep the original rows needed for the requested products, before WKB decoding.

    Footprints require all planes, including rows without a stack index.
    For slices, ``None`` discovers every indexed plane and ``()`` skips slices.
    For plane products, validate optional physical heights only on the
    requested planes. Null out other heights when the same scan must
    also supply the full footprint population.
    """
    available: set[int] = set()
    selector = pc.SetLookupOptions(pa.array(boundary_z_layers or (), type=pa.uint64()))
    for batch in source.iter_batches(batch_size=_BOUNDARY_BATCH_ROWS, columns=list(columns)):
        planes = normalize_boundary_planes(batch.column("ZIndex"), path)
        if boundary_z_layers:
            available.update(planes.unique().drop_null().to_pylist())
        if include_footprints and "ZLevel" not in columns:
            yield batch, planes
            continue

        mask = planes.is_valid() if boundary_z_layers is None else pc.call_function("is_in", [planes], options=selector)
        if include_footprints:
            # Keep one height slot per footprint row. Mask unrelated heights
            # before conversion so an omitted plane cannot change the result.
            levels = batch.column("ZLevel")
            heights = pc.call_function("if_else", [mask, levels, pa.scalar(None)])
            yield batch.set_column(columns.index("ZLevel"), "ZLevel", heights), planes
        else:
            selected = batch.filter(mask)
            if selected.num_rows:
                yield selected, planes.filter(mask)

    missing = [plane for plane in boundary_z_layers or () if plane not in available]
    if missing:
        raise schema_error(
            path,
            BOUNDARIES,
            found=f"available polygon z layers {sorted(available)}",
            expected=f"polygon z layers {missing}",
        )


def _read_slices(
    path: ArtifactFile, *, include_footprints: bool, boundary_z_layers: tuple[int, ...] | None
) -> gpd.GeoDataFrame:
    """Decode projected batches once into an eager geometry frame in source row order.

    A footprint scan needs every source geometry. Plane-only reads
    keep just the requested rows. The returned frame owns all decoded
    geometry and annotations after the Parquet file closes.
    """
    identifiers: list[pd.Index] = []
    plane_batches: list[pa.Array] = []
    level_batches: list[pa.Array] = []
    geometry_batches: list[NDArray[np.object_]] = []

    try:
        with pq.ParquetFile(path) as source:
            columns = boundary_columns(source.schema_arrow, path, include_z_level=boundary_z_layers != ())
            if not source.metadata.num_rows:
                raise schema_error(
                    path, BOUNDARIES, found="no cell boundaries", expected="a nonempty cell footprint population"
                )
            # Only the footprint read needs space for every row in the source.
            geometry = np.empty(source.metadata.num_rows, dtype=object) if include_footprints else None
            start = 0
            for batch, planes in _selected_batches(
                source, columns, path, include_footprints=include_footprints, boundary_z_layers=boundary_z_layers
            ):
                if boundary_z_layers != ():
                    plane_batches.append(planes)
                if "ZLevel" in columns:
                    level_batches.append(normalize_boundary_levels(batch.column("ZLevel"), path))

                identifiers.append(normalize_boundary_ids(batch, path))
                slices = _decode_slices(batch.column("Geometry"), path)
                if geometry is None:
                    geometry_batches.append(slices)
                else:
                    stop = start + batch.num_rows
                    geometry[start:stop] = slices
                    start = stop
    except (OSError, pa.ArrowException) as error:
        # Parquet access and decoding failures; ReaderFormatError already names the source.
        add_reader_context(error, context=_CONTEXT, path=path)
        raise

    frame = gpd.GeoDataFrame(
        {"EntityID": pd.Series(identifiers[0].append(identifiers[1:]), dtype=STRING_DTYPE)},
        geometry=np.concatenate(geometry_batches) if geometry is None else geometry,
    )
    if plane_batches:
        frame["ZIndex"] = pd.Series(pd.arrays.ArrowExtensionArray(pa.chunked_array(plane_batches)))
    if level_batches:
        frame["ZLevel"] = pd.Series(pd.arrays.ArrowExtensionArray(pa.chunked_array(level_batches)))
    return frame


def _union_footprints(frame: gpd.GeoDataFrame, path: ArtifactFile) -> gpd.GeoDataFrame:
    """Union the slices of each cell in first-appearance order; the union must be valid."""
    try:
        footprints = frame.dissolve(by="EntityID", sort=False)
    except shapely.errors.GEOSException as error:
        raise ReaderFormatError(
            context=_CONTEXT,
            path=path,
            found="footprint union failed",
            expected="a valid nonempty 2D footprint per source cell",
        ) from error
    if (
        footprints.geometry.is_empty.any()
        or not footprints.geometry.is_valid.all()
        or not footprints.geom_type.isin(("Polygon", "MultiPolygon")).all()
    ):
        raise ReaderFormatError(
            context=_CONTEXT,
            path=path,
            found="empty or invalid projected footprints",
            expected="a valid nonempty polygonal union per source cell",
        )
    footprints["geometry_representation"] = pd.Series(
        "union_footprint", index=footprints.index, dtype=GEOMETRY_REPRESENTATION_DTYPE
    )
    return footprints


def _source_components(frame: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Collect every polygon of each cell's slices into one MultiPolygon."""
    # Construct collections, never a topology operation: preserve every source
    # row/component, including overlapping or invalid rings, in source order.
    groups = frame.groupby("EntityID", sort=False).indices
    geometry = frame.geometry.to_numpy()
    components = [MultiPolygon(shapely.get_parts(geometry[rows]).tolist()) for rows in groups.values()]
    # Match the union index dtype so the output does not depend on which cells are invalid.
    index = pd.Index(list(groups), dtype=STRING_DTYPE, name="EntityID")
    result = gpd.GeoDataFrame(geometry=components, index=index)
    result["geometry_representation"] = pd.Series("source_components", index=index, dtype=GEOMETRY_REPRESENTATION_DTYPE)
    return result


def _footprints(
    slices: gpd.GeoDataFrame,
    invalid: NDArray[np.bool_],
    path: ArtifactFile,
    *,
    source_ids: pd.Index,
    policy: InvalidGeometryPolicy,
) -> CellFootprints:
    """Union valid-cell slices and apply whole-cell invalid-geometry semantics.

    One invalid slice affects its whole cell. With ``keep``, preserve all
    components from that cell in source order because union could change
    the invalid topology. Restore the original cell order after combining
    these cells with the valid unions.
    """
    identifiers = pd.Index(slices["EntityID"])
    invalid_ids = identifiers[invalid].unique()
    invalid_cells = source_ids.isin(invalid_ids)
    if policy == "raise":
        raise_invalid_geometries(invalid_cells, source_ids, context=_CONTEXT, path=path)

    retained_ids = source_ids[~invalid_cells] if policy == "drop" else source_ids
    if retained_ids.empty:
        raise ReaderFormatError(
            context=_CONTEXT,
            path=path,
            found="all cell boundaries dropped, leaving an empty element",
            expected="at least one retained cell boundary",
        )

    if invalid_ids.empty:
        footprints = _union_footprints(slices, path)
    else:
        invalid_rows = identifiers.isin(invalid_ids)
        parts: list[gpd.GeoDataFrame] = []
        if len(invalid_ids) < len(source_ids):
            parts.append(_union_footprints(slices.loc[~invalid_rows], path))
        if policy == "keep":
            parts.append(_source_components(slices.loc[invalid_rows]))
        footprints = parts[0] if len(parts) == 1 else gpd.GeoDataFrame(pd.concat(parts), geometry="geometry")

    if not footprints.index.equals(retained_ids):
        footprints = footprints.loc[retained_ids]
    return CellFootprints(ShapesModel.parse(footprints, transformations={"global": Identity()}), source_ids)


def _plane_shapes(
    slices: gpd.GeoDataFrame,
    invalid: NDArray[np.bool_],
    path: ArtifactFile,
    *,
    boundary_z_layers: tuple[int, ...],
    policy: InvalidGeometryPolicy,
) -> dict[int, gpd.GeoDataFrame]:
    """Apply the topology policy per occupied row and preserve source order within each plane."""
    planes: dict[int, gpd.GeoDataFrame] = {}
    rows_by_plane = slices.groupby("ZIndex", sort=False).indices
    for plane in boundary_z_layers:
        plane_rows = rows_by_plane.get(plane)
        if plane_rows is None:
            # Requested planes existed before empty slices were omitted.
            raise schema_error(
                path,
                BOUNDARIES,
                found=f"no occupied outlines at polygon z layer {plane}",
                expected="at least one occupied slice on each requested plane",
            )

        rows = np.asarray(plane_rows)
        if policy == "drop":
            rows = rows[~invalid[rows]]
            if not len(rows):
                raise schema_error(
                    path,
                    BOUNDARIES,
                    found=f"all slices dropped at polygon z layer {plane}",
                    expected="at least one retained slice on each requested plane",
                )

        frame = slices.iloc[rows].reset_index(drop=True)
        planes[plane] = ShapesModel.parse(frame, transformations={"global": Identity()})
    return planes


def _footprint_owners(
    slices: gpd.GeoDataFrame, path: ArtifactFile, *, include_footprints: bool, table_ids: pd.Index | None
) -> pd.Index | None:
    """Check all slice owners and return the original footprint IDs in first-appearance order.

    An owner's first source row can be empty, ahead of other cells' occupied
    slices. Footprint reads therefore establish the full population here.
    Plane-only reads need a subset check only when a table is present.
    """
    if not include_footprints and table_ids is None:
        return None

    owners = pd.Index(slices["EntityID"]).unique()
    if table_ids is not None:
        foreign = owners[~owners.isin(table_ids)]
        missing = table_ids[~table_ids.isin(owners)] if include_footprints else table_ids[:0]
        if len(foreign) or len(missing):
            raise schema_error(
                path,
                BOUNDARIES,
                found=f"different original count and boundary populations, "
                f"foreign owners {foreign[:10].tolist()!r}, missing owners {missing[:10].tolist()!r}",
                expected="identical count and original boundary IDs"
                if include_footprints
                else "selected slice owners belonging to the table",
            )

    return owners if include_footprints else None


def read_boundaries(
    path: ArtifactFile,
    *,
    include_footprints: bool,
    boundary_z_layers: tuple[int, ...] | None,
    policy: InvalidGeometryPolicy,
    table_ids: pd.Index | None = None,
) -> BoundaryProducts:
    """Reconcile owners before discarding empty or invalid slices.

    With a table, footprints must cover its complete population. Selected
    planes may contain a subset. Plane filtering never removes a table row.
    """
    slices = _read_slices(path, include_footprints=include_footprints, boundary_z_layers=boundary_z_layers)
    source_ids = _footprint_owners(slices, path, include_footprints=include_footprints, table_ids=table_ids)

    empty = shapely.is_empty(slices.geometry.to_numpy())
    if empty.any():
        slices = slices.loc[~empty]
        if source_ids is not None:
            unoccupied = source_ids[~source_ids.isin(slices["EntityID"])]
            if len(unoccupied):
                raise schema_error(
                    path,
                    BOUNDARIES,
                    found=f"{len(unoccupied)} cell IDs without occupied slices, e.g. {unoccupied[:10].tolist()!r}",
                    expected="at least one occupied slice for every footprint cell",
                )

    if boundary_z_layers is None:
        # Enumerate occupied source planes before any geometry drops.
        boundary_z_layers = tuple(sorted(int(z) for z in slices["ZIndex"].dropna().unique()))
    invalid = invalid_geometry_mask(slices.geometry.to_numpy())
    footprints = None
    if source_ids is not None:
        footprint_slices = slices[["EntityID", "geometry"]] if boundary_z_layers else slices
        footprints = _footprints(footprint_slices, invalid, path, source_ids=source_ids, policy=policy)
    elif policy == "raise":
        raise_invalid_geometries(invalid, pd.Index(slices["EntityID"]), context=_CONTEXT, path=path)

    planes = (
        _plane_shapes(slices, invalid, path, boundary_z_layers=boundary_z_layers, policy=policy)
        if boundary_z_layers
        else {}
    )
    return BoundaryProducts(footprints, planes)
