"""Build Xenium boundary polygons and cell circles, applying the invalid-geometry policy.

Boundary files list one vertex per row: ``cell_id``, ``vertex_x``, ``vertex_y``
(micrometres) and, from XOA 2.0, ``label_id``. Rows of one polygon are
contiguous and each ring repeats its first vertex. Polygons are simplified for
visualization and are frequently not valid geometries; the masks in
``cells.zarr.zip`` are the exact segmentation.

Each XOA 1.x nucleus shares the mask label of its cell. In later bundles a
cell can own several nuclei, each with a separate polygon-set label. Validate
owners before filtering so a malformed identity cannot disappear with a
dropped ring. Dropping a cell affects its circles, nuclei and table row only.

Vertices are traced through boundary-pixel centres in pixel-index coordinates,
so they lie half a pixel up and left of the corner frame shared by masks, images,
centroids and transcripts. This was measured uniformly on bundles from XOA 1.0.1
to 4.0.0.19. Source vertices are kept; a ``Translation`` of half a pixel registers
them in the ``global`` micrometre frame.

References
----------
- `10x Genomics, Understanding Xenium outputs
  <https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/xoa-output-understanding-outputs>`_
- `10x Genomics, Xenium Zarr arrays and label conventions
  <https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/advanced/xoa-output-zarr>`_
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import shapely
from spatialdata.models import ShapesModel
from spatialdata.transformations import Identity, Translation

from spatialdata_io.readers._utils.csv.header import csv_errors, csv_header
from spatialdata_io.readers._utils.csv.streams import open_csv_stream
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.geometry.policy import invalid_geometry_mask, raise_invalid_geometries
from spatialdata_io.readers.xenium._parquet import open_parquet
from spatialdata_io.readers.xenium._schemas import (
    CELL_ID,
    LABEL_ID,
    VERTICES,
    boundary_columns,
    cast_column,
    id_index,
    normalize_ids,
    require_no_nulls,
    validate_parquet_types,
)

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers._utils.geometry.policy import InvalidGeometryPolicy
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.xenium._cells import CellStore
    from spatialdata_io.readers.xenium._layout import TabularSource, XeniumLayout
    from spatialdata_io.readers.xenium._tables import Cells
    from spatialdata_io.readers.xenium._version import Family

type BoundaryKind = Literal["cell", "nucleus"]

# A LinearRing needs four coordinates including the repeated first vertex. Xenium
# Ranger imports occasionally emit shorter rings.
_MIN_RING_COORDINATES = 4


@dataclass(frozen=True, slots=True)
class Polygons:
    """Source polygons in file order, before the invalid-geometry policy.

    Labels may be unavailable for cell polygons without a native store.
    ``geometries`` is ``None`` where a ring has fewer
    than four coordinates (``degenerate``). ``path`` and ``context`` identify the
    source in later policy and model errors.
    """

    kind: BoundaryKind
    cell_ids: pd.Index
    labels: NDArray[np.uint32] | None
    geometries: NDArray[np.object_]
    degenerate: NDArray[np.bool_]
    path: ArtifactFile
    context: ReaderErrorContext


@dataclass(frozen=True, slots=True)
class _Vertices:
    """Projected vertex rows of one boundary file."""

    ids: pd.Index
    labels: NDArray[np.uint32] | None
    coordinates: NDArray[np.float64]


def _read_vertices(source: TabularSource, context: ReaderErrorContext) -> _Vertices:
    """Project and normalize polygon vertex records from the selected Parquet or CSV artifact.

    Preserve file order and the optional label column. Keep coordinates
    in source micrometres through ring construction so closure checks
    compare the original vertices.
    """
    path, types = source.file, source.types
    if source.kind == "parquet":
        with open_parquet(path, context=context) as parquet:
            schema = parquet.schema_arrow
            columns = boundary_columns(schema.names, path=path, context=context)
            validate_parquet_types(schema, types, path=path, context=context)
            table = parquet.read(columns=list(columns))
    else:
        header = csv_header(path, context=context, compressed=source.kind == "csv_gz")
        columns = boundary_columns(header, path=path, context=context)
        with (
            open_csv_stream(path, context=context, compressed=source.kind == "csv_gz") as stream,
            csv_errors(context=context, path=path),
        ):
            table = pacsv.read_csv(
                stream,
                convert_options=pacsv.ConvertOptions(
                    column_types=types, include_columns=list(columns), null_values=[], strings_can_be_null=False
                ),
            )

    require_no_nulls(table, path=path, context=context)
    ids = id_index(normalize_ids(table[CELL_ID], types.field(CELL_ID).type, path=path, context=context))

    # float32 vertices are exact in the float64 coordinates Shapely uses.
    coordinates = np.column_stack(
        [
            np.asarray(
                cast_column(table[name], types.field(name).type, name, path=path, context=context).to_numpy(),
                dtype=np.float64,
            )
            for name in VERTICES
        ]
    )

    labels = None
    if LABEL_ID in columns:
        kind = types.field(LABEL_ID).type
        labels = np.asarray(cast_column(table[LABEL_ID], kind, LABEL_ID, path=path, context=context).to_numpy())
    return _Vertices(ids, labels, coordinates)


def _runs(vertices: _Vertices, path: Path, context: ReaderErrorContext) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Return the first row and the row count of every polygon, checking contiguity and closure."""

    def error(*, found: str, expected: str) -> ReaderFormatError:
        """Identify this boundary file when its vertex runs are malformed."""
        return ReaderFormatError(context=context, path=path, found=found, expected=expected)

    if not np.isfinite(vertices.coordinates).all():
        raise error(found="nonfinite vertices", expected="finite micrometre vertices")

    # A polygon is one run of equal keys: label_id when present, otherwise cell_id.
    id_codes = vertices.ids.factorize()[0]
    keys = id_codes if vertices.labels is None else vertices.labels
    starts = np.flatnonzero(np.concatenate([[True], keys[1:] != keys[:-1]])) if len(keys) else np.empty(0, np.intp)
    if len(np.unique(keys[starts])) != len(starts):
        raise error(found="interleaved polygon rows", expected="contiguous rows per polygon")

    lengths = np.diff(np.append(starts, len(keys)))
    # A run keyed by cell_id already belongs to one cell. Runs keyed by
    # label_id need a separate check because their rows also name the owner.
    if vertices.labels is not None and (id_codes != np.repeat(id_codes[starts], lengths)).any():
        raise error(found="a polygon spanning several cells", expected="one cell per label_id")
    if not (vertices.coordinates[starts] == vertices.coordinates[starts + lengths - 1]).all():
        raise error(found="open rings", expected="rings repeating their first vertex")
    return starts, lengths


def read_polygons(  # noqa: PLR0913 - The selected boundary and independent sources of identity.
    source: TabularSource,
    family: Family,
    kind: BoundaryKind,
    store: CellStore | None,
    *,
    context: ReaderErrorContext,
    population: pd.Index | None = None,
) -> Polygons:
    """Group contiguous vertex rows into polygons and check them against the cell store.

    Raises
    ------
    ReaderFormatError
        If rows of one polygon are not contiguous, rings are not closed or not
        finite, a ``label_id`` polygon spans several cells, polygon-set nuclei lack
        ``label_id``, labels disagree with ``cells.zarr.zip``, or IDs are unknown.
    """
    path = source.file
    vertices = _read_vertices(source, context)
    if family == "polygon_sets" and kind == "nucleus" and vertices.labels is None:
        raise ReaderFormatError(
            context=context,
            path=path,
            found="nucleus boundaries without label_id (early XOA 2.0 builds)",
            expected="label_id to separate the nuclei of multinucleate cells; omit nucleus_boundaries from elements",
        )

    starts, lengths = _runs(vertices, path, context)
    cell_ids = vertices.ids[starts]
    file_labels = None if vertices.labels is None else vertices.labels[starts]
    if kind == "cell" and not cell_ids.is_unique:
        raise ReaderFormatError(
            context=context, path=path, found="repeated cell polygon IDs", expected="one polygon per cell ID"
        )
    if file_labels is not None and (file_labels == 0).any():
        raise ReaderFormatError(context=context, path=path, found="background label", expected="uint32 labels from 1")

    labels = _polygon_labels(
        family, kind, cell_ids, file_labels, store, population=population, path=path, context=context
    )

    degenerate = lengths < _MIN_RING_COORDINATES
    if degenerate.any():
        geometries = np.full(len(starts), None, dtype=object)
        built = ~degenerate
        if built.any():
            geometries[built] = _polygons(vertices.coordinates[np.repeat(built, lengths)], lengths[built])
    else:
        geometries = _polygons(vertices.coordinates, lengths)

    return Polygons(kind, cell_ids, labels, geometries, degenerate, path, context)


def _polygons(coordinates: NDArray[np.float64], lengths: NDArray[np.intp]) -> NDArray[np.object_]:
    """Build polygon exteriors from contiguous vertices and their ring lengths."""
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    return shapely.from_ragged_array(shapely.GeometryType.POLYGON, coordinates, (offsets, np.arange(len(lengths) + 1)))


def _polygon_labels(  # noqa: PLR0913 - The source identities, available references and error location.
    family: Family,
    kind: BoundaryKind,
    cell_ids: pd.Index,
    labels: NDArray[np.uint32] | None,
    store: CellStore | None,
    *,
    population: pd.Index | None,
    path: Path,
    context: ReaderErrorContext,
) -> NDArray[np.uint32] | None:
    """Resolve mask labels, checking polygon owners against available cell IDs.

    XOA 1.3-1.9 nucleus labels require the native store. For XOA 2.0 and
    later, a nucleus label indexes its own set, whose owner must agree with
    the boundary file when the store is present.
    """
    if store is None:
        if population is not None and not cell_ids.isin(population).all():
            raise ReaderFormatError(
                context=context, path=path, found="unknown cell IDs", expected="owners in the cell population"
            )
        if family == "hex_ids" and kind == "nucleus":
            raise ReaderFormatError(
                context=context,
                path=path,
                found="hexadecimal-ID nuclei without cells.zarr.zip",
                expected="seg_mask_value labels from cells.zarr.zip",
            )
        if family != "integer_ids":
            return labels
        expected = cast_column(
            pa.chunked_array([pa.array(cell_ids)]), pa.uint32(), LABEL_ID, path=path, context=context
        ).to_numpy()
    else:
        rows = store.cell_ids.get_indexer(cell_ids)
        if (rows < 0).any():
            raise ReaderFormatError(
                context=context, path=path, found="cell IDs absent from cells.zarr.zip", expected="known cell IDs"
            )

        if family == "polygon_sets" and kind == "nucleus":
            owners = store.nucleus_cells
            if owners is None:
                raise ReaderFormatError(
                    context=context,
                    path=path,
                    found="no nucleus polygon set in cells.zarr.zip",
                    expected="a nucleus set",
                )
            if labels is None or (labels > len(owners)).any() or not np.array_equal(owners[labels - 1], rows):
                raise ReaderFormatError(
                    context=context,
                    path=path,
                    found="label_id values owned by other cells in cells.zarr.zip",
                    expected="nucleus labels in polygon-set order for the specified cells",
                )
            return labels

        # Both one-to-one families assign the cell mask value to its nucleus.
        expected = store.cell_labels[rows]

    if labels is not None and not np.array_equal(labels, expected):
        raise ReaderFormatError(
            context=context,
            path=path,
            found="label_id values owned by other cells",
            expected="the mask label of each owning cell",
        )
    return expected


def apply_policy(polygons: Polygons, policy: InvalidGeometryPolicy) -> NDArray[np.bool_]:
    """Return which polygons remain; rings too short to build count as invalid entities.

    Raises
    ------
    ReaderFormatError
        Under ``"raise"`` for any invalid or degenerate polygon, and under
        ``"keep"`` for degenerate rings, which cannot be represented.
    """
    built = ~polygons.degenerate
    # Report the identifiers that index the returned element, only when needed.
    identifiers = polygons.labels if polygons.kind == "nucleus" and polygons.labels is not None else polygons.cell_ids
    if policy == "keep":
        if polygons.degenerate.any():
            examples = identifiers[np.flatnonzero(polygons.degenerate)[:10]].tolist()
            raise ReaderFormatError(
                context=polygons.context,
                path=polygons.path,
                found=f"{int(polygons.degenerate.sum())} rings with fewer than four coordinates, e.g. {examples!r}",
                expected="buildable polygons; invalid_geometries='drop' removes them as invalid entities",
            )
        return built

    invalid = polygons.degenerate.copy()
    invalid[built] = invalid_geometry_mask(polygons.geometries[built])
    if policy == "raise" and invalid.any():
        raise_invalid_geometries(invalid, identifiers, context=polygons.context, path=polygons.path)
    return ~invalid


def _parse(frame: gpd.GeoDataFrame, polygons: Polygons, pixel_size: float) -> gpd.GeoDataFrame:
    """Return nonempty shapes registered from pixel centres to the morphology corner frame."""
    if frame.empty:
        raise ReaderFormatError(
            context=polygons.context,
            path=polygons.path,
            found="no polygons to return",
            expected=f"at least one polygon; omit {polygons.kind}_boundaries from elements",
        )
    # Register pixel-index vertices in the corner frame without changing them.
    half = pixel_size / 2
    return ShapesModel.parse(frame, transformations={"global": Translation([half, half], axes=("x", "y"))})


def make_cell_polygons(polygons: Polygons, kept: NDArray[np.bool_], pixel_size: float) -> gpd.GeoDataFrame:
    """Index cell polygons by ``cell_id`` in the registered micrometre frame."""
    index = polygons.cell_ids[kept].rename(CELL_ID)
    frame = gpd.GeoDataFrame(geometry=gpd.GeoSeries(polygons.geometries[kept], index=index))
    return _parse(frame, polygons, pixel_size)


def make_nucleus_polygons(polygons: Polygons, kept: NDArray[np.bool_], pixel_size: float) -> gpd.GeoDataFrame:
    """Index nucleus polygons by nucleus mask label, with their owning ``cell_id``."""
    if polygons.labels is None:
        message = "Nucleus polygons require validated mask labels."
        raise ValueError(message)
    index = pd.Index(polygons.labels[kept], name=LABEL_ID)
    cell_ids = pd.Series(polygons.cell_ids[kept].array, index=index)
    frame = gpd.GeoDataFrame({CELL_ID: cell_ids}, geometry=gpd.GeoSeries(polygons.geometries[kept], index=index))
    return _parse(frame, polygons, pixel_size)


def make_circles(cells: Cells, kept: NDArray[np.bool_] | None) -> gpd.GeoDataFrame:
    """Return circles centred on the reported centroids with area ``cell_area`` in square micrometres."""
    frame = cells.frame if kept is None else cells.frame.iloc[kept]
    centres = frame[["x_centroid", "y_centroid"]].to_numpy(dtype=np.float64)
    radius = np.sqrt(frame["cell_area"].to_numpy(dtype=np.float64) / np.pi)
    index = (cells.ids if kept is None else cells.ids[kept]).rename(CELL_ID)
    geometry = gpd.GeoSeries(shapely.points(centres), index=index)
    frame = gpd.GeoDataFrame({"radius": pd.Series(radius, index=index)}, geometry=geometry)
    return ShapesModel.parse(frame, transformations={"global": Identity()})


def read_shapes(  # noqa: PLR0913 - Shapes share a population, policy and selected sources.
    layout: XeniumLayout,
    store: CellStore | None,
    population: pd.Index | None,
    cells: Cells | None,
    *,
    circles: bool,
    pixel_size: float | None,
    policy: InvalidGeometryPolicy,
) -> tuple[dict[str, gpd.GeoDataFrame], NDArray[np.bool_] | None]:
    """Build selected shapes and return the cell filter for table rows.

    Dropping a cell boundary also removes its circle and nucleus polygons.
    Dropping a nucleus boundary leaves the owning cell intact.
    """
    family = layout.experiment.family
    if pixel_size is None and (layout.cell_boundaries or layout.nucleus_boundaries):
        raise ReaderFormatError(
            context=layout.experiment.context("boundaries"),
            path=layout.root.path,
            found="no pixel_size",
            expected="manifest, mask or morphology pitch for the boundary half-pixel translation",
        )

    elements: dict[str, gpd.GeoDataFrame] = {}
    dropped = pd.Index([])

    if layout.cell_boundaries is not None and pixel_size is not None:
        context = layout.experiment.context("cell boundaries")
        polygons = read_polygons(layout.cell_boundaries, family, "cell", store, population=population, context=context)
        kept = apply_policy(polygons, policy)
        dropped = polygons.cell_ids[~kept]
        elements["cell_boundaries"] = make_cell_polygons(polygons, kept, pixel_size)

    if layout.nucleus_boundaries is not None and pixel_size is not None:
        context = layout.experiment.context("nucleus boundaries")
        nuclei = read_polygons(
            layout.nucleus_boundaries, family, "nucleus", store, population=population, context=context
        )
        # Ranger cells-only imports can declare an empty native nucleus set.
        absent = (
            layout.discover_all
            and store is not None
            and store.nucleus_cells is not None
            and len(store.nucleus_cells) == 0
            and nuclei.cell_ids.empty
        )
        if not absent:
            kept = apply_policy(nuclei, policy) & ~nuclei.cell_ids.isin(dropped)
            elements["nucleus_boundaries"] = make_nucleus_polygons(nuclei, kept, pixel_size)

    keep = ~cells.ids.isin(dropped) if cells is not None and len(dropped) else None
    if circles and cells is not None:
        elements["cell_circles"] = make_circles(cells, keep)

    return elements, keep
