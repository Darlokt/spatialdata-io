"""Build Xenium boundary polygons and cell circles, applying the invalid-geometry policy.

Read vertices eagerly via ``_tabular`` and preserve their order. Index cell
polygons and circles by cell ID and nuclei by mask label.

Notes
-----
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
import shapely
from spatialdata.models import ShapesModel
from spatialdata.transformations import Identity, Translation

from spatialdata_io.readers._utils.errors import ReaderFormatError, add_source_note, reading
from spatialdata_io.readers._utils.geometry.policy import invalid_geometry_mask, raise_invalid_geometries
from spatialdata_io.readers.xenium._schemas import (
    BOUNDARY_REQUIRED,
    CELL_ID,
    LABEL_ID,
    VERTICES,
    cast_column,
    id_index,
    normalize_ids,
    require_no_nulls,
)
from spatialdata_io.readers.xenium._tabular import read_records

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from spatialdata_io.readers._utils.errors import SourceIdentity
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
    context: SourceIdentity


@dataclass(frozen=True, slots=True)
class _Vertices:
    """Projected vertex rows of one boundary file."""

    ids: pd.Index
    labels: NDArray[np.uint32] | None
    coordinates: NDArray[np.float64]


def _read_vertices(source: TabularSource) -> _Vertices:
    """Project and normalize polygon vertex records from the selected Parquet or CSV artifact.

    Preserve file order and the optional label column. Keep coordinates
    in source micrometres through ring construction so closure checks
    compare the original vertices.
    """
    types = source.types
    table = read_records(source, BOUNDARY_REQUIRED, null_values=[])
    require_no_nulls(table)
    ids = id_index(normalize_ids(table[CELL_ID], types.field(CELL_ID).type))

    def numeric(name: str) -> np.ndarray:
        return cast_column(table[name], types.field(name).type, name).to_numpy()

    # Float32 vertices are exact in the float64 coordinates Shapely uses.
    coordinates = np.stack([numeric(name) for name in VERTICES], axis=1, dtype=np.float64)
    labels = numeric(LABEL_ID) if LABEL_ID in table.column_names else None
    return _Vertices(ids, labels, coordinates)


def _runs(
    vertices: _Vertices,
    kind: BoundaryKind,
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Return the first row and the row count of every polygon, checking contiguity and closure."""
    if not np.isfinite(vertices.coordinates).all():
        message = "Expected finite micrometre vertices. Found nonfinite vertices."
        raise ReaderFormatError(message)

    # A polygon is one run of equal keys: label_id when present, otherwise cell_id.
    id_codes, owners = vertices.ids.factorize()
    keys = id_codes if vertices.labels is None else vertices.labels
    starts = np.flatnonzero(np.concatenate([[True], keys[1:] != keys[:-1]])) if len(keys) else np.empty(0, np.intp)
    distinct = len(owners) if vertices.labels is None else len(np.unique(keys[starts]))
    if distinct != len(starts):
        message = "Expected contiguous rows per polygon. Found interleaved polygon rows."
        raise ReaderFormatError(message)

    lengths = np.diff(np.append(starts, len(keys)))
    # A run keyed by cell_id already belongs to one cell. Runs keyed by
    # label_id need a separate check because their rows also name the owner.
    if vertices.labels is not None and (id_codes != np.repeat(id_codes[starts], lengths)).any():
        message = "Expected one cell per label_id. Found a polygon spanning several cells."
        raise ReaderFormatError(message)
    if not (vertices.coordinates[starts] == vertices.coordinates[starts + lengths - 1]).all():
        message = "Expected rings repeating their first vertex. Found open rings."
        raise ReaderFormatError(message)
    if vertices.labels is not None and kind == "cell" and len(owners) != len(starts):
        message = "Expected one polygon per cell ID. Found repeated cell polygon IDs."
        raise ReaderFormatError(message)
    return starts, lengths


def read_polygons(  # noqa: PLR0913 - The selected boundary and independent sources of identity.
    source: TabularSource,
    family: Family,
    kind: BoundaryKind,
    store: CellStore | None,
    *,
    context: SourceIdentity,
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
    with reading(context, path):
        vertices = _read_vertices(source)
        if family == "polygon_sets" and kind == "nucleus" and vertices.labels is None:
            message = (
                "Expected label_id to separate the nuclei of multinucleate cells; omit nucleus_boundaries from "
                "elements. Found nucleus boundaries without label_id (early XOA 2.0 builds)."
            )
            raise ReaderFormatError(message)

        starts, lengths = _runs(vertices, kind)
        cell_ids = vertices.ids[starts]
        file_labels = None if vertices.labels is None else vertices.labels[starts]
        if file_labels is not None and (file_labels == 0).any():
            message = "Expected uint32 labels from 1. Found background label."
            raise ReaderFormatError(message)

        labels = _polygon_labels(
            family,
            kind,
            cell_ids,
            file_labels,
            store,
            population=population,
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
) -> NDArray[np.uint32] | None:
    """Resolve mask labels, checking polygon owners against available cell IDs.

    XOA 1.3-1.9 nucleus labels require the native store. For XOA 2.0 and
    later, a nucleus label indexes its own set, whose owner must agree with
    the boundary file when the store is present.
    """
    if store is None:
        if population is not None and not cell_ids.isin(population).all():
            message = "Expected owners in the cell population. Found unknown cell IDs."
            raise ReaderFormatError(message)
        if family == "hex_ids" and kind == "nucleus":
            message = (
                "Expected seg_mask_value labels from cells.zarr.zip. "
                "Found hexadecimal-ID nuclei without cells.zarr.zip."
            )
            raise ReaderFormatError(message)
        if family != "integer_ids":
            return labels
        expected = cast_column(
            pa.chunked_array([pa.array(cell_ids)]),
            pa.uint32(),
            LABEL_ID,
        ).to_numpy()
    else:
        rows = store.cell_ids.get_indexer(cell_ids)
        if (rows < 0).any():
            message = "Expected known cell IDs. Found cell IDs absent from cells.zarr.zip."
            raise ReaderFormatError(message)

        if family == "polygon_sets" and kind == "nucleus":
            owners = store.nucleus_cells
            if owners is None:
                message = "Expected a nucleus set. Found no nucleus polygon set in cells.zarr.zip."
                raise ReaderFormatError(message)
            if labels is None or (labels > len(owners)).any() or not np.array_equal(owners[labels - 1], rows):
                message = (
                    "Expected nucleus labels in polygon-set order for the specified cells. "
                    "Found label_id values owned by other cells in cells.zarr.zip."
                )
                raise ReaderFormatError(message)
            return labels

        # Both one-to-one families assign the cell mask value to its nucleus.
        expected = store.cell_labels[rows]

    if labels is not None and not np.array_equal(labels, expected):
        message = "Expected the mask label of each owning cell. Found label_id values owned by other cells."
        raise ReaderFormatError(message)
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
    with reading(polygons.context, polygons.path):
        if policy == "keep":
            if polygons.degenerate.any():
                examples = identifiers[np.flatnonzero(polygons.degenerate)[:10]].tolist()
                message = (
                    f"Expected buildable polygons; invalid_geometries='drop' removes them as invalid entities. "
                    f"Found {int(polygons.degenerate.sum())} rings with fewer than four coordinates, e.g. "
                    f"{examples!r}."
                )
                raise ReaderFormatError(message)
            return built

        invalid = polygons.degenerate.copy()
        invalid[built] = invalid_geometry_mask(polygons.geometries[built])
        if policy == "raise" and invalid.any():
            raise_invalid_geometries(invalid, identifiers)
    return ~invalid


def make_polygons(polygons: Polygons, kept: NDArray[np.bool_], pixel_size: float) -> gpd.GeoDataFrame:
    """Index cells by owner and nuclei by mask label, retaining each nucleus's owner."""
    cell_ids = polygons.cell_ids[kept].rename(CELL_ID)
    if polygons.kind == "cell":
        frame = gpd.GeoDataFrame(geometry=polygons.geometries[kept], index=cell_ids)
    else:
        if polygons.labels is None:
            message = "Nucleus polygons require validated mask labels."
            raise ValueError(message)
        index = pd.Index(polygons.labels[kept], name=LABEL_ID)
        frame = gpd.GeoDataFrame({CELL_ID: cell_ids.array}, geometry=polygons.geometries[kept], index=index)

    if frame.empty:
        message = (
            f"Expected at least one polygon; omit {polygons.kind}_boundaries from elements. "
            f"Found no polygons to return."
        )
        failure = ReaderFormatError(message)
        add_source_note(failure, polygons.context, polygons.path)
        raise failure
    # Register pixel-index vertices in the corner frame without changing them.
    half = pixel_size / 2
    return ShapesModel.parse(frame, transformations={"global": Translation([half, half], axes=("x", "y"))})


def make_circles(cells: Cells, kept: NDArray[np.bool_] | None) -> gpd.GeoDataFrame:
    """Return circles centred on the reported centroids with area ``cell_area`` in square micrometres."""
    frame = cells.frame if kept is None else cells.frame.iloc[kept]
    centres = frame[["x_centroid", "y_centroid"]].to_numpy(dtype=np.float64)
    radius = np.sqrt(frame["cell_area"].to_numpy(dtype=np.float64) / np.pi)
    index = (cells.ids if kept is None else cells.ids[kept]).rename(CELL_ID)
    frame = gpd.GeoDataFrame({"radius": radius}, geometry=shapely.points(centres), index=index)
    return ShapesModel.parse(frame, transformations={"global": Identity()})


def read_shapes(  # noqa: PLR0913 - Shapes share a population, policy and selected sources.
    layout: XeniumLayout,
    store: CellStore | None,
    population: pd.Index | None,
    cells: Cells | None,
    *,
    pixel_size: float | None,
    policy: InvalidGeometryPolicy,
) -> tuple[dict[str, gpd.GeoDataFrame], NDArray[np.bool_] | None]:
    """Build selected shapes and return the cell filter for table rows.

    Dropping a cell boundary also removes its circle and nucleus polygons.
    Dropping a nucleus boundary leaves the owning cell intact.
    """
    elements: dict[str, gpd.GeoDataFrame] = {}
    dropped = pd.Index([])
    experiment = layout.experiment

    # Process cells first so a dropped cell also removes all its nuclei.
    for kind, source in (("cell", layout.cell_boundaries), ("nucleus", layout.nucleus_boundaries)):
        if source is None:
            continue
        if pixel_size is None:
            message = (
                "Expected manifest, mask or morphology pitch for the boundary half-pixel translation. "
                "Found no pixel_size."
            )
            failure = ReaderFormatError(message)
            add_source_note(failure, experiment.context("boundaries"), layout.root.path)
            raise failure
        context = experiment.context(f"{kind} boundaries")
        polygons = read_polygons(source, experiment.family, kind, store, population=population, context=context)
        # Ranger cells-only imports can declare an empty native nucleus set.
        if (
            kind == "nucleus"
            and layout.discover_all
            and store is not None
            and store.nucleus_cells is not None
            and len(store.nucleus_cells) == 0
            and polygons.cell_ids.empty
        ):
            continue
        kept = apply_policy(polygons, policy)
        if kind == "cell":
            dropped = polygons.cell_ids[~kept]
        elif len(dropped):
            kept &= ~polygons.cell_ids.isin(dropped)
        elements[f"{kind}_boundaries"] = make_polygons(polygons, kept, pixel_size)

    keep = ~cells.ids.isin(dropped) if cells is not None and len(dropped) else None
    if "cell_circles" in layout.requested and cells is not None:
        elements["cell_circles"] = make_circles(cells, keep)

    return elements, keep
