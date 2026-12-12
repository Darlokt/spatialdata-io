"""Decode full-resolution Atera outlines and register them to the masks.

The root ``polygon_set_names`` maps a role such as ``cell`` to a numbered
``polygon_sets/{k}`` group. Each row has padded float32 ``vertices`` in XY
micrometres, a ``num_vertices`` count including the closing vertex, a
zero-based owning ``cell_index`` and a ``method`` code indexing the root
``segmentation_methods``. Native rows are read in batches. Zero vertices
indicate an absent outline and leave other row ordinals intact.

A cell shape is indexed by the packed ID at ``cell_index`` and its mask label
is ``cell_index + 1``. A nucleus shape uses its own row ordinal plus one and
carries its parent cell ID. The native cell set has one source record per
cell, including zero-vertex placeholders.

On the native 6.3 example, the nonclosing vertices land on their own mask
labels after a positive half-pixel translation in X and Y. Apply that
empirical registration as a transform and preserve the source XY. The outlines
represent a simplified segmentation for visualization. The masks retain the
original pixel labels.

References
----------
- `10x Genomics, Cell segmentation Zarr output
  <https://www.10xgenomics.com/support/jp/software/atera-onboard-analysis/latest/analysis/output-zarr-cell>`_
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
import shapely
from geopandas import GeoDataFrame
from spatialdata.models import ShapesModel
from spatialdata.transformations import Translation

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.geometry.policy import invalid_geometry_mask, raise_invalid_geometries
from spatialdata_io.readers.atera._archive import array, group_at

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from zarr import Array, Group
    from zarr.core.metadata import ArrayMetadata

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_MIN_RING_VERTICES = 4
_VERTEX_RANK = 2
_COORDINATE_BATCH_BYTES = 16 * 2**20
_MAX_ORDINAL = np.iinfo(np.uint32).max


@dataclass(frozen=True, slots=True)
class BoundarySource:
    """Validated shape roles, methods and mask spacing of one cells archive."""

    path: ArtifactFile
    version: str
    names: tuple[str, ...]
    methods: tuple[str, ...]
    pixel_sizes: tuple[float, float]

    @classmethod
    def from_group(
        cls, group: Group, *, artifact: ArtifactFile, version: str, pixel_sizes: tuple[float, float]
    ) -> BoundarySource:
        """Read the root-level strings shared by selected boundary sets."""
        context = ReaderErrorContext("atera", "polygon sets", version)
        names = _unique_strings(group, "polygon_set_names", artifact, context)
        methods = _unique_strings(group, "segmentation_methods", artifact, context)
        return cls(artifact, version, names, methods, pixel_sizes)


@dataclass(frozen=True, slots=True)
class _PolygonArrays:
    """Aligned arrays of one polygon set while its archive is open."""

    vertices: Array[ArrayMetadata]
    counts: Array[ArrayMetadata]
    owners: Array[ArrayMetadata]
    methods: Array[ArrayMetadata]


def _unique_strings(group: Group, key: str, artifact: ArtifactFile, context: ReaderErrorContext) -> tuple[str, ...]:
    """Read an ordered vocabulary of distinct, nonempty names from the polygon metadata."""
    raw = group.attrs.get(key)
    values = tuple(item for item in raw if isinstance(item, str) and item) if isinstance(raw, list) else ()
    if not isinstance(raw, list) or not values or len(values) != len(raw) or len(values) != len(set(values)):
        raise ReaderFormatError(
            context=context,
            path=artifact,
            expected=f"{key} to list unique, nonempty names",
            found=f"{key}={raw!r}",
        )
    return values


def _decode(
    vertices: NDArray[np.float32],
    counts: NDArray[np.int32],
    *,
    source: BoundarySource,
    context: ReaderErrorContext,
    start: int,
) -> NDArray[np.object_]:
    """Strip inactive padding and construct Shapely polygons from finite, closed XY rings."""
    pairs = vertices.reshape(len(counts), -1, 2)
    coords = pairs[np.arange(pairs.shape[1])[None, :] < counts[:, None]]
    if not np.isfinite(coords).all():
        raise ReaderFormatError(
            context=context,
            path=source.path,
            expected="finite active polygon vertices",
            found=f"a nonfinite vertex in the batch starting at row {start}",
        )
    if not np.array_equal(pairs[:, 0], pairs[np.arange(len(counts)), counts - 1]):
        raise ReaderFormatError(
            context=context,
            path=source.path,
            expected="each active polygon ring to repeat its first XY vertex at the end",
            found=f"an unclosed ring in the batch starting at row {start}",
        )

    ring_offsets = np.empty(len(counts) + 1, dtype=np.int64)
    ring_offsets[0] = 0
    np.cumsum(counts, dtype=np.int64, out=ring_offsets[1:])
    polygon_offsets = np.arange(len(counts) + 1, dtype=np.int64)
    return shapely.from_ragged_array(shapely.GeometryType.POLYGON, coords, (ring_offsets, polygon_offsets))


def _polygon_arrays(polygons: Group, source: BoundarySource, context: ReaderErrorContext) -> _PolygonArrays:
    """Validate that the padded vertex matrix and its three annotations share a polygon row axis.

    Inspect shapes and dtypes while the archive is open. The vertex
    width counts individual values in XY pairs. The row count bounds
    the largest one-based label, including empty polygon records.
    """
    vertices = array(polygons, "vertices")
    counts = array(polygons, "num_vertices")
    owners = array(polygons, "cell_index")
    methods = array(polygons, "method")

    if (
        vertices.ndim != _VERTEX_RANK
        or np.dtype(vertices.dtype) != np.float32
        or not vertices.shape[1]
        or vertices.shape[1] % 2
    ):
        raise ReaderFormatError(
            context=context,
            path=source.path,
            expected="float32 vertices in a matrix of padded XY pairs",
            found=f"vertices with shape {vertices.shape} and dtype {vertices.dtype}",
        )

    rows = vertices.shape[0]
    if rows > _MAX_ORDINAL:
        raise ReaderFormatError(
            context=context, path=source.path, expected="polygon ordinals representable as uint32", found=f"{rows} rows"
        )

    for column, dtype in ((counts, np.int32), (owners, np.uint32), (methods, np.uint32)):
        if column.shape != (rows,) or np.dtype(column.dtype) != dtype:
            raise ReaderFormatError(
                context=context,
                path=source.path,
                expected=f"shape ({rows},) and dtype {np.dtype(dtype)}",
                found=f"{column.path} with shape {column.shape} and dtype {column.dtype}",
            )
    return _PolygonArrays(vertices, counts, owners, methods)


def _polygon_set(group: Group, source: BoundarySource, kind: str, context: ReaderErrorContext) -> Group:
    """Resolve the numbered polygon group by its declared cell or nucleus role."""
    try:
        set_index = source.names.index(kind)
    except ValueError as error:
        raise ReaderFormatError(
            context=context, path=source.path, expected=f"a {kind!r} polygon set", found=repr(source.names)
        ) from error
    return group_at(group, f"polygon_sets/{set_index}")


def read_boundaries(
    group: Group,
    source: BoundarySource,
    *,
    kind: Literal["cell", "nucleus"],
    cell_ids: pd.Index,
    policy: Literal["keep", "drop", "raise"],
) -> GeoDataFrame:
    """Build the selected shapes from bounded batches of full-resolution rings.

    Check every owner, including rows with no outline. Cells follow
    mask order. A nucleus retains its one-based source label even when
    other nuclei lack outlines or fail the geometry policy. Several
    nuclei may refer to a single packed cell ID.
    """
    context = ReaderErrorContext("atera", f"{kind} boundaries", source.version)
    polygons = _polygon_set(group, source, kind, context)
    arrays = _polygon_arrays(polygons, source, context)
    rows, width = arrays.vertices.shape

    if kind == "cell" and rows != len(cell_ids):
        raise ReaderFormatError(
            context=context,
            path=source.path,
            expected="a source polygon record for every cell",
            found=f"{rows} records for {len(cell_ids)} cells",
        )

    geometry = np.empty(rows, dtype=np.object_)
    owner_rows = np.empty(rows, dtype=np.uint32)
    codes = np.empty(rows, dtype=np.uint32)
    labels = np.empty(rows, dtype=np.uint32) if kind == "nucleus" else None
    # Align to native vertex row chunks where the coordinate batch budget permits.
    batch_rows = min(
        arrays.vertices.chunks[0], max(1, _COORDINATE_BATCH_BYTES // (width * np.dtype(np.float32).itemsize))
    )
    size = 0
    for start in range(0, rows, batch_rows):
        stop = min(start + batch_rows, rows)
        batch_counts = np.asarray(arrays.counts[start:stop], dtype=np.int32)
        batch_owners = np.asarray(arrays.owners[start:stop], dtype=np.uint32)
        if kind == "cell":
            check_cell_order(batch_owners, start, source, context)
        elif (batch_owners >= len(cell_ids)).any():
            raise ReaderFormatError(
                context=context,
                path=source.path,
                expected=f"cell_index to refer to one of {len(cell_ids)} cells",
                found=f"an out-of-range owner in the batch starting at row {start}",
            )

        # A zero count marks an absent outline but still occupies a source ordinal.
        present = batch_counts != 0
        if not present.any():
            continue
        active_counts = batch_counts[present]
        if (active_counts < _MIN_RING_VERTICES).any() or (active_counts > width // 2).any():
            raise ReaderFormatError(
                context=context,
                path=source.path,
                expected=f"num_vertices to be zero or between {_MIN_RING_VERTICES} and {width // 2}",
                found=f"an unrepresentable ring in the batch starting at row {start}",
            )

        active_codes = np.asarray(arrays.methods[start:stop], dtype=np.uint32)[present]
        if (active_codes >= len(source.methods)).any():
            raise ReaderFormatError(
                context=context,
                path=source.path,
                expected="method codes indexing segmentation_methods",
                found=f"an out-of-range code in the batch starting at row {start}",
            )

        target = slice(size, size + len(active_counts))
        batch_vertices = np.asarray(arrays.vertices[start:stop], dtype=np.float32)
        active_vertices = batch_vertices if present.all() else batch_vertices[present]
        geometry[target] = _decode(active_vertices, active_counts, source=source, context=context, start=start)
        owner_rows[target] = batch_owners[present]
        codes[target] = active_codes
        if labels is not None:
            labels[target] = np.arange(start + 1, stop + 1, dtype=np.uint32)[present]
        size = target.stop

    if labels is None:
        return cell_shapes(
            owner_rows[:size],
            codes[:size],
            geometry[:size],
            cell_ids=cell_ids,
            source=source,
            context=context,
            policy=policy,
        )

    frame = GeoDataFrame(
        {
            "cell_id": cell_ids.take(owner_rows[:size]),
            "segmentation_method": pd.Categorical.from_codes(codes[:size], pd.Index(source.methods), ordered=True),
        },
        index=pd.Index(labels[:size], name="label_id"),
        geometry=geometry[:size],
    )
    return register_boundaries(frame, source=source, context=context, policy=policy)


def check_cell_order(
    owners: NDArray[np.uint32], start: int, source: BoundarySource, context: ReaderErrorContext
) -> None:
    """Require one record per cell in mask order, including placeholders for absent outlines."""
    if not np.array_equal(owners, np.arange(start, start + len(owners), dtype=np.uint32)):
        raise ReaderFormatError(
            context=context,
            path=source.path,
            expected="one polygon record per cell in mask order",
            found=f"reordered or duplicate cell owners starting at {start}",
        )


def cell_shapes(  # noqa: PLR0913 - Both native encodings share the same model and registration.
    owners: NDArray[np.uint32],
    codes: NDArray[np.uint32],
    geometry: NDArray[np.object_],
    *,
    cell_ids: pd.Index,
    source: BoundarySource,
    context: ReaderErrorContext,
    policy: Literal["keep", "drop", "raise"],
) -> GeoDataFrame:
    """Give native and gridded cells the same identity, method and mask registration."""
    frame = GeoDataFrame(
        {
            "label_id": owners + np.uint32(1),
            "segmentation_method": pd.Categorical.from_codes(codes, pd.Index(source.methods), ordered=True),
        },
        index=cell_ids.take(owners),
        geometry=geometry,
    )
    return register_boundaries(frame, source=source, context=context, policy=policy)


def box_overlap(boxes: NDArray[np.float64], bbox: tuple[float, float, float, float]) -> NDArray[np.bool_]:
    """Test positive-area intersection between source boxes and one XY window."""
    xmin, ymin, xmax, ymax = bbox
    lower_x, lower_y, upper_x, upper_y = boxes.T
    return (np.maximum(lower_x, xmin) < np.minimum(upper_x, xmax)) & (
        np.maximum(lower_y, ymin) < np.minimum(upper_y, ymax)
    )


def register_boundaries(
    frame: GeoDataFrame,
    *,
    source: BoundarySource,
    context: ReaderErrorContext,
    policy: Literal["keep", "drop", "raise"],
) -> GeoDataFrame:
    """Apply the validity policy and attach the half-pixel translation without changing vertices."""
    if policy != "keep":
        invalid = invalid_geometry_mask(frame.geometry.to_numpy())
        if policy == "raise":
            raise_invalid_geometries(invalid, frame.index, context=context, path=source.path)
        elif invalid.any():
            frame = frame.loc[~invalid]
    if frame.empty:
        raise ReaderFormatError(
            context=context,
            path=source.path,
            expected="at least one output polygon for the requested boundaries",
            found=f"no polygons after omitting absent outlines and applying invalid_geometries={policy!r}",
        )
    transform = Translation([size / 2 for size in source.pixel_sizes], axes=("x", "y"))
    return ShapesModel.parse(frame, transformations={"global": transform})
