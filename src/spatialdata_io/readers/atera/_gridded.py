"""Decode the native Atera detail levels for display of cell outlines.

``gridded_polygon_sets/{cell_set}/{level}/{tile}`` stores cell owners,
vertex counts and flat uint8 XY pairs. Coordinates are relative to the
owner's physical ``bboxes`` record. Dequantize into that box and close
rings explicitly. Cell mask ordinals remain ``cell_index + 1``. Methods
are joined by owner from the full-resolution polygon set. Gridded nucleus
records identify only their parent cell, which is insufficient to recover
a unique nucleus ordinal for every outline.

A window uses the boxes to find candidates and scans each tile's owner
index for them. A cell can reach a window from an adjacent tile. Only
tiles with candidate owners are asked for vertices, and the vertex reads
are projected when a tile contains other owners. Geometry is eager and
registered to the mask using the same transform as full-resolution rings.

See the `10x gridded polygon arrays
<https://www.10xgenomics.com/support/software/atera-onboard-analysis/latest/analysis/output-zarr-cell>`_.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
import shapely
from geopandas import GeoDataFrame

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers.atera._geometry import box_overlap, register_boundaries
from spatialdata_io.readers.atera._schemas import array, cell_boxes, group_at

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from zarr import Array, Group
    from zarr.core.metadata import ArrayMetadata

    from spatialdata_io.readers.atera._geometry import BoundarySource
    from spatialdata_io.readers.atera._options import GriddedCellSelection

_MIN_VERTICES = 3


def _methods(group: Group, n_cells: int) -> NDArray[np.int64]:
    """Map cell ordinals to full-resolution method codes, with -1 for missing owners."""
    owner_source = array(group, "cell_index")
    method_source = array(group, "method")
    context = ReaderErrorContext("atera", group.path)
    if (
        owner_source.ndim != 1
        or owner_source.dtype != np.uint32
        or (method_source.shape != owner_source.shape or method_source.dtype != np.uint32)
    ):
        raise ReaderFormatError(
            context=context, expected="aligned uint32 cell_index and method", found="incompatible arrays"
        )
    owners = np.asarray(owner_source[:], dtype=np.uint32)
    methods = np.asarray(method_source[:], dtype=np.uint32)
    if (owners >= n_cells).any() or len(np.unique(owners)) != len(owners):
        raise ReaderFormatError(
            context=context,
            expected="unique valid cell owners",
            found="invalid cell indexes",
        )
    values = np.full(n_cells, -1, dtype=np.int64)
    values[owners] = methods
    return values


def _decode_tile(
    group: Group,
    candidates: NDArray[np.bool_],
    boxes: NDArray[np.float64],
    seen: NDArray[np.bool_],
    *,
    policy: Literal["keep", "drop", "raise"],
) -> tuple[NDArray[np.uint32], NDArray[np.object_]] | None:
    """Validate tile ownership and decode the selected nonempty quantized rings."""
    context = ReaderErrorContext("atera", group.path)
    owner_source = array(group, "cell_index")
    if owner_source.ndim != 1 or owner_source.dtype != np.uint32:
        raise ReaderFormatError(
            context=context, expected="one-dimensional uint32 cell_index", found="incompatible owner array"
        )
    owners = np.asarray(owner_source[:], dtype=np.uint32)
    if (owners >= len(boxes)).any() or (seen[owners]).any() or len(np.unique(owners)) != len(owners):
        raise ReaderFormatError(
            context=context, expected="unique valid cell owners across tiles", found="duplicate or invalid owner"
        )
    seen[owners] = True
    selected = candidates[owners]
    if not selected.any():
        return None

    count_source = array(group, "num_vertices")
    vertices = array(group, "relative_vertices")
    if (
        count_source.shape != owners.shape
        or count_source.dtype != np.int32
        or vertices.ndim != 1
        or vertices.dtype != np.uint8
    ):
        raise ReaderFormatError(
            context=context, expected="int32 counts and flat uint8 XY pairs", found="incompatible vertex arrays"
        )

    counts = np.asarray(count_source[:], dtype=np.int32)
    offsets = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(2 * counts.astype(np.int64))))
    if (counts < 0).any() or offsets[-1] != vertices.size:
        raise ReaderFormatError(
            context=context,
            expected="counts partitioning the complete vertex array into XY pairs",
            found="invalid counts",
        )

    active = selected & (counts > 0)
    short = active & (counts < _MIN_VERTICES)
    if short.any() and policy != "drop":
        raise ReaderFormatError(
            context=context, expected="at least three vertices in each nonempty ring", found="unbuildable cell polygon"
        )
    rows = np.flatnonzero(active & ~short)
    if not len(rows):
        return None
    selected_owners = owners[rows]
    return selected_owners, _rings(vertices, counts, offsets, rows, boxes[selected_owners])


def _rings(
    vertices: Array[ArrayMetadata],
    counts: NDArray[np.int32],
    offsets: NDArray[np.int64],
    rows: NDArray[np.intp],
    bboxes: NDArray[np.float64],
) -> NDArray[np.object_]:
    """Project packed XY bytes, dequantize within owner boxes and close each ring."""
    if len(rows) == len(counts):
        raw = np.asarray(vertices[:], dtype=np.uint8)
    else:
        selected = np.concatenate([np.arange(offsets[i], offsets[i + 1], dtype=np.int64) for i in rows])
        raw = np.asarray(vertices.oindex[selected], dtype=np.uint8)

    counts = counts[rows]
    relative = raw.reshape(-1, 2).astype(np.float64) / 255.0
    xy = np.repeat(bboxes[:, :2], counts, axis=0) + relative * np.repeat(bboxes[:, 2:] - bboxes[:, :2], counts, axis=0)

    # Add a closing vertex to each ring without changing the order of its original vertices.
    ring_offsets = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(counts.astype(np.int64) + 1)))
    polygon_offsets = np.arange(len(counts) + 1, dtype=np.int64)
    closed = np.empty((int(ring_offsets[-1]), 2), dtype=np.float64)
    closed[np.arange(len(xy)) + np.repeat(polygon_offsets[:-1], counts)] = xy
    closed[ring_offsets[1:] - 1] = closed[ring_offsets[:-1]]
    return shapely.from_ragged_array(shapely.GeometryType.POLYGON, closed, (ring_offsets, polygon_offsets))


def read_gridded_cells(
    group: Group,
    source: BoundarySource,
    *,
    cell_ids: pd.Index,
    selection: GriddedCellSelection,
    policy: Literal["keep", "drop", "raise"],
) -> GeoDataFrame:
    """Return one native cell outline detail level and optionally select owners by box."""
    context = ReaderErrorContext("atera", "gridded cell boundaries", source.version)
    if "cell" not in source.names:
        raise ReaderFormatError(
            context=context, path=source.path, expected="a cell polygon set", found=repr(source.names)
        )
    index = source.names.index("cell")
    detail = group_at(group, f"gridded_polygon_sets/{index}/{selection.level}")
    boxes = np.asarray(
        cell_boxes(group, len(cell_ids), artifact=source.path, context=context)[:], dtype=np.float64
    ).reshape(-1, 4)
    if not np.isfinite(boxes).all() or (boxes[:, :2] > boxes[:, 2:]).any():
        raise ReaderFormatError(
            context=context, path=source.path, expected="finite ordered cell boxes", found="invalid bboxes"
        )

    candidates = np.ones(len(cell_ids), dtype=bool) if selection.bbox is None else box_overlap(boxes, selection.bbox)
    seen = np.zeros(len(cell_ids), dtype=bool)
    tiles = [
        decoded
        for key in sorted(detail.group_keys())
        if (decoded := _decode_tile(group_at(detail, key), candidates, boxes, seen, policy=policy)) is not None
    ]
    if not tiles:
        raise ReaderFormatError(
            context=context,
            path=source.path,
            expected="at least one selected cell polygon",
            found="no selected outlines",
        )

    owners = np.concatenate([indices for indices, _ in tiles])
    geometries = np.concatenate([polygons for _, polygons in tiles])
    order = np.argsort(owners)
    owners = owners[order]
    methods = _methods(group_at(group, f"polygon_sets/{index}"), len(cell_ids))[owners]
    if (methods < 0).any() or (methods >= len(source.methods)).any():
        raise ReaderFormatError(
            context=context,
            path=source.path,
            expected="full-resolution segmentation methods for each selected cell",
            found="missing or invalid method indexes",
        )

    frame = GeoDataFrame(
        {
            "label_id": owners + np.uint32(1),
            "segmentation_method": pd.Categorical.from_codes(methods, pd.Index(source.methods), ordered=True),
        },
        index=cell_ids.take(owners),
        geometry=geometries[order],
    )
    return register_boundaries(frame, source=source, context=context, policy=policy)
