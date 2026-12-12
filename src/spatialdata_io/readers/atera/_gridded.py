"""Decode the native Atera detail levels for display of cell outlines.

``gridded_polygon_sets/{cell_set}/{level}/{tile}`` stores cell owners, vertex
counts and flat uint8 XY pairs. Coordinates are relative to the owner's
physical ``bboxes`` record. At level zero of the 6.3 example, scaling by 255
matches full-resolution vertices within quantization error. Restore the
omitted closing vertex. Cell mask ordinals remain ``cell_index + 1``. Methods
are joined by owner from the full-resolution polygon set. Gridded nucleus
records identify only their parent cell, which is insufficient to recover a
unique nucleus ordinal for every outline.

Validate the selected level against ``number_levels``, ``grid_keys`` and
``grid_number_objects``. Reject missing or extra tiles, wrong cardinalities
and duplicate owners even outside the window. A window uses the boxes to find
candidates and scans each tile's owner index for them. A cell can reach a
window from an adjacent tile. Only tiles with candidate owners are asked for
vertices, and the vertex reads are projected when a tile contains other
owners. Geometry is eager and registered to the mask using the same transform
as full-resolution rings.

References
----------
- `10x Genomics, Cell segmentation Zarr output
  <https://www.10xgenomics.com/support/jp/software/atera-onboard-analysis/latest/analysis/output-zarr-cell>`_
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import shapely

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers.atera._archive import array, group_at
from spatialdata_io.readers.atera._geometry import box_overlap, cell_shapes, check_cell_order

if TYPE_CHECKING:
    import pandas as pd
    from geopandas import GeoDataFrame
    from numpy.typing import NDArray
    from zarr import Array, Group
    from zarr.core.metadata import ArrayMetadata

    from spatialdata_io.readers.atera._geometry import BoundarySource
    from spatialdata_io.readers.atera._layout import GriddedCellSelection

_MIN_VERTICES = 3
_XY_DIMENSIONS = 2


def _tile_directory(group: Group, level: int, source: BoundarySource, context: ReaderErrorContext) -> dict[str, int]:
    """Validate the selected level's signed XY keys and owner cardinalities.

    The two parallel lists in the archive pair each tile with its number
    of owner rows. Return counts keyed by the literal subgroup names in
    directory order. Reject repeated keys to avoid overwriting counts.
    """
    attrs = group.attrs
    count, keys, sizes = attrs.get("number_levels"), attrs.get("grid_keys"), attrs.get("grid_number_objects")
    if (
        type(count) is not int
        or not 0 <= level < count
        or not isinstance(keys, list)
        or not isinstance(sizes, list)
        or len(keys) != count
        or len(sizes) != count
    ):
        raise ReaderFormatError(
            context=context,
            path=source.path,
            expected=f"number_levels, grid_keys and grid_number_objects covering level {level}",
            found=f"{count!r} levels or inconsistent directory",
        )

    tiles, counts = keys[level], sizes[level]
    if not isinstance(tiles, list) or not isinstance(counts, list) or len(tiles) != len(counts):
        raise ReaderFormatError(
            context=context,
            path=source.path,
            expected=f"paired tile keys and counts at level {level}",
            found="inconsistent grid directory",
        )

    result: dict[str, int] = {}
    for key, size in zip(tiles, counts, strict=True):
        if (
            not isinstance(key, list)
            or len(key) != _XY_DIMENSIONS
            or not all(type(v) is int for v in key)
            or type(size) is not int
            or size < 0
        ):
            raise ReaderFormatError(
                context=context,
                path=source.path,
                expected="integer XY keys and nonnegative owner counts",
                found=f"{key!r}, {size!r}",
            )

        name = f"{key[0]},{key[1]}"
        if name in result:
            raise ReaderFormatError(
                context=context, path=source.path, expected="unique grid keys", found=f"duplicate tile {name}"
            )
        result[name] = size
    return result


def _decode_tile(  # noqa: PLR0913 - Native tile metadata and shared owner state.
    group: Group,
    candidates: NDArray[np.bool_],
    boxes: NDArray[np.float64],
    seen: NDArray[np.bool_],
    *,
    policy: Literal["keep", "drop", "raise"],
    count: int,
    source: BoundarySource,
) -> tuple[NDArray[np.uint32], NDArray[np.object_]] | None:
    """Check all owners against earlier tiles before decoding selected nonempty rings.

    Mark every owner in the shared coverage mask, including owners
    outside the query window. A tile with no matching cells needs no
    vertex reads. Return source owner rows and polygons, or ``None``
    when no selected ring can be built.
    """
    context = ReaderErrorContext("atera", group.path, source.version)
    owner_source = array(group, "cell_index")
    if owner_source.shape != (count,) or owner_source.dtype != np.uint32:
        raise ReaderFormatError(
            context=context,
            path=source.path,
            expected=f"{count} owners in uint32 cell_index",
            found=f"{owner_source.shape} {owner_source.dtype}",
        )

    owners = np.asarray(owner_source[:], dtype=np.uint32)
    if (owners >= len(boxes)).any() or (seen[owners]).any() or len(np.unique(owners)) != len(owners):
        raise ReaderFormatError(
            context=context,
            path=source.path,
            expected="unique valid cell owners across tiles",
            found="duplicate or invalid owner",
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
            context=context,
            path=source.path,
            expected="int32 counts and flat uint8 XY pairs",
            found="incompatible vertex arrays",
        )

    counts = np.asarray(count_source[:], dtype=np.int32)
    offsets = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(2 * counts.astype(np.int64))))
    if (counts < 0).any() or offsets[-1] != vertices.size:
        raise ReaderFormatError(
            context=context,
            path=source.path,
            expected="counts partitioning the complete vertex array into XY pairs",
            found="invalid counts",
        )

    active = selected & (counts > 0)
    short = active & (counts < _MIN_VERTICES)
    if short.any() and policy != "drop":
        raise ReaderFormatError(
            context=context,
            path=source.path,
            expected="at least three vertices in each nonempty ring",
            found="unbuildable cell polygon",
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
        # Coalesce consecutive owner records instead of indexing each individual byte.
        starts = np.r_[0, np.flatnonzero(np.diff(rows) != 1) + 1]
        ends = np.r_[starts[1:] - 1, len(rows) - 1]
        raw = np.concatenate(
            [
                np.asarray(vertices[int(lo) : int(hi)])
                for lo, hi in zip(offsets[rows[starts]], offsets[rows[ends] + 1], strict=True)
            ]
        )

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


def read_gridded_cells(  # noqa: PLR0913 - Shared box grid and identity axis are independent inputs.
    group: Group,
    source: BoundarySource,
    *,
    cell_ids: pd.Index,
    boxes: NDArray[np.float64],
    selection: GriddedCellSelection,
    policy: Literal["keep", "drop", "raise"],
) -> GeoDataFrame:
    """Read one stored outline level, selecting whole cells by box overlap without clipping vertices.

    A cell can cross a tile edge, so look up candidate owners in every
    tile before reading their vertices. Restore cell order and attach
    segmentation methods from the full-resolution set. Reject a query
    with no selected outlines.
    """
    context = ReaderErrorContext("atera", "gridded cell boundaries", source.version)
    if "cell" not in source.names:
        raise ReaderFormatError(
            context=context, path=source.path, expected="a cell polygon set", found=repr(source.names)
        )

    index = source.names.index("cell")
    levels = group_at(group, f"gridded_polygon_sets/{index}")
    directory = _tile_directory(levels, selection.level, source, context)
    detail = group_at(levels, str(selection.level))
    present = set(detail.group_keys())
    missing = directory.keys() - present
    extra = present - directory.keys()
    if missing or extra:
        raise ReaderFormatError(
            context=context,
            path=source.path,
            expected=f"declared tiles at level {selection.level}",
            found=f"missing {sorted(missing)[:5]}, unexpected {sorted(extra)[:5]}",
        )

    # The detail tiles carry owner indices. Only the full-resolution set identifies each owner's method.
    full = group_at(group, f"polygon_sets/{index}")
    owners_node = array(full, "cell_index")
    methods_node = array(full, "method")
    for node in (owners_node, methods_node):
        if node.shape != (len(cell_ids),) or node.dtype != np.uint32:
            raise ReaderFormatError(
                context=context,
                path=source.path,
                expected="aligned uint32 cell_index and method",
                found=f"{node.path} {node.shape} {node.dtype}",
            )

    check_cell_order(np.asarray(owners_node[:]), 0, source, context)
    methods = np.asarray(methods_node[:])
    if (methods >= len(source.methods)).any():
        raise ReaderFormatError(
            context=context, path=source.path, expected="valid segmentation methods", found="out-of-range method code"
        )

    candidates = np.ones(len(cell_ids), dtype=bool) if selection.bbox is None else box_overlap(boxes, selection.bbox)
    seen = np.zeros(len(cell_ids), dtype=bool)
    tiles = []
    for key, count in directory.items():
        decoded = _decode_tile(
            group_at(detail, key), candidates, boxes, seen, policy=policy, count=count, source=source
        )
        if decoded is not None:
            tiles.append(decoded)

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
    return cell_shapes(
        owners, methods[owners], geometries[order], cell_ids=cell_ids, source=source, context=context, policy=policy
    )
