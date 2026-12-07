"""Sample Pyxa plane polygons as a lazy uint32 ZYX label volume.

For each voxel, the NGFF origin plus the voxel index times the level spacing
gives its centre in global micrometres. Dividing by the segmentation scales
places the centre in native coordinates. Native plane ``k`` covers the Z
interval ``[k, k+1)``. Within that plane, test XY centres against the original
polygon components, including outer and hole boundaries. Hole interiors are
uncovered unless a different polygon covers them.

A tile decodes its candidate groups, skips excluded cells and keeps the
highest covering ``obs["label_id"]`` at each centre. Zero denotes background.
Output planes in the same tile that sample the same native slab share the
result. Computing a viewport needs only its tiles and their in-memory inputs.
The selected level supplies the global transform for ``cell_labels``.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import shapely
from dask._task_spec import DataNode, List, Task, TaskRef
from dask.array.core import Array, blockdims_from_blockshape
from dask.base import tokenize
from spatialdata.models import Labels3DModel

from spatialdata_io.experimental.pyxa._geometry import read_boundaries
from spatialdata_io.experimental.pyxa._label_tiles import LabelTileBuilder, sampling_grid

if TYPE_CHECKING:
    from typing import Literal

    import pandas as pd
    from geopandas import GeoDataFrame
    from numpy.typing import NDArray
    from xarray import DataArray, DataTree

    from spatialdata_io.experimental.pyxa._label_tiles import SamplingGrid
    from spatialdata_io.experimental.pyxa._metadata import MosaicGrid
    from spatialdata_io.experimental.pyxa._transforms import SegmentationCalibration
    from spatialdata_io.readers._utils.geometry import InvalidGeometryPolicy
    from spatialdata_io.readers._utils.image import RasterOptions
    from spatialdata_io.readers._utils.paths import ArtifactFile

_CHUNKS = (8, 256, 256)
_LABEL_DTYPE = np.dtype(np.uint32)


@dataclass(slots=True)
class _Tile:
    """Native XY centres and the writable view of their output slab."""

    y: NDArray[np.float64]
    x: NDArray[np.float64]
    owners: NDArray[np.uint32]

    def sample(self, geometry: shapely.Polygon | shapely.MultiPolygon, label: int | np.uint32) -> None:
        """Update closed-polygon coverage on the bounded window of one candidate."""
        xmin, ymin, xmax, ymax = geometry.bounds
        x0 = int(self.x.searchsorted(xmin))
        x1 = int(self.x.searchsorted(xmax, side="right"))
        y0 = int(self.y.searchsorted(ymin))
        y1 = int(self.y.searchsorted(ymax, side="right"))
        if x0 == x1 or y0 == y1:
            return

        xx, yy = self.x[None, x0:x1], self.y[y0:y1, None]
        covered = shapely.intersects_xy(geometry, xx, yy)
        owners = self.owners[y0:y1, x0:x1]
        np.maximum(owners, label, out=owners, where=covered)


def _unpack_block(payload: bytes) -> tuple[pa.RecordBatch, ...]:
    """Decompress one bounded group of native outlines for all tiles that need it."""
    with pa.ipc.open_stream(payload) as stream:
        return tuple(stream)


def _read_tile(
    grid: SamplingGrid,
    starts: tuple[int, int, int],
    stops: tuple[int, int, int],
    dropped_mask: bytes,
    blocks: list[tuple[pa.RecordBatch, ...]],
) -> NDArray[np.uint32]:
    """Paint the candidate outlines once per sampled native slab within this tile."""
    z, y, x = (grid.centres(axis, start, stop) for axis, (start, stop) in enumerate(zip(starts, stops, strict=True)))
    planes = np.floor(z).astype(np.int64)
    owners = np.zeros((len(z), len(y), len(x)), dtype=np.uint32)
    first = np.r_[True, planes[1:] != planes[:-1]]
    tiles = {int(planes[i]): _Tile(y, x, owners[i]) for i in np.flatnonzero(first)}
    dropped = np.frombuffer(dropped_mask, dtype=bool)

    for batches in blocks:
        for batch in batches:
            labels = batch.column("label").to_numpy()
            keep = ~dropped[labels - 1]
            native_planes = batch.column("plane").to_numpy()[keep]
            polygons = shapely.from_wkb(batch.column("wkb").to_numpy(zero_copy_only=False)[keep])
            for plane, polygon, label in zip(native_planes, polygons, labels[keep], strict=True):
                tiles[int(plane)].sample(polygon, label)

    for i in np.flatnonzero(~first):
        owners[i] = owners[i - 1]
    return owners


def _label_array(builder: LabelTileBuilder) -> Array:
    """Build a path-free graph with a shared key for each immutable compressed block."""
    packed, dropped, digest = builder.finish()
    grid = builder.grid
    chunk_shape = builder.chunks
    name = f"pyxa-cell-labels-{tokenize(grid, chunk_shape, digest)}"
    chunks = blockdims_from_blockshape(grid.shape, chunk_shape)

    dropped_key = (name, -1)
    graph: dict[tuple[str, int] | tuple[str, int, int, int], DataNode | Task] = {
        dropped_key: DataNode(dropped_key, dropped)
    }
    references: dict[tuple[int, int, int], list[tuple[str, int]]] = {}
    number = 0

    for (z0, z1, y0, y1, x0, x1), payloads in packed.items():
        keys = []
        for payload in payloads:
            key = (name, number)
            # Each selected group is decompressed once per compute, including
            # when neighbouring tiles share it.
            graph[key] = Task(key, _unpack_block, payload)
            keys.append(key)
            number += 1
        for position in product(range(z0, z1 + 1), range(y0, y1 + 1), range(x0, x1 + 1)):
            references.setdefault(position, []).extend(keys)

    for z, y, x in product(*(range(len(axis)) for axis in chunks)):
        shape = (chunks[0][z], chunks[1][y], chunks[2][x])
        tile_key = (name, z, y, x)
        blocks = references.get((z, y, x))
        if blocks:
            starts = (z * chunk_shape[0], y * chunk_shape[1], x * chunk_shape[2])
            stops = (starts[0] + shape[0], starts[1] + shape[1], starts[2] + shape[2])
            graph[tile_key] = Task(
                tile_key, _read_tile, grid, starts, stops, TaskRef(dropped_key), List(*(TaskRef(key) for key in blocks))
            )
        else:
            graph[tile_key] = Task(tile_key, np.zeros, shape, _LABEL_DTYPE)
    return Array(graph, name, chunks=chunks, dtype=_LABEL_DTYPE)


def read_segmentation(  # noqa: PLR0913 - independent selections share the same source artifact.
    path: ArtifactFile,
    *,
    cell_ids: pd.Index,
    grid: MosaicGrid | None,
    calibration: SegmentationCalibration,
    boundaries: Literal["none", "planes", "footprints", "both"],
    policy: InvalidGeometryPolicy,
    raster: RasterOptions,
) -> tuple[dict[str, GeoDataFrame], dict[str, DataArray | DataTree]]:
    """Construct selected shapes and a lazy, maximum-ID label raster from one source pass.

    With labels, cell IDs supplied by the caller are sorted for the positive
    uint32 label ranks. The tile graph owns the selected WKB after validation,
    including when the original Parquet is moved or removed. Under ``drop``,
    one invalid polygon excludes the entire cell from segmentation.
    """
    builder = None
    if grid is not None:
        builder = LabelTileBuilder(sampling_grid(grid, calibration, path), _CHUNKS, cell_count=len(cell_ids))
    shapes = read_boundaries(
        path, cell_ids=cell_ids, calibration=calibration, boundaries=boundaries, policy=policy, label_tiles=builder
    )
    if grid is None or builder is None:
        return shapes, {}

    labels = Labels3DModel.parse(
        _label_array(builder),
        dims=("z", "y", "x"),
        transformations={"global": grid.transformation()},
        scale_factors=raster.model_scale_factors,
        chunks=_CHUNKS if raster.scale_factors else None,
    )
    return shapes, {"cell_labels": labels}
