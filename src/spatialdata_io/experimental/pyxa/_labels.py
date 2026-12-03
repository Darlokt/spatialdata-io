"""Sample native Pyxa plane polygons lazily on one registered mosaic grid.

The NGFF centre is ``origin + i * spacing`` in global micrometres. Divide
by the verified segmentation scale on each axis and select the source slab
``[k, k+1)`` containing the resulting Z. Interiors take precedence over
boundaries. Ties at the winning priority give zero label and true ambiguity.

The persistent, validated R*Tree index supplies WKB for one tile at a time.
Each task opens that index read-only. The cache file must remain visible to
all workers while computing these arrays. Persisted SpatialData raster
pixels are self-contained after writing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import dask.array as da
import numpy as np
import shapely
from dask.array.core import normalize_chunks
from dask.base import tokenize
from spatialdata.models import Labels3DModel

from spatialdata_io.experimental.pyxa._geometry import read_boundaries
from spatialdata_io.experimental.pyxa._label_index import label_candidates, open_label_index, sampling_grid

if TYPE_CHECKING:
    import sqlite3
    from typing import Literal

    import pandas as pd
    from geopandas import GeoDataFrame
    from numpy.typing import NDArray
    from xarray import DataArray, DataTree

    from spatialdata_io.experimental.pyxa._label_index import LabelIndex, SamplingGrid
    from spatialdata_io.experimental.pyxa._metadata import MosaicGrid
    from spatialdata_io.experimental.pyxa._transforms import SegmentationCalibration
    from spatialdata_io.readers._utils.geometry import InvalidGeometryPolicy
    from spatialdata_io.readers._utils.image import RasterOptions
    from spatialdata_io.readers._utils.paths import ArtifactFile

_CHUNKS = (8, 256, 256)
_TILE_DTYPE = np.dtype([("label", np.uint32), ("ambiguity", np.bool_)])


class _Tile:
    """Track only owners at the highest precedence sampled at each centre."""

    def __init__(self, y: NDArray[np.float64], x: NDArray[np.float64]) -> None:
        """Allocate owner, precedence and ambiguity state for the requested XY centres."""
        self.y = y
        self.x = x
        shape = (len(y), len(x))
        self.owners = np.zeros(shape, dtype=np.uint32)
        self.ambiguity = np.zeros(shape, dtype=bool)
        self.priority = np.zeros(shape, dtype=np.uint8)

    def sample(self, geometry: shapely.Polygon | shapely.MultiPolygon, label: int) -> None:
        """Update the winning owner at each centre covered by this polygon."""
        xmin, ymin, xmax, ymax = geometry.bounds
        x0 = int(self.x.searchsorted(xmin))
        x1 = int(self.x.searchsorted(xmax, side="right"))
        y0 = int(self.y.searchsorted(ymin))
        y1 = int(self.y.searchsorted(ymax, side="right"))
        if x0 == x1 or y0 == y1:
            return

        # Bound the GEOS predicates to centres within this polygon's extent.
        # Interior hits score above boundary hits.
        xx, yy = self.x[None, x0:x1], self.y[y0:y1, None]
        inside = shapely.contains_xy(geometry, xx, yy)
        closed = shapely.intersects_xy(geometry, xx, yy)
        score = np.maximum(inside.astype(np.uint8) * 2, closed)

        selected = np.s_[y0:y1, x0:x1]
        scores = self.priority[selected]
        higher = score > scores
        tied = (score != 0) & (score == scores)
        self.ambiguity[selected][higher] = False
        self.ambiguity[selected][tied] = True
        self.owners[selected][higher] = label
        scores[higher] = score[higher]


def _sample_slab(
    database: sqlite3.Connection, plane: int, y: NDArray[np.float64], x: NDArray[np.float64]
) -> tuple[NDArray[np.uint32], NDArray[np.bool_]]:
    """Resolve labels and ambiguity for one native plane within an XY tile."""
    tile = _Tile(y, x)
    for batch in label_candidates(database, plane, y, x):
        labels, wkb = zip(*batch, strict=True)
        for label, geometry in zip(labels, shapely.from_wkb(wkb), strict=True):
            tile.sample(geometry, label)
    tile.owners[tile.ambiguity] = 0
    return tile.owners, tile.ambiguity


def _read_tile(
    *, index: LabelIndex, grid: SamplingGrid, tile_chunks: tuple[int, int, int], block_id: tuple[int, int, int]
) -> NDArray[np.void]:
    """Sample a ZYX block, reusing adjacent slices that fall in the same source slab."""
    starts = tuple(size * block for size, block in zip(tile_chunks, block_id, strict=True))
    stops = tuple(min(start + size, n) for start, size, n in zip(starts, tile_chunks, grid.shape, strict=True))
    z, y, x = (grid.centres(axis, start, stop) for axis, (start, stop) in enumerate(zip(starts, stops, strict=True)))
    planes = np.floor(z).astype(np.int64)

    tile = np.empty((len(planes), len(y), len(x)), dtype=_TILE_DTYPE)
    last_plane = None
    with index.open() as database:
        for offset, plane in enumerate(planes):
            if plane == last_plane:
                tile[offset] = tile[offset - 1]
            else:
                tile["label"][offset], tile["ambiguity"][offset] = _sample_slab(database, int(plane), y, x)
            last_plane = plane

    return tile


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
    """Build selected shapes and lazy label rasters from native plane polygons.

    Source cell IDs are unique and already sorted by the caller, with ranks
    fitting in uint32 when labels are selected. The shared tile task produces
    both rasters so a joint compute queries each tile once.
    Under ``drop``, every plane from a cell with an invalid polygon is
    excluded. Other policies require valid source polygons for rasterization.
    """
    if grid is None:
        return read_boundaries(
            path, cell_ids=cell_ids, calibration=calibration, boundaries=boundaries, policy=policy
        ), {}

    sampling = sampling_grid(grid, calibration, path)
    with open_label_index(path, cell_ids=cell_ids, grid=sampling, policy=policy) as (index, build):
        shapes = read_boundaries(
            path,
            cell_ids=cell_ids,
            calibration=calibration,
            boundaries=boundaries,
            policy=policy,
            index_build=build,
        )

    tiles = da.map_blocks(
        _read_tile,
        dtype=_TILE_DTYPE,
        chunks=normalize_chunks(_CHUNKS, shape=grid.shape, dtype=_TILE_DTYPE),
        name=f"pyxa-label-tile-{tokenize(index, sampling, _CHUNKS)}",
        meta=np.empty((0, 0, 0), dtype=_TILE_DTYPE),
        index=index,
        grid=sampling,
        tile_chunks=_CHUNKS,
    )

    labels = {
        name: Labels3DModel.parse(
            tiles[field],
            dims=("z", "y", "x"),
            transformations={"global": grid.transformation()},
            scale_factors=raster.model_scale_factors,
            chunks=_CHUNKS if raster.scale_factors else None,
        )
        for name, field in (("cell_labels", "label"), ("cell_label_ambiguity", "ambiguity"))
    }
    return shapes, labels
