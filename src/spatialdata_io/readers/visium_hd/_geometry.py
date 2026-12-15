"""Build bin squares and read Space Ranger 4 cell and nucleus polygons in global micrometres.

Bins are nominal squares on the manufactured grid: bin ``(row, col)`` of size
``s`` µm spans ``[col * s, (col + 1) * s] x [row * s, (row + 1) * s]`` grid
micrometres, including the part of a last row or column that lies beyond the
captured 2 µm squares. Their vertices are mapped rigidly into ``global``.

Segmentation polygons are GeoJSON in full-resolution image pixels::

    segmented_outputs / cell_segmentations.geojson  # also nucleus_segmentations.geojson
    {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [[[x, y], ...]]},
                "properties": {"cell_id": 1, "cell_centroid": [x, y]},
            }  # nucleus_centroid in the nucleus file; 4.1+
        ],
    }

``cell_id`` is a unique integer from 1 to 999999999, equal to the ``id`` of
the ``cellid_<id:09d>-1`` matrix barcodes, and becomes a uint32 shape index.
Each feature is one Polygon without holes. Vertices and centroids are
reprojected through the inverse 2 µm homography into ``global``. The
reader preserves vertex order and topology for the validity policy.
Only ``cell_id`` and the corresponding centroid property accompany geometry.
Evaluate validity on the complete source after reconciling polygon owners.
A source-order mask allows linked shapes and centroids to share the same
matrix-order selection without losing the original assignments.

References
----------
- `10x Genomics, Space Ranger spatial outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs>`_
- `10x Genomics, Space Ranger segmented outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/segmented-outputs>`_
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyogrio.errors import DataSourceError, GeometryError
from shapely.errors import GEOSException
from spatialdata.models import ShapesModel
from spatialdata.transformations import Identity

from spatialdata_io.readers._utils.errors import ReaderErrorContext, add_reader_context
from spatialdata_io.readers._utils.geometry.policy import invalid_geometry_mask, raise_invalid_geometries
from spatialdata_io.readers.visium_hd._schemas import boundary_cell_ids, boundary_centroids
from spatialdata_io.readers.visium_hd._transforms import grid_to_global, image_to_global

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from spatialdata_io.readers._utils.geometry.policy import InvalidGeometryPolicy
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.visium_hd._transforms import SlideFrame


@dataclass(frozen=True, slots=True)
class BoundaryData:
    """Numeric IDs, global polygons and optional vendor centroids, initially in file order."""

    shapes: gpd.GeoDataFrame
    centroids: NDArray[np.float64] | None
    path: ArtifactFile
    context: ReaderErrorContext

    def rows_for(self, ids: pd.Index, *, nucleus_path: ArtifactFile | None = None) -> NDArray[np.intp]:
        """Resolve matrix IDs or nucleus owners against the complete polygon index before any drops."""
        rows = self.shapes.index.get_indexer(ids)
        missing = rows < 0
        if missing.any():
            kind = "matrix" if nucleus_path is None else "nucleus owner"
            raise ReaderErrorContext("visium_hd", "segmentation", self.context.detected_version).error(
                nucleus_path or self.path,
                found=f"{kind} IDs absent from polygons: {ids[missing][:5].tolist()}",
                expected="every selected ID in the source geometry",
            )
        return rows

    def retained(self, policy: InvalidGeometryPolicy) -> NDArray[np.bool_]:
        """Evaluate every source polygon, including owners outside the selected matrix."""
        if policy == "keep":
            return np.ones(len(self.shapes), dtype=np.bool_)
        invalid = invalid_geometry_mask(self.shapes.geometry.to_numpy())
        if policy == "raise":
            raise_invalid_geometries(invalid, self.shapes.index, context=self.context, path=self.path)
        elif invalid.all():
            raise self.context.error(
                self.path, found="empty boundary selection", expected="at least one retained polygon"
            )
        return ~invalid

    def linked(self, rows: NDArray[np.intp]) -> BoundaryData:
        """Gather polygons and vendor centroids in table order, with the linked instance index."""
        shapes = self.shapes.iloc[rows]
        shapes.index.name = "instance_id"
        centres = None if self.centroids is None else self.centroids[rows]
        return BoundaryData(shapes, centres, self.path, self.context)


def _polygon_vertices(
    geometry: NDArray[np.object_], path: ArtifactFile, *, context: ReaderErrorContext
) -> NDArray[np.float64]:
    """Read planar exterior-ring coordinates independently of topology policy."""
    if (shapely.get_type_id(geometry) != shapely.GeometryType.POLYGON).any() or shapely.is_empty(geometry).any():
        raise context.error(
            path, found="missing, empty or non-Polygon geometry", expected="one nonempty Polygon per feature"
        )
    if (shapely.get_num_interior_rings(geometry) != 0).any():
        raise context.error(path, found="Polygon interior rings", expected="one exterior ring without holes")
    if shapely.has_z(geometry).any() or shapely.has_m(geometry).any():
        raise context.error(path, found="non-planar polygon coordinates", expected="two-dimensional polygon vertices")

    coordinates = shapely.get_coordinates(geometry)
    if not np.isfinite(coordinates).all():
        raise context.error(path, found="nonfinite polygon coordinates", expected="finite polygon coordinates")
    return coordinates


def read_boundaries(
    path: ArtifactFile, frame: SlideFrame, *, kind: Literal["cell", "nucleus"], version: str | None
) -> BoundaryData:
    """Return reprojected polygons and any vendor centroids in GeoJSON feature order.

    GDAL retains source order and ring vertices. Only Polygon exteriors are
    supported; malformed geometry is rejected independently of validity policy.
    """
    context = ReaderErrorContext("visium_hd", f"{kind} boundaries", version)

    try:
        # Preserve standard I/O errors before GDAL wraps failures as driver errors.
        path.stat()
        source = gpd.read_file(path, engine="pyogrio", columns=["cell_id", f"{kind}_centroid"], on_invalid="raise")
    except (DataSourceError, GeometryError, GEOSException) as error:
        raise context.error(
            path, found="malformed GeoJSON or polygon ring", expected="a FeatureCollection of closed Polygon rings"
        ) from error
    except OSError as error:
        add_reader_context(error, context=context, path=path)
        raise

    ids = boundary_cell_ids(source, path, context=context)
    polygons = source.geometry.to_numpy()
    coordinates = _polygon_vertices(polygons, path, context=context)
    transformed = image_to_global(frame, coordinates, context=context)
    geometry = shapely.set_coordinates(polygons, transformed)
    index = pd.Index(ids, name="cell_id")
    shapes = gpd.GeoDataFrame({"geometry": geometry}, index=index)

    centroids = boundary_centroids(source, f"{kind}_centroid", path, context=context)
    if centroids is not None:
        centroids = image_to_global(frame, centroids, context=context)

    return BoundaryData(ShapesModel.parse(shapes, transformations={"global": Identity()}), centroids, path, context)


def bin_squares(
    rows: NDArray[np.uint32],
    cols: NDArray[np.uint32],
    size_um: int,
    frame: SlideFrame,
    index: pd.Index,
) -> gpd.GeoDataFrame:
    """Build nominal full squares, including the documented capture-edge overhang."""
    corners = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]])
    geometries = np.empty(len(rows), dtype=object)

    # The eager geometry vector is required; transient corner buffers remain bounded.
    for start in range(0, len(rows), 65_536):
        stop = start + 65_536
        origin = np.column_stack((cols[start:stop], rows[start:stop])).astype(np.float64) * size_um
        vertices = origin[:, None, :] + size_um * corners[None, :, :]
        transformed = grid_to_global(frame, vertices.reshape(-1, 2)).reshape(-1, 5, 2)
        geometries[start:stop] = shapely.polygons(transformed)

    return ShapesModel.parse(
        gpd.GeoDataFrame({"geometry": geometries}, index=index), transformations={"global": Identity()}
    )
