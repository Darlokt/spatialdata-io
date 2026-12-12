"""Build seqFISH cell boundary polygons and centroid circles.

``<ROI>_Boundaries.geojson`` stores one GeoJSON feature per cell, identified by
its top-level ``id``, with vertices in DAPI pixel coordinates (see
:mod:`._schemas`). Vertices are kept as stored; the DAPI pixel size registers
them in the ROI's micrometre frame as a ``Scale`` transformation. Polygons are
reordered to the table's cell order, and the feature IDs must equal the table's
cell IDs exactly, under every invalid-geometry policy.

Circles use the physical centroid ``(center_x, center_y)`` in µm and the
area in µm² from ``<ROI>_CellCoordinates.csv``. Each retained circle requires
positive area and has radius ``sqrt(area / pi)``. These coordinates need
no DAPI calibration.

With no table, coordinates set the order for circles and shared boundaries.
A standalone polygon layer retains feature order. Properties are typed across
the entire original population before dropping any invalid polygons.

References
----------
Example export, https://exampledata.scverse.org/spatialdata/raw_data/seqfish-2-test-dataset.zip
GeoJSON features, https://datatracker.ietf.org/doc/html/rfc7946#section-3.2
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
from spatialdata.models import ShapesModel
from spatialdata.transformations import Identity

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.geometry.geojson import geojson_polygons
from spatialdata_io.readers._utils.geometry.policy import invalid_geometry_mask, raise_invalid_geometries
from spatialdata_io.readers._utils.metadata.json import read_json_object
from spatialdata_io.readers.seqfish._schemas import (
    BOUNDARIES_CONTEXT,
    CELLS_CONTEXT,
    boundary_features,
    boundary_properties,
)

if TYPE_CHECKING:
    import pandas as pd
    from numpy.typing import NDArray
    from spatialdata.transformations import Scale

    from spatialdata_io.readers._utils.geometry.policy import InvalidGeometryPolicy
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile


def read_boundaries(
    path: ArtifactFile, *, instance_ids: pd.Index | None, scale: Scale, align: bool
) -> gpd.GeoDataFrame:
    """Check all original IDs and transformed bounds before a topology drop.

    The returned vertices stay in DAPI pixels. Use the calibration only
    to check that the physical bounds are finite. Match IDs against any
    available cell population, reordering only for aligned coordinates.
    """
    features, identifiers = boundary_features(read_json_object(path, context=BOUNDARIES_CONTEXT), path)

    geometries = geojson_polygons([feature["geometry"] for feature in features], context=BOUNDARIES_CONTEXT, path=path)
    shapes = gpd.GeoDataFrame(
        boundary_properties(features, path), geometry=geometries, index=identifiers.rename("instance_id")
    )

    with np.errstate(over="ignore"):
        bounds = shapes.total_bounds.reshape(2, 2) * scale.to_scale_vector(("x", "y"))
    if not np.isfinite(bounds).all():
        raise ReaderFormatError(
            context=BOUNDARIES_CONTEXT,
            path=path,
            found="nonfinite transformed bounds",
            expected="finite boundary coordinates in micrometres",
        )

    if instance_ids is not None and not shapes.index.equals(instance_ids):
        positions = shapes.index.get_indexer(instance_ids)
        if len(shapes) != len(instance_ids) or (positions < 0).any():
            raise ReaderFormatError(
                context=BOUNDARIES_CONTEXT,
                path=path,
                found="boundary/cell ID disagreement",
                expected="identical cell populations",
            )
        if align:
            return shapes.iloc[positions]
    return shapes


def retained_rows(
    shapes: gpd.GeoDataFrame, policy: InvalidGeometryPolicy, path: ArtifactFile
) -> NDArray[np.bool_] | None:
    """Return a common filter for polygons, circles and table rows, or ``None`` to keep all."""
    if policy == "keep":
        return None
    invalid = invalid_geometry_mask(shapes.geometry.to_numpy())
    if policy == "raise":
        raise_invalid_geometries(invalid, shapes.index, context=BOUNDARIES_CONTEXT, path=path)
    if invalid.all():
        raise ReaderFormatError(
            context=BOUNDARIES_CONTEXT,
            path=path,
            found="all boundaries dropped, leaving an empty element",
            expected="at least one retained cell boundary",
        )
    return ~invalid if invalid.any() else None


def make_circles(cells: pd.DataFrame, xy: NDArray[np.float64], *, frame: str, path: ArtifactFile) -> gpd.GeoDataFrame:
    """Use physical centroids and square-micrometre areas of surviving cells."""
    areas = cells["area"].to_numpy(dtype=np.float64)
    if not len(areas) or (areas <= 0).any():
        raise ReaderFormatError(
            context=CELLS_CONTEXT,
            path=path,
            found="empty population or nonpositive cell area",
            expected="positive cell areas for centroid circles",
        )
    # Keep even the smallest positive float64 area representable.
    radii = np.sqrt(areas / np.pi)
    tiny = areas < np.finfo(np.float64).tiny * np.pi
    radii[tiny] = np.sqrt(areas[tiny]) / np.sqrt(np.pi)
    circles = gpd.GeoDataFrame(
        {"geometry": gpd.points_from_xy(xy[:, 0], xy[:, 1]), "radius": radii}, index=cells.index.rename("instance_id")
    )
    return ShapesModel.parse(circles, transformations={frame: Identity()})
