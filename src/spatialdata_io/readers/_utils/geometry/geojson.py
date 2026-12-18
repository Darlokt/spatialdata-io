"""Construct GeoJSON Polygon and MultiPolygon geometries from strict JSON without repair."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import shapely

from spatialdata_io.readers._utils.errors import ReaderFormatError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray


_MIN_RING_VERTICES = 4
_SPATIAL_DIMENSIONS = 2


def _ring_violation(ring: object) -> str | None:
    """Describe the first structural violation of one decoded ring, if any."""
    # Shapely would close an open ring implicitly, so closure is checked here.
    if not isinstance(ring, list) or len(ring) < _MIN_RING_VERTICES or ring[0] != ring[-1]:
        return "an unclosed, short or malformed ring"
    for vertex in ring:
        if not isinstance(vertex, list) or len(vertex) != _SPATIAL_DIMENSIONS:
            return "a nonplanar or malformed vertex"
        # Exact types reject bool and numeric strings that NumPy would coerce.
        if any(type(value) not in (int, float) for value in vertex):
            return "a nonnumeric coordinate"
    return None


def _polygon_parts(geometry: object, position: int) -> tuple[bool, list[object]]:
    """Expose the parts of either GeoJSON polygon type at the same nesting depth.

    Remember the declared type because a MultiPolygon containing just one
    part must remain a MultiPolygon in the result.
    """
    if not isinstance(geometry, dict) or geometry.get("type") not in ("Polygon", "MultiPolygon"):
        message = (
            f"Expected GeoJSON Polygon or MultiPolygon geometries. Found a missing or nonpolygon geometry {position}."
        )
        raise ReaderFormatError(message)

    coordinates = geometry.get("coordinates")
    if not isinstance(coordinates, list) or not coordinates:
        message = (
            f"Expected nonempty Polygon or MultiPolygon coordinates. "
            f"Found empty or malformed coordinates in geometry {position}."
        )
        raise ReaderFormatError(message)

    if geometry["type"] == "Polygon":
        return True, [coordinates]
    return False, coordinates


def geojson_polygons(geometries: Sequence[object], /) -> NDArray[np.object_]:
    """Return Shapely geometries for decoded GeoJSON geometry objects.

    Parameters
    ----------
    geometries
        Borrowed GeoJSON geometry objects decoded by the strict JSON reader
        (``read_json_object``), whose numbers are finite and within the float
        range. Each object supplies one output row and remains unchanged.

    Returns
    -------
    numpy.ndarray
        One-dimensional object array of ``Polygon`` and ``MultiPolygon`` values
        in source order, with source vertices, holes and part order.

    Raises
    ------
    ReaderFormatError
        If a geometry is missing, nonpolygonal or empty, or a ring is open,
        shorter than four vertices, nonplanar or nonnumeric. Nothing is closed,
        reprojected or repaired.

    Notes
    -----
    Coordinates become float64, so integers beyond ``2**53`` may round.
    Use :func:`invalid_geometry_mask` to classify topology after construction.
    Coordinates are validated in Python, then every geometry is built in one
    vectorized ragged-array call instead of one Shapely object per feature.
    """
    rings: list[NDArray[np.float64]] = []
    # Offsets of the ragged MultiPolygon layout: rings -> parts -> geometries.
    part_rings = [0]
    geometry_parts = [0]
    is_polygon = np.empty(len(geometries), dtype=np.bool_)

    for position, geometry in enumerate(geometries):
        is_polygon[position], parts = _polygon_parts(geometry, position)
        for polygon in parts:
            if not isinstance(polygon, list) or not polygon:
                message = (
                    f"Expected a shell ring followed by optional hole rings. "
                    f"Found missing polygon rings in geometry {position}."
                )
                raise ReaderFormatError(message)

            for ring in polygon:
                violation = _ring_violation(ring)
                if violation is not None:
                    message = (
                        f"Expected closed 2D rings of at least four numeric vertices. "
                        f"Found {violation} in geometry {position}."
                    )
                    raise ReaderFormatError(message)
                rings.append(np.array(ring, dtype=np.float64))

            part_rings.append(len(rings))
        geometry_parts.append(len(part_rings) - 1)

    if not rings:
        return np.empty(0, dtype=object)

    ring_vertices = np.cumsum([0, *(len(ring) for ring in rings)], dtype=np.int64)
    result = shapely.from_ragged_array(
        shapely.GeometryType.MULTIPOLYGON,
        np.concatenate(rings),
        (ring_vertices, np.asarray(part_rings, dtype=np.int64), np.asarray(geometry_parts, dtype=np.int64)),
    )

    # Restore only the rows originally declared as Polygon.
    result[is_polygon] = shapely.get_geometry(result[is_polygon], 0)
    return result
