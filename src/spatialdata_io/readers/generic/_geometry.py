"""Build eager shapes from strict UTF-8 polygon collections.

Feature IDs are optional. Validate selected IDs before topology filtering
and retain the order of surviving geometries and their literal coordinates.
Properties and CRS declarations are discarded. No reprojection is performed.

References
----------
https://www.rfc-editor.org/rfc/rfc7946.html#section-7.1
https://qupath.readthedocs.io/en/stable/docs/advanced/exporting_annotations.html
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import geopandas as gpd
import pandas as pd
from spatialdata.models import ShapesModel
from spatialdata.transformations import Identity

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, reading
from spatialdata_io.readers._utils.geometry.geojson import geojson_polygons
from spatialdata_io.readers._utils.geometry.policy import (
    invalid_geometry_mask,
    raise_invalid_geometries,
)
from spatialdata_io.readers._utils.metadata.json import read_json_object

if TYPE_CHECKING:
    from geopandas import GeoDataFrame

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_FEATURE_IDS = "a unique nonempty string or signed 64-bit integer 'id' on every Feature, all of the same type"

# RFC 7946 §7.1 reserves these members for specific object types. Other
# members and the contents of properties remain opaque to the reader.
_STRUCTURAL = frozenset({"features", "geometry", "properties", "geometries", "coordinates"})


def _check_members(obj: dict[str, object], forbidden: frozenset[str], position: int | None = None) -> None:
    if not forbidden.isdisjoint(obj):
        where = "" if position is None else f" at position {position}"
        message = f"GeoJSON {obj.get('type')!r}{where} cannot contain {sorted(forbidden.intersection(obj))!r}."
        raise ReaderFormatError(message)


def _feature_index(identifiers: list[object]) -> pd.Index:
    """Build an index of unique UTF-8 strings or signed 64-bit integers.

    Validate the literal JSON types before pandas can coerce mixed values.
    In particular, a boolean cannot stand in for its corresponding integer.
    """
    strings = isinstance(identifiers[0], str)
    for position, identifier in enumerate(identifiers):
        if strings:
            valid = isinstance(identifier, str) and bool(identifier)
        else:
            valid = type(identifier) is int and -(2**63) <= identifier < 2**63
        if not valid:
            message = f"Expected {_FEATURE_IDS}. Found Feature id {identifier!r} at position {position}."
            raise ReaderFormatError(message)

    dtype = pd.StringDtype(storage="pyarrow", na_value=float("nan")) if strings else "int64"
    try:
        index = pd.Index(identifiers, dtype=dtype)
    except UnicodeEncodeError as error:
        message = f"Expected {_FEATURE_IDS}. Found a Feature id that cannot be encoded as UTF-8."
        raise ReaderFormatError(message) from error

    if not index.is_unique:
        duplicate = identifiers[int(index.duplicated().argmax())]
        message = f"Expected {_FEATURE_IDS}. Found duplicate Feature id {duplicate!r}."
        raise ReaderFormatError(message)
    return index


def _geojson_rows(document: dict[str, object], *, use_feature_ids: bool) -> tuple[list[object], pd.Index]:
    """Extract one geometry and index entry per member before topology filtering."""
    kind = document.get("type")
    if kind not in ("FeatureCollection", "GeometryCollection"):
        message = f"Expected a FeatureCollection or GeometryCollection. Found {kind!r}."
        raise ReaderFormatError(message)

    field = "features" if kind == "FeatureCollection" else "geometries"
    _check_members(document, _STRUCTURAL - {field})
    members = document.get(field)
    if not isinstance(members, list) or not members:
        message = f"Expected a nonempty {field!r} array in the {kind}."
        raise ReaderFormatError(message)

    if kind == "GeometryCollection" and use_feature_ids:
        message = "Expected a FeatureCollection with Feature IDs. Found a GeometryCollection."
        raise ReaderFormatError(message)

    geometries: list[object] = []
    identifiers: list[object] = []
    forbidden_feature = _STRUCTURAL - {"geometry", "properties"}
    forbidden_polygon = _STRUCTURAL - {"coordinates"}
    for position, member in enumerate(members):
        geometry = member
        if kind == "FeatureCollection":
            if not isinstance(member, dict) or member.get("type") != "Feature":
                message = f"Expected a GeoJSON Feature at position {position}."
                raise ReaderFormatError(message)
            _check_members(member, forbidden_feature, position)
            properties = member.get("properties", ...)
            if properties is not None and not isinstance(properties, dict):
                message = f"Feature {position} requires object or null properties."
                raise ReaderFormatError(message)
            if use_feature_ids:
                identifiers.append(member.get("id"))
            geometry = member.get("geometry")
        if isinstance(geometry, dict):
            _check_members(geometry, forbidden_polygon, position)
        geometries.append(geometry)
    index = _feature_index(identifiers) if use_feature_ids else pd.RangeIndex(len(members))
    return geometries, index


@dataclass(frozen=True, slots=True)
class PolygonInput:
    """Coordinate frame, index choice and topology policy for one polygon collection."""

    coordinate_system: str
    use_feature_ids: bool
    policy: Literal["keep", "drop", "raise"]
    context = SourceIdentity("generic", "GeoJSON shapes")

    def read(self, file: ArtifactFile) -> GeoDataFrame:
        """Build shapes in source order using the declared coordinate frame.

        Validate identifiers and ring structure before applying the topology
        policy. Dropping rows preserves the remaining source index and must
        leave at least one geometry.
        """
        with reading(self.context, file):
            rows, index = _geojson_rows(read_json_object(file), use_feature_ids=self.use_feature_ids)
            geometries = geojson_polygons(rows)
            if self.policy != "keep":
                invalid = invalid_geometry_mask(geometries)
                if self.policy == "raise":
                    raise_invalid_geometries(invalid, index)
                elif invalid.all():
                    message = "Dropping all invalid geometries would leave an empty shapes element."
                    raise ReaderFormatError(message)
                elif invalid.any():
                    keep = ~invalid
                    geometries, index = geometries[keep], index[keep]

        frame = gpd.GeoDataFrame(geometry=geometries, index=index)
        return ShapesModel.parse(frame, transformations={self.coordinate_system: Identity()})
