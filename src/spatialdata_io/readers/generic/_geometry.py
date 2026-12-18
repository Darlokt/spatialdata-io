"""Build eager shapes from strict UTF-8 polygon collections.

Feature IDs are optional. Validate selected IDs before topology filtering
and retain the order of surviving geometries and their literal coordinates.
Properties and CRS declarations are discarded. No reprojection is performed.

References
----------
https://www.rfc-editor.org/rfc/rfc7946.html#section-3.2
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

_CONTEXT = SourceIdentity("generic", "GeoJSON shapes")
_FEATURE_IDS = "a unique nonempty string or signed 64-bit integer 'id' on every Feature, all of the same type"


_EXPECTED_GEOMETRY = "a nonempty collection of finite 2D Polygon or MultiPolygon geometries"


def _feature_index(identifiers: list[object]) -> pd.Index:
    """Build an index of unique UTF-8 strings or signed 64-bit integers.

    Validate the literal JSON types before pandas can coerce mixed values.
    In particular, a boolean cannot stand in for its corresponding integer.
    """
    identifier_type = type(identifiers[0])
    for position, identifier in enumerate(identifiers):
        if type(identifier) is not identifier_type or not (
            (isinstance(identifier, str) and identifier) or (type(identifier) is int and -(2**63) <= identifier < 2**63)
        ):
            message = f"Expected {_FEATURE_IDS}. Found Feature id {identifier!r} at position {position}."
            raise ReaderFormatError(message)

    dtype = pd.StringDtype(storage="pyarrow", na_value=float("nan")) if identifier_type is str else "int64"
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


def _feature_rows(document: dict[str, object], *, use_feature_ids: bool) -> tuple[list[object], list[object]]:
    """Validate each feature's structure before parsing coordinates or checking topology."""
    identifiers: list[object] = []
    features = document.get("features")
    if not isinstance(features, list):
        message = f"Expected {_EXPECTED_GEOMETRY}. Found missing or malformed features."
        raise ReaderFormatError(message)

    geometries: list[object] = []
    for position, feature in enumerate(features):
        if not isinstance(feature, dict) or feature.get("type") != "Feature":
            message = f"Expected {_EXPECTED_GEOMETRY}. Found malformed feature {position}."
            raise ReaderFormatError(message)
        if "properties" not in feature or (
            feature["properties"] is not None and not isinstance(feature["properties"], dict)
        ):
            message = f"Expected {_EXPECTED_GEOMETRY}. Found feature {position} requires object or null properties."
            raise ReaderFormatError(message)
        geometries.append(feature.get("geometry"))
        if use_feature_ids:
            identifiers.append(feature.get("id"))
    return geometries, identifiers


def _geojson_rows(document: dict[str, object], *, use_feature_ids: bool) -> tuple[list[object], pd.Index]:
    """Return geometries and their index in source order."""
    kind = document.get("type")
    identifiers: list[object] = []
    if kind == "FeatureCollection":
        geometries, identifiers = _feature_rows(document, use_feature_ids=use_feature_ids)
    elif kind == "GeometryCollection":
        if use_feature_ids:
            message = "Expected a FeatureCollection with Feature IDs. Found a GeometryCollection."
            raise ReaderFormatError(message)
        members = document.get("geometries")
        if not isinstance(members, list):
            message = f"Expected {_EXPECTED_GEOMETRY}. Found missing or malformed geometries."
            raise ReaderFormatError(message)
        geometries = members
    else:
        message = f"Expected {_EXPECTED_GEOMETRY}. Found unsupported top-level type {kind!r}."
        raise ReaderFormatError(message)

    if not geometries:
        message = f"Expected {_EXPECTED_GEOMETRY}. Found an empty collection."
        raise ReaderFormatError(message)
    index = _feature_index(identifiers) if use_feature_ids else pd.RangeIndex(len(geometries))
    return geometries, index


@dataclass(frozen=True, slots=True)
class PolygonInput:
    """Coordinate frame, index choice and topology policy for one polygon collection."""

    coordinate_system: str
    use_feature_ids: bool
    policy: Literal["keep", "drop", "raise"]
    context = _CONTEXT

    def read(self, file: ArtifactFile) -> GeoDataFrame:
        """Build shapes in source order using the declared coordinate frame.

        Validate identifiers and ring structure before applying the topology
        policy. Dropping rows preserves the remaining source index and must
        leave at least one geometry.
        """
        with reading(_CONTEXT, file):
            document = read_json_object(file)
            rows, index = _geojson_rows(document, use_feature_ids=self.use_feature_ids)
            geometries = geojson_polygons(rows)
            frame = gpd.GeoDataFrame(geometry=geometries, index=index)

            if self.policy != "keep":
                invalid = invalid_geometry_mask(geometries)
                if self.policy == "raise":
                    raise_invalid_geometries(invalid, index)
                elif invalid.any():
                    frame = frame.loc[~invalid]
                    if frame.empty:
                        message = (
                            f"Expected {_EXPECTED_GEOMETRY}. Found all geometries dropped, leaving an empty element."
                        )
                        raise ReaderFormatError(message)

        return ShapesModel.parse(frame, transformations={self.coordinate_system: Identity()})
