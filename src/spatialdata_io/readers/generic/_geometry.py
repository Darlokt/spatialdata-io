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

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.geometry.geojson import geojson_polygons
from spatialdata_io.readers._utils.geometry.policy import (
    invalid_geometry_mask,
    raise_invalid_geometries,
)
from spatialdata_io.readers._utils.metadata.json import read_json_object

if TYPE_CHECKING:
    from pathlib import Path

    from geopandas import GeoDataFrame

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_CONTEXT = ReaderErrorContext("generic", "GeoJSON shapes")
_FEATURE_IDS = "a unique nonempty string or signed 64-bit integer 'id' on every Feature, all of the same type"


def _error(path: Path, found: str) -> ReaderFormatError:
    """Describe a malformed polygon collection at its source path."""
    return ReaderFormatError(
        context=_CONTEXT,
        path=path,
        found=found,
        expected="a nonempty collection of finite 2D Polygon or MultiPolygon geometries",
    )


def _feature_index(identifiers: list[object], path: Path) -> pd.Index:
    """Build an index of unique UTF-8 strings or signed 64-bit integers.

    Validate the literal JSON types before pandas can coerce mixed values.
    In particular, a boolean cannot stand in for its corresponding integer.
    """
    identifier_type = type(identifiers[0])
    for position, identifier in enumerate(identifiers):
        if type(identifier) is not identifier_type or not (
            (isinstance(identifier, str) and identifier) or (type(identifier) is int and -(2**63) <= identifier < 2**63)
        ):
            raise ReaderFormatError(
                context=_CONTEXT,
                path=path,
                found=f"Feature id {identifier!r} at position {position}",
                expected=_FEATURE_IDS,
            )

    dtype = pd.StringDtype(storage="pyarrow", na_value=float("nan")) if identifier_type is str else "int64"
    try:
        index = pd.Index(identifiers, dtype=dtype)
    except UnicodeEncodeError as error:
        raise ReaderFormatError(
            context=_CONTEXT, path=path, found="a Feature id that cannot be encoded as UTF-8", expected=_FEATURE_IDS
        ) from error

    if not index.is_unique:
        duplicate = identifiers[int(index.duplicated().argmax())]
        raise ReaderFormatError(
            context=_CONTEXT, path=path, found=f"duplicate Feature id {duplicate!r}", expected=_FEATURE_IDS
        )
    return index


def _feature_rows(
    document: dict[str, object], path: Path, *, use_feature_ids: bool
) -> tuple[list[object], list[object]]:
    """Validate each feature's structure before parsing coordinates or checking topology."""
    identifiers: list[object] = []
    features = document.get("features")
    if not isinstance(features, list):
        raise _error(path, "missing or malformed features")

    geometries: list[object] = []
    for position, feature in enumerate(features):
        if not isinstance(feature, dict) or feature.get("type") != "Feature":
            raise _error(path, f"malformed feature {position}")
        if "properties" not in feature or (
            feature["properties"] is not None and not isinstance(feature["properties"], dict)
        ):
            raise _error(path, f"feature {position} requires object or null properties")
        geometries.append(feature.get("geometry"))
        if use_feature_ids:
            identifiers.append(feature.get("id"))
    return geometries, identifiers


def _geojson_rows(document: dict[str, object], path: Path, *, use_feature_ids: bool) -> tuple[list[object], pd.Index]:
    """Return geometries and their index in source order."""
    kind = document.get("type")
    identifiers: list[object] = []
    if kind == "FeatureCollection":
        geometries, identifiers = _feature_rows(document, path, use_feature_ids=use_feature_ids)
    elif kind == "GeometryCollection":
        if use_feature_ids:
            raise ReaderFormatError(
                context=_CONTEXT,
                path=path,
                found="a GeometryCollection",
                expected="a FeatureCollection with Feature IDs",
            )
        members = document.get("geometries")
        if not isinstance(members, list):
            raise _error(path, "missing or malformed geometries")
        geometries = members
    else:
        raise _error(path, f"unsupported top-level type {kind!r}")

    if not geometries:
        raise _error(path, "an empty collection")
    index = _feature_index(identifiers, path) if use_feature_ids else pd.RangeIndex(len(geometries))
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
        document = read_json_object(file, context=_CONTEXT)
        rows, index = _geojson_rows(document, file, use_feature_ids=self.use_feature_ids)
        geometries = geojson_polygons(rows, context=_CONTEXT, path=file)
        frame = gpd.GeoDataFrame(geometry=geometries, index=index)

        if self.policy != "keep":
            invalid = invalid_geometry_mask(geometries)
            if self.policy == "raise":
                raise_invalid_geometries(invalid, index, context=_CONTEXT, path=file)
            elif invalid.any():
                frame = frame.loc[~invalid]
                if frame.empty:
                    raise _error(file, "all geometries dropped, leaving an empty element")

        return ShapesModel.parse(frame, transformations={self.coordinate_system: Identity()})
