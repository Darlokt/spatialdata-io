"""Unit tests for generic GeoJSON model construction."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import shapely
from shapely.geometry import MultiPolygon, Polygon, box
from spatialdata.transformations import Identity, get_transformation

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.generic import geojson
from tests.integration.readers.generic._fixtures import write_geojson

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Literal


class TestGeojson:
    """Validate the shape-model boundary."""

    @pytest.mark.parametrize("collection", [False, True])
    def test_preserves_vertices_holes_parts_and_positional_identity(self, tmp_path: Path, *, collection: bool) -> None:
        polygon = Polygon([(0, 0), (5, 0), (5, 5), (0, 5)], holes=[[(1, 1), (1, 2), (2, 2), (2, 1)]])
        multipart = MultiPolygon([polygon, Polygon([(8, 0), (9, 0), (8, 1)])])
        source = [polygon, multipart]
        path = write_geojson(tmp_path / "shapes.geojson", source, collection=collection)

        result = geojson(path, coordinate_system="source")

        assert result.index.tolist() == [0, 1]
        assert result.columns.tolist() == ["geometry"]
        assert result.crs is None
        assert get_transformation(result, get_all=True) == {"source": Identity()}
        assert shapely.equals_exact(result.geometry, source, 0).all()

    def test_default_ignores_source_ids_even_when_ambiguous(self, tmp_path: Path) -> None:
        source = [Polygon([(x, 0), (x + 1, 0), (x, 1)]) for x in (6, 4, 2, 0)]
        path = write_geojson(tmp_path / "shapes.geojson", source, feature_ids=["007", None, "007", 2**63])

        result = geojson(path, coordinate_system="source")

        assert result.index.tolist() == [0, 1, 2, 3]
        assert result.columns.tolist() == ["geometry"]
        assert shapely.equals_exact(result.geometry, source, 0).all()

    @pytest.mark.parametrize("option", [None, 0, 1, "true"])
    def test_rejects_nonboolean_feature_id_option_before_io(self, tmp_path: Path, option: object) -> None:
        with pytest.raises(TypeError, match="use_feature_ids"):
            geojson(tmp_path / "missing.geojson", coordinate_system="source", use_feature_ids=cast("bool", option))

    def test_feature_ids_follow_the_same_geometries_when_reordered(self, tmp_path: Path) -> None:
        source = [Polygon([(x, 0), (x + 1, 0), (x, 1)]) for x in (6, 4, 2, 0)]
        identifiers = ["007", "7", "  NA ", "細胞"]
        first = write_geojson(tmp_path / "first.geojson", source, feature_ids=identifiers)
        second = write_geojson(tmp_path / "second.geojson", source[::-1], feature_ids=identifiers[::-1])

        original = geojson(first, coordinate_system="source", use_feature_ids=True)
        reordered = geojson(second, coordinate_system="source", use_feature_ids=True)

        assert original.index.tolist() == identifiers
        assert reordered.index.tolist() == identifiers[::-1]
        assert shapely.equals_exact(original.geometry, source, 0).all()
        assert shapely.equals_exact(reordered.geometry.loc[identifiers], source, 0).all()

    @pytest.mark.parametrize(
        ("identifiers", "found"),
        [
            (["007", None], "at position 1"),
            (["007", ""], "at position 1"),
            (["007", 7], "at position 1"),
            ([7, "007"], "at position 1"),
            ([1, True], "at position 1"),
            ([1, 2.0], "at position 1"),
            ([1, 2**63], "at position 1"),
            ([1, -(2**63) - 1], "at position 1"),
            ([1, {"id": 2}], "at position 1"),
            (["007", "\ud800"], "cannot be encoded as UTF-8"),
            (["007", "007"], "duplicate Feature id '007'"),
            ([7, 7], "duplicate Feature id 7"),
        ],
    )
    def test_rejects_invalid_feature_ids_before_geometry_drop(
        self, tmp_path: Path, identifiers: list[object], found: str
    ) -> None:
        valid = Polygon([(0, 0), (2, 0), (0, 2)])
        invalid = Polygon([(0, 0), (2, 2), (2, 0), (0, 2)])
        path = write_geojson(tmp_path / "shapes.geojson", [valid, invalid], feature_ids=identifiers)

        with pytest.raises(ReaderFormatError, match=found) as caught:
            geojson(path, coordinate_system="source", use_feature_ids=True, invalid_geometries="drop")

        assert any(str(path) in note for note in caught.value.__notes__)

    def test_requires_a_top_level_id(self, tmp_path: Path) -> None:
        path = tmp_path / "shapes.geojson"
        path.write_text(
            '{"type":"FeatureCollection","features":[{"type":"Feature","properties":{"id":"007"},'
            '"geometry":{"type":"Polygon","coordinates":[[[0,0],[1,0],[0,1],[0,0]]]}}]}'
        )

        with pytest.raises(ReaderFormatError, match="'id' on every Feature"):
            geojson(path, coordinate_system="source", use_feature_ids=True)

    def test_feature_ids_require_a_feature_collection(self, tmp_path: Path) -> None:
        path = write_geojson(tmp_path / "shapes.geojson", [Polygon([(0, 0), (1, 0), (0, 1)])], collection=True)

        with pytest.raises(ReaderFormatError, match="a FeatureCollection with Feature IDs"):
            geojson(path, coordinate_system="source", use_feature_ids=True)

    def test_topology_error_reports_the_feature_id(self, tmp_path: Path) -> None:
        invalid = Polygon([(0, 0), (2, 2), (2, 0), (0, 2)])
        path = write_geojson(tmp_path / "shapes.geojson", [invalid], feature_ids=["cell-007"])

        with pytest.raises(ReaderFormatError, match=r"invalid geometries.*cell-007"):
            geojson(path, coordinate_system="source", use_feature_ids=True, invalid_geometries="raise")

    @pytest.mark.parametrize("policy", ["keep", "drop", "raise"])
    def test_topology_policy(self, tmp_path: Path, policy: Literal["keep", "drop", "raise"]) -> None:
        valid = Polygon([(0, 0), (2, 0), (0, 2)])
        invalid = Polygon([(0, 0), (2, 2), (2, 0), (0, 2)])
        path = write_geojson(tmp_path / "shapes.geojson", [valid, invalid, valid])

        if policy == "raise":
            with pytest.raises(ReaderFormatError, match="invalid geometries"):
                geojson(path, coordinate_system="source", invalid_geometries=policy)
            return
        result = geojson(path, coordinate_system="source", invalid_geometries=policy)
        assert result.index.tolist() == ([0, 2] if policy == "drop" else [0, 1, 2])
        if policy == "keep":
            assert shapely.equals_exact(result.geometry.iloc[1], invalid, 0)

    @pytest.mark.parametrize("policy", ["drop", "raise"])
    def test_valid_features_retain_geometry_and_identity(
        self, tmp_path: Path, policy: Literal["drop", "raise"]
    ) -> None:
        source = [Polygon([(0, 0), (2, 0), (0, 2)]), Polygon([(3, 0), (5, 0), (3, 2)])]
        path = write_geojson(tmp_path / "shapes.geojson", source)

        result = geojson(path, coordinate_system="source", invalid_geometries=policy)

        assert result.index.tolist() == [0, 1]
        assert shapely.equals_exact(result.geometry, source, 0).all()

    @pytest.mark.parametrize("policy", ["keep", "drop", "raise"])
    def test_later_malformed_geometry_always_fails(
        self, tmp_path: Path, policy: Literal["keep", "drop", "raise"]
    ) -> None:
        path = write_geojson(tmp_path / "shapes.geojson", [Polygon([(0, 0), (2, 0), (0, 2)]), None])
        with pytest.raises(ReaderFormatError):
            geojson(path, coordinate_system="source", invalid_geometries=policy)

    def test_all_dropped_fails(self, tmp_path: Path) -> None:
        path = write_geojson(tmp_path / "shapes.geojson", [Polygon([(0, 0), (2, 2), (2, 0), (0, 2)])])
        with pytest.raises(ReaderFormatError, match=r"empty|all"):
            geojson(path, coordinate_system="source", invalid_geometries="drop")

    @pytest.mark.parametrize(
        "payload",
        [
            "{}",
            "[]",
            '{"type":"FeatureCollection","features":[]}',
            '{"type":"Polygon","coordinates":[]}',
            '{"type":"FeatureCollection","features":null}',
            '{"type":"FeatureCollection","features":[{}]}',
            '{"type":"GeometryCollection","geometries":null}',
            "{bad-json",
        ],
    )
    def test_unsupported_or_empty_document(self, tmp_path: Path, payload: str) -> None:
        path = tmp_path / "shapes.geojson"
        path.write_text(payload)
        with pytest.raises(ReaderFormatError):
            geojson(path, coordinate_system="source")

    def test_nonfinite_coordinates(self, tmp_path: Path) -> None:
        path = write_geojson(tmp_path / "shapes.geojson", [Polygon([(0, 0), (np.inf, 0), (0, 2)])])
        with pytest.raises(ReaderFormatError):
            geojson(path, coordinate_system="source")

    def test_invalid_policy_precedes_io(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="invalid_geometries"):
            geojson(tmp_path / "missing", coordinate_system="source", invalid_geometries="repair")  # pyrefly: ignore[bad-argument-type] - Invalid runtime input.

    def test_rejects_missing_and_directory_sources(self, tmp_path: Path) -> None:
        missing = tmp_path / "missing.geojson"
        directory = tmp_path / "shapes.geojson"
        directory.mkdir()

        with pytest.raises(FileNotFoundError, match=r"generic GeoJSON shapes") as caught:
            geojson(missing, coordinate_system="source")
        with pytest.raises(IsADirectoryError) as wrong_kind:
            geojson(directory, coordinate_system="source")
        assert wrong_kind.value.filename == str(directory)

        assert caught.value.filename == str(missing)

    def test_expands_user_home(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        write_geojson(tmp_path / "shapes.geojson", [Polygon([(0, 0), (2, 0), (0, 2)])])

        result = geojson("~/shapes.geojson", coordinate_system="source")

        assert result.index.tolist() == [0]

    @pytest.mark.parametrize(
        ("payload", "found"),
        [
            (b"\xff", "not valid UTF-8"),
            (b'{"type":"GeometryCollection","type":"FeatureCollection","geometries":[]}', "duplicate object name"),
            (
                (
                    b'{"type":"GeometryCollection","geometries":[{"type":"Polygon",'
                    b'"coordinates":[[[0,0],[1,0],[1,1],[0,0]]],"coordinates":[[[0,0],[5,0],[5,5],[0,0]]]}]}'
                ),
                "duplicate object name",
            ),
            (
                (
                    b'{"type":"GeometryCollection","geometries":[{"type":"Polygon",'
                    b'"coordinates":[[[0,0],[NaN,0],[1,1],[0,0]]]}]}'
                ),
                "nonstandard non-finite",
            ),
        ],
        ids=["utf8", "duplicate-document-name", "duplicate-geometry-name", "nan-constant"],
    )
    def test_rejects_nonstrict_json(self, tmp_path: Path, payload: bytes, found: str) -> None:
        path = tmp_path / "shapes.geojson"
        path.write_bytes(payload)

        with pytest.raises(ReaderFormatError, match=found) as caught:
            geojson(path, coordinate_system="source")

        assert any(str(path) in note for note in caught.value.__notes__)

    # The shared GeoJSON boundary owns the complete structural permutations.
    @pytest.mark.parametrize(
        ("geometry", "found"),
        [
            ({"type": "Polygon", "coordinates": [[[0, 0], [2, 0], [0, 2]]]}, "unclosed"),
            ({"type": "Polygon", "coordinates": [[[0, 0], [True, 0], [0, 2], [0, 0]]]}, "nonnumeric"),
        ],
    )
    def test_malformed_rings_are_never_repaired_or_coerced(
        self, tmp_path: Path, geometry: dict[str, object], found: str
    ) -> None:
        path = tmp_path / "shapes.geojson"
        path.write_text(json.dumps({"type": "GeometryCollection", "geometries": [geometry]}))
        with pytest.raises(ReaderFormatError, match=found):
            geojson(path, coordinate_system="source")

    @pytest.mark.parametrize("properties", ["", '"properties":12,', '"properties":[],'])
    def test_feature_envelope_precedes_drops(self, tmp_path: Path, properties: str) -> None:
        path = tmp_path / "bad.geojson"
        path.write_text(
            '{"type":"FeatureCollection","features":[{"type":"Feature",' + properties + '"geometry":null}]}'
        )
        with pytest.raises(ReaderFormatError, match="properties"):
            geojson(path, coordinate_system="source", invalid_geometries="drop")

    @pytest.mark.parametrize(
        ("kind", "unexpected"),
        [
            ("FeatureCollection", "geometries"),
            ("GeometryCollection", "features"),
            ("Feature", "coordinates"),
            ("Polygon", "properties"),
            ("Polygon", "geometries"),
        ],
    )
    def test_conflicting_geojson_members_fail_before_filtering(
        self, tmp_path: Path, kind: str, unexpected: str
    ) -> None:
        path = write_geojson(tmp_path / "conflict.geojson", [box(0, 0, 1, 1)], collection=kind == "GeometryCollection")
        document = json.loads(path.read_bytes())
        target = document
        if kind == "Feature":
            target = document["features"][0]
        elif kind == "Polygon":
            target = document["features"][0]["geometry"]
        target[unexpected] = []
        path.write_text(json.dumps(document))

        with pytest.raises(ReaderFormatError, match=rf"{kind}.*{unexpected}") as caught:
            geojson(path, coordinate_system="pixels", invalid_geometries="drop")
        assert any(str(path) in note for note in caught.value.__notes__)

    def test_foreign_members_and_feature_properties_do_not_define_geometry(self, tmp_path: Path) -> None:
        path = tmp_path / "regions.geojson"
        path.write_text(
            '{"type":"FeatureCollection","metadata":{"features":[]},'
            '"features":[{"type":"Feature","properties":{"coordinates":[1,2]},'
            '"geometry":{"type":"Polygon","coordinates":[[[0,0],[1,0],[0,1],[0,0]]]}}]}'
        )
        shapes = geojson(path, coordinate_system="pixels")
        assert shapes.geometry.iloc[0].equals_exact(Polygon([(0, 0), (1, 0), (0, 1)]), 0)
