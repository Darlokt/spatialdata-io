"""Preserve explicit boundary identity and physical area-derived circles."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import LineString, MultiPolygon, Polygon
from spatialdata.transformations import Identity, Scale, get_transformation

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.seqfish._geometry import make_circles, read_boundaries, retained_rows

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from pytest_mock import MockerFixture
    from shapely.geometry.base import BaseGeometry


def _write_boundaries(
    path: Path, geometries: Sequence[BaseGeometry | None], ids: tuple[str, ...] | None
) -> ArtifactFile:
    """Write source Feature IDs independently of row positions and properties."""
    features = []
    for position, geometry in enumerate(geometries):
        identifier = f'"id":{json.dumps(ids[position])},' if ids is not None else ""
        encoded = shapely.to_geojson(geometry) if geometry is not None else "null"
        features.append(f'{{"type":"Feature",{identifier}"geometry":{encoded},"properties":{{}}}}')
    path.write_text('{"type":"FeatureCollection","features":[' + ",".join(features) + "]}", encoding="utf-8")
    return ArtifactFile(path)


class TestReadBoundaries:
    """Align source IDs exactly while preserving holes and multipart geometry."""

    def test_missing_geometry_reports_the_source_artifact(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "boundaries.geojson")
        path.write_text(
            '{"type":"FeatureCollection","features":[{"type":"Feature","id":9,"properties":null}]}', encoding="utf-8"
        )
        with pytest.raises(ReaderFormatError, match=r"missing Feature\.geometry") as caught:
            read_boundaries(path, instance_ids=pd.Index([9]), align=True, scale=Scale([1, 1], axes=("x", "y")))
        assert any(str(path) in note for note in caught.value.__notes__)

    def test_keep_preserves_invalid_source_topology(self, tmp_path: Path) -> None:
        invalid = Polygon([(0, 0), (2, 2), (2, 0), (0, 2)])
        path = _write_boundaries(tmp_path / "boundaries.geojson", [invalid], ("9",))

        result = read_boundaries(
            path, instance_ids=pd.Index([9]), align=True, scale=Scale([0.25, 0.5], axes=("y", "x"))
        )

        assert result.index.tolist() == [9]
        assert shapely.equals_exact(result.geometry.iloc[0], invalid, 0)
        assert not result.geometry.is_valid.iloc[0]

    @pytest.mark.parametrize("identifiers", [(70001, 2), (2**64 - 1, 2**64 - 2)])
    def test_reordered_explicit_ids_preserve_geometry_and_holes(
        self, tmp_path: Path, identifiers: tuple[int, int]
    ) -> None:
        polygon = Polygon([(0, 0), (4, 0), (4, 4), (0, 4)], holes=[[(1, 1), (2, 1), (2, 2), (1, 2)]])
        multipart = MultiPolygon([Polygon([(5, 0), (6, 0), (6, 1), (5, 1)]), Polygon([(8, 0), (9, 0), (9, 1), (8, 1)])])
        path = _write_boundaries(
            tmp_path / "boundaries.geojson",
            [multipart, polygon],
            tuple(str(identifier) for identifier in reversed(identifiers)),
        )
        scale = Scale([0.25, 0.5], axes=("y", "x"))

        result = read_boundaries(path, instance_ids=pd.Index(identifiers, dtype="uint64"), align=True, scale=scale)

        assert result.index.tolist() == list(identifiers)
        assert result.geometry.iloc[0].equals(polygon)
        assert result.geometry.iloc[1].equals(multipart)

    @pytest.mark.parametrize("ids", [None, ("1", "1"), ("0", "2"), ("1", "3")])
    def test_missing_duplicate_invalid_or_mismatched_ids(self, tmp_path: Path, ids: tuple[str, ...] | None) -> None:
        polygon = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        path = _write_boundaries(tmp_path / "boundaries.geojson", [polygon, polygon], ids)
        with pytest.raises(ReaderFormatError):
            read_boundaries(path, instance_ids=pd.Index([1, 2]), align=True, scale=Scale([1, 1], axes=("y", "x")))

    @pytest.mark.parametrize("invalid", ["null", "empty", "line", "z", "nonfinite", "population"])
    def test_invalid_geometry_or_population_fails(self, tmp_path: Path, invalid: str) -> None:
        geometry: BaseGeometry | None = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        if invalid == "null":
            geometry = None
        elif invalid == "empty":
            geometry = Polygon()
        elif invalid == "line":
            geometry = LineString([(0, 0), (1, 1)])
        elif invalid == "z":
            geometry = Polygon([(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)])
        elif invalid == "nonfinite":
            # GeoJSON encoding would replace infinity with null; retain the
            # malformed geometry at the storage boundary instead.
            geometry = Polygon([(0, 0), (float("inf"), 0), (1, 1), (0, 1)])
        path = _write_boundaries(tmp_path / "boundaries.geojson", [geometry], ("1",))
        with pytest.raises(ValueError, match=r"boundaries|Geometry|geometry|coordinates|polygon"):
            read_boundaries(
                path,
                instance_ids=pd.Index([1, 2] if invalid == "population" else [1]),
                align=True,
                scale=Scale([1, 1], axes=("y", "x")),
            )

    def test_empty_boundaries_fail(self, tmp_path: Path) -> None:
        path = _write_boundaries(tmp_path / "boundaries.geojson", [], ())
        with pytest.raises(ReaderFormatError, match="empty"):
            read_boundaries(path, instance_ids=pd.Index([1]), align=True, scale=Scale([1, 1], axes=("y", "x")))

    def test_source_failure_keeps_error_identity_and_context(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = ArtifactFile(tmp_path / "boundaries.geojson")
        error = OSError("injected source failure")
        mocker.patch("pathlib.Path.open", side_effect=error)
        with pytest.raises(OSError, match="injected") as caught:
            read_boundaries(path, instance_ids=pd.Index([1]), align=True, scale=Scale([1, 1], axes=("y", "x")))
        assert caught.value is error
        assert any("seqfish" in note and str(path) in note for note in error.__notes__)

    @pytest.mark.parametrize("property_id", ["2", None])
    def test_properties_cannot_substitute_for_top_level_identity(self, tmp_path: Path, property_id: str | None) -> None:
        path = tmp_path / "boundaries.geojson"
        identifier = '"id":"1",' if property_id is not None else ""
        path.write_text(
            '{"type":"FeatureCollection","features":[{"type":"Feature",'
            + identifier
            + '"properties":{"id":"2"},"geometry":{"type":"Polygon","coordinates":'
            + "[[[0,0],[1,0],[1,1],[0,1],[0,0]]]}}]}",
            encoding="utf-8",
        )
        with pytest.raises(ReaderFormatError, match=r"explicit positive|ID disagreement"):
            read_boundaries(
                ArtifactFile(path),
                instance_ids=pd.Index([2]),
                align=True,
                scale=Scale([1, 1], axes=("y", "x")),
            )


class TestMakeCircles:
    """Use owned physical centroids and positive square-micrometer areas."""

    def test_exact_ids_centers_and_radii_without_table_mutation(self, tmp_path: Path) -> None:
        cells = pd.DataFrame({"area": [np.pi, 4 * np.pi, np.nextafter(0.0, 1.0)]}, index=[70001, 2, 3])
        xy = np.array([[1.5, 2.5], [4.5, 6.5], [1.0, 2.0]])
        result = make_circles(cells, xy, frame="Roi1", path=ArtifactFile(tmp_path / "cells.csv"))
        assert result.index.tolist() == [70001, 2, 3]
        np.testing.assert_array_equal(result.geometry.x, xy[:, 0])
        np.testing.assert_array_equal(result.geometry.y, xy[:, 1])
        np.testing.assert_allclose(result["radius"].iloc[:2], [1, 2], rtol=1e-15)
        assert result["radius"].iloc[2] > 0
        assert get_transformation(result, to_coordinate_system="Roi1") == Identity()

    @pytest.mark.parametrize("areas", [[], [0.0]])
    def test_circles_need_positive_areas(self, tmp_path: Path, areas: list[float]) -> None:
        with pytest.raises(ReaderFormatError, match="nonpositive cell area"):
            make_circles(
                pd.DataFrame({"area": areas}),
                np.zeros((len(areas), 2)),
                frame="global",
                path=ArtifactFile(tmp_path / "cells.csv"),
            )


def test_invalid_topology_and_empty_survivors(tmp_path: Path) -> None:
    path = _write_boundaries(tmp_path / "polygons.geojson", [Polygon([(0, 0), (1, 1), (1, 0), (0, 1)])], ("1",))
    shapes = read_boundaries(path, instance_ids=None, align=False, scale=Scale([1, 1], axes=("x", "y")))
    with pytest.raises(ValueError, match="invalid"):
        retained_rows(shapes, "raise", path)
    with pytest.raises(ReaderFormatError, match="all boundaries dropped"):
        retained_rows(shapes, "drop", path)


@pytest.mark.parametrize(
    "values", [[True, 1], [1, 1.0], [[], None], [{}, None], [2**64, None], [-1, 2**63], ["\ud800", None]]
)
def test_invalid_scalar_properties(tmp_path: Path, values: list[object]) -> None:
    polygon = Polygon([(0, 0), (1, 0), (1, 1), (0, 0)])
    path = _write_boundaries(tmp_path / "boundaries.geojson", [polygon, polygon], ("1", "2"))
    document = json.loads(path.read_text())
    for feature, value in zip(document["features"], values, strict=True):
        feature["properties"]["annotation"] = value
    path.write_text(json.dumps(document))
    with pytest.raises(ReaderFormatError, match="annotation") as error:
        read_boundaries(path, instance_ids=None, align=False, scale=Scale([1, 1], axes=("x", "y")))
    assert any(str(path) in note for note in error.value.__notes__)


def test_overflow_after_boundary_transform(tmp_path: Path) -> None:
    polygon = Polygon([(0, 0), (2, 0), (2, 1), (0, 0)])
    path = _write_boundaries(tmp_path / "boundaries.geojson", [polygon], ("1",))
    with pytest.raises(ReaderFormatError, match="transformed bounds"):
        read_boundaries(path, instance_ids=None, align=False, scale=Scale([1e308, 1], axes=("x", "y")))
