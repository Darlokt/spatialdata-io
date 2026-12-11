"""Verify Pyxa native geometry, projection and whole-cell validation."""

from __future__ import annotations

import json
import sqlite3
from functools import partial
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import shapely
from numpy.testing import assert_array_equal
from spatialdata.transformations import Identity, Scale, get_transformation

from spatialdata_io.experimental.pyxa._geometry import read_boundaries
from spatialdata_io.experimental.pyxa._transforms import SegmentationCalibration
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture

    from spatialdata_io.readers._utils.geometry.policy import InvalidGeometryPolicy

_CALIBRATED = SegmentationCalibration(0.25, 0.5, 2.0)
_BOWTIE = shapely.Polygon([(0, 0), (1, 1), (0, 1), (1, 0), (0, 0)])
_VALID = shapely.box(3, 0, 4, 1)


def _write(path: Path, rows: list[tuple[str, int, shapely.Geometry | bytes | None]]) -> ArtifactFile:
    geodata = {
        "version": "1.0.0",
        "primary_column": "geometry",
        "columns": {"geometry": {"encoding": "WKB", "crs": None}},
    }
    identifiers, planes, geometries = zip(*rows, strict=True)
    frame = pa.table(
        {
            "ROI": ["region"] * len(rows),
            "FOV": ["001"] * len(rows),
            "ZIndex": planes,
            "Border": [i % 2 == 0 for i in range(len(rows))],
            "cell_id": identifiers,
            "geometry": pa.array(
                [
                    shapely.to_wkb(geometry) if isinstance(geometry, shapely.Geometry) else geometry
                    for geometry in geometries
                ],
                type=pa.binary(),
            ),
        }
    ).replace_schema_metadata({b"geo": json.dumps(geodata).encode()})
    pq.write_table(frame, path, row_group_size=1)
    return ArtifactFile(path)


@pytest.fixture
def footprint_workdir(tmp_path: Path, mocker: MockerFixture) -> Path:
    directory = tmp_path / "scratch"
    directory.mkdir()
    mocker.patch("spatialdata_io.experimental.pyxa._geometry._IN_MEMORY_FOOTPRINT_ROWS", 1)
    mocker.patch("spatialdata_io.experimental.pyxa._geometry._BATCH_ROWS", 1)
    mocker.patch("spatialdata_io.experimental.pyxa._geometry._PARALLEL_FOOTPRINT_CELLS", 2)
    mocker.patch(
        "spatialdata_io.experimental.pyxa._geometry.TemporaryDirectory", partial(TemporaryDirectory, dir=directory)
    )
    return directory


class TestReadBoundaries:
    def test_exact_native_planes_and_complete_footprints_across_batches(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        mocker.patch("spatialdata_io.experimental.pyxa._geometry._BATCH_ROWS", 2)
        ring = shapely.Polygon([(0, 0), (5, 0), (5, 5), (0, 5)], [[(1, 1), (2, 1), (2, 2), (1, 2)]])
        multi = shapely.MultiPolygon([ring, shapely.box(6, 0, 7, 1)])
        path = _write(tmp_path / "geometry.parquet", [("007", -2, multi), ("7", -2, _VALID), ("007", 0, _VALID)])
        result = read_boundaries(
            path,
            cell_ids=pd.Index(["7", "007", "unrepresented"], name="cell_id"),
            calibration=_CALIBRATED,
            boundaries="both",
            policy="keep",
        )
        planes = result["cell_boundaries_z"]
        assert planes["cell_id"].tolist() == ["007", "7", "007"]
        assert planes["ZIndex"].dtype == pd.ArrowDtype(pa.int64())
        assert planes["ZIndex"].tolist() == [-2, -2, 0]
        assert planes["Z_um"].tolist() == [-3.0, -3.0, 1.0]
        assert planes["Border"].tolist() == [True, False, True]
        assert planes["FOV"].tolist() == ["001"] * 3
        assert planes.index.tolist() == [0, 1, 2]
        assert shapely.to_wkb(planes.geometry.iloc[0]) == shapely.to_wkb(multi)
        assert get_transformation(planes, "global") == Scale([0.25, 0.5], axes=("x", "y"))
        footprints = result["cell_footprints"]
        assert footprints.index.tolist() == ["007", "7"]
        assert footprints.geometry.iloc[0].equals(multi)
        assert footprints.geometry.iloc[1].equals(_VALID)
        assert get_transformation(footprints, "global") == get_transformation(planes, "global")

    @pytest.mark.parametrize("policy", ["keep", "drop", "raise"])
    def test_disk_footprints_match_eager_geometry_and_source_order(
        self, tmp_path: Path, footprint_workdir: Path, policy: InvalidGeometryPolicy
    ) -> None:
        ring = shapely.Polygon([(0, 0), (5, 0), (5, 5), (0, 5)], [[(1, 1), (2, 1), (2, 2), (1, 2)]])
        multi = shapely.MultiPolygon([ring, shapely.box(6, 0, 7, 1)])
        path = _write(
            tmp_path / "geometry.parquet",
            [("007", 2, multi), ("7", -2, _VALID), ("007", -3, shapely.box(2, 2, 6, 4))],
        )
        cell_ids = pd.Index(["7", "unrepresented", "007"], name="cell_id")
        eager = read_boundaries(path, cell_ids=cell_ids, calibration=_CALIBRATED, boundaries="both", policy=policy)
        staged = read_boundaries(
            path, cell_ids=cell_ids, calibration=_CALIBRATED, boundaries="footprints", policy=policy
        )
        assert list(staged) == ["cell_footprints"]
        footprints = staged["cell_footprints"]
        assert footprints.index.tolist() == ["007", "7"]
        assert footprints.index.name == "cell_id"
        assert_array_equal(
            shapely.to_wkb(footprints.geometry.to_numpy()), shapely.to_wkb(eager["cell_footprints"].geometry.to_numpy())
        )
        assert get_transformation(footprints, "global") == Scale([0.25, 0.5], axes=("x", "y"))
        assert not list(footprint_workdir.iterdir())

    def test_disk_footprints_remove_whole_cells_or_raise_with_cell_ids(
        self, tmp_path: Path, footprint_workdir: Path
    ) -> None:
        path = _write(tmp_path / "geometry.parquet", [("a", 0, _VALID), ("b", 0, _VALID), ("a", 1, _BOWTIE)])
        cell_ids = pd.Index(["a", "b"])
        dropped = read_boundaries(
            path, cell_ids=cell_ids, calibration=_CALIBRATED, boundaries="footprints", policy="drop"
        )
        assert dropped["cell_footprints"].index.tolist() == ["b"]
        with pytest.raises(ReaderFormatError, match=r"invalid geometries .*'a'"):
            read_boundaries(path, cell_ids=cell_ids, calibration=_CALIBRATED, boundaries="footprints", policy="raise")
        with pytest.raises(ReaderFormatError, match=r"invalid XY union for 'a' from ZIndex \[0, 1\]"):
            read_boundaries(path, cell_ids=cell_ids, calibration=_CALIBRATED, boundaries="footprints", policy="keep")
        assert not list(footprint_workdir.iterdir())

    @pytest.mark.usefixtures("footprint_workdir")
    def test_disk_footprints_cannot_return_empty_output(self, tmp_path: Path) -> None:
        path = _write(tmp_path / "geometry.parquet", [("a", -3, _BOWTIE), ("a", 0, _VALID)])
        with pytest.raises(ReaderFormatError, match="no retained source planes"):
            read_boundaries(
                path, cell_ids=pd.Index(["a"]), calibration=_CALIBRATED, boundaries="footprints", policy="drop"
            )

    def test_disk_footprints_validate_late_duplicates_before_topology_filtering(
        self, tmp_path: Path, footprint_workdir: Path
    ) -> None:
        path = _write(tmp_path / "geometry.parquet", [("a", -3, _BOWTIE), ("b", 0, _VALID), ("a", -3, _VALID)])
        with pytest.raises(ReaderFormatError, match=r"duplicate .*\('a', -3\)") as caught:
            read_boundaries(
                path, cell_ids=pd.Index(["a", "b"]), calibration=_CALIBRATED, boundaries="footprints", policy="drop"
            )
        assert caught.value.path == path
        assert not list(footprint_workdir.iterdir())

    def test_disk_footprints_cleans_up_after_structural_error(self, tmp_path: Path, footprint_workdir: Path) -> None:
        path = _write(tmp_path / "geometry.parquet", [("a", 0, _VALID), ("a", 1, b"broken WKB")])
        with pytest.raises(ReaderFormatError, match="malformed WKB"):
            read_boundaries(
                path, cell_ids=pd.Index(["a"]), calibration=_CALIBRATED, boundaries="footprints", policy="drop"
            )
        assert not list(footprint_workdir.iterdir())

    def test_parallel_union_reports_first_cell_in_group_order(self, tmp_path: Path, footprint_workdir: Path) -> None:
        path = _write(tmp_path / "geometry.parquet", [("b", 0, _BOWTIE), ("a", 0, _BOWTIE)])
        with pytest.raises(ReaderFormatError, match=r"invalid XY union for 'a'"):
            read_boundaries(
                path, cell_ids=pd.Index(["a", "b"]), calibration=_CALIBRATED, boundaries="footprints", policy="keep"
            )
        assert not list(footprint_workdir.iterdir())

    def test_disk_footprint_store_error_has_context(
        self, tmp_path: Path, footprint_workdir: Path, mocker: MockerFixture
    ) -> None:
        path = _write(tmp_path / "geometry.parquet", [("a", 0, _VALID), ("a", 1, _VALID)])
        mocker.patch.object(sqlite3, "connect", side_effect=sqlite3.OperationalError("disk is full"))
        with pytest.raises(sqlite3.OperationalError, match="disk is full") as caught:
            read_boundaries(
                path, cell_ids=pd.Index(["a"]), calibration=_CALIBRATED, boundaries="footprints", policy="keep"
            )
        assert str(path) in caught.value.__notes__[0]
        assert not list(footprint_workdir.iterdir())

    def test_large_file_uses_disk_footprints_for_few_records(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = _write(tmp_path / "geometry.parquet", [("a", 0, _VALID)])
        mocker.patch("spatialdata_io.experimental.pyxa._geometry._IN_MEMORY_FOOTPRINT_BYTES", 1)
        store = mocker.spy(sqlite3, "connect")
        result = read_boundaries(
            path, cell_ids=pd.Index(["a"]), calibration=_CALIBRATED, boundaries="footprints", policy="keep"
        )
        assert result["cell_footprints"].index.tolist() == ["a"]
        store.assert_called_once()

    def test_degenerate_calibration_leaves_native_coordinates(self, tmp_path: Path) -> None:
        path = _write(tmp_path / "geometry.parquet", [("a", 0, _VALID)])
        result = read_boundaries(
            path,
            cell_ids=pd.Index(["a"]),
            calibration=SegmentationCalibration(0.25, None, None),
            boundaries="planes",
            policy="raise",
        )
        planes = result["cell_boundaries_z"]
        assert "Z_um" not in planes
        assert get_transformation(planes, "segmentation_pixels") == Identity()
        assert_array_equal(planes.geometry.bounds.to_numpy(), [[3, 0, 4, 1]])

    def test_drop_removes_every_plane_for_invalid_cell(self, tmp_path: Path) -> None:
        path = _write(tmp_path / "geometry.parquet", [("a", 0, _VALID), ("b", 0, _VALID), ("a", 1, _BOWTIE)])
        kwargs = {"cell_ids": pd.Index(["a", "b"]), "calibration": _CALIBRATED}
        kept = read_boundaries(path, **kwargs, boundaries="planes", policy="keep")
        assert shapely.to_wkb(kept["cell_boundaries_z"].geometry.iloc[2]) == shapely.to_wkb(_BOWTIE)
        with pytest.raises(ReaderFormatError, match=r"invalid geometries .*'a'"):
            read_boundaries(path, **kwargs, boundaries="planes", policy="raise")
        dropped = read_boundaries(path, **kwargs, boundaries="both", policy="drop")
        assert dropped["cell_boundaries_z"].index.tolist() == [1]
        assert dropped["cell_boundaries_z"]["cell_id"].tolist() == ["b"]
        assert dropped["cell_footprints"].index.tolist() == ["b"]

    def test_no_retained_planes_is_contextual(self, tmp_path: Path) -> None:
        path = _write(tmp_path / "geometry.parquet", [("a", 0, _BOWTIE)])
        with pytest.raises(ReaderFormatError, match="no retained source planes"):
            read_boundaries(path, cell_ids=pd.Index(["a"]), calibration=_CALIBRATED, boundaries="both", policy="drop")

    def test_footprint_keep_reports_invalid_union(self, tmp_path: Path) -> None:
        path = _write(tmp_path / "geometry.parquet", [("a", -10, _BOWTIE)])
        with pytest.raises(ReaderFormatError, match=r"invalid XY union for 'a' from ZIndex \[-10\]"):
            read_boundaries(
                path, cell_ids=pd.Index(["a"]), calibration=_CALIBRATED, boundaries="footprints", policy="keep"
            )

    def test_footprint_context_when_geos_cannot_union(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = _write(tmp_path / "geometry.parquet", [("a", 0, _VALID), ("a", 1, shapely.box(3, 0, 5, 2))])
        mocker.patch.object(shapely, "union", side_effect=shapely.errors.GEOSException("test native union"))
        with pytest.raises(ReaderFormatError, match=r"invalid XY union for 'a'") as caught:
            read_boundaries(
                path, cell_ids=pd.Index(["a"]), calibration=_CALIBRATED, boundaries="footprints", policy="keep"
            )
        assert isinstance(caught.value.__cause__, shapely.errors.GEOSException)

    @pytest.mark.parametrize("multipart", [False, True])
    def test_footprint_retains_all_areal_components_and_holes(
        self, tmp_path: Path, mocker: MockerFixture, *, multipart: bool
    ) -> None:
        ring = shapely.Polygon([(0, 0), (3, 0), (3, 3), (0, 3)], [[(1, 1), (2, 1), (2, 2), (1, 2)]])
        parts = [ring, shapely.box(4, 0, 5, 1)] if multipart else [ring]
        polygonal = shapely.MultiPolygon(parts) if multipart else ring
        collection = shapely.GeometryCollection([polygonal, shapely.LineString([(0, 5), (1, 5)])])
        path = _write(tmp_path / "geometry.parquet", [("a", 0, ring), ("a", 1, parts[-1])])
        mocker.patch.object(shapely, "union", return_value=[collection])
        data = read_boundaries(
            path, cell_ids=pd.Index(["a"]), calibration=_CALIBRATED, boundaries="footprints", policy="keep"
        )
        assert data["cell_footprints"].geometry.iloc[0].equals_exact(polygonal, 0.0)

    def test_footprint_requires_positive_polygonal_area(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = _write(tmp_path / "geometry.parquet", [("a", 0, _VALID), ("a", 1, _VALID)])
        mocker.patch.object(shapely, "union", return_value=[shapely.Polygon()])
        with pytest.raises(ReaderFormatError, match="finite positive area"):
            read_boundaries(
                path, cell_ids=pd.Index(["a"]), calibration=_CALIBRATED, boundaries="footprints", policy="keep"
            )

    def test_footprint_retries_geos_overlay_with_another_grouping(self, tmp_path: Path, mocker: MockerFixture) -> None:
        left, right = shapely.box(0, 0, 2, 1), shapely.box(1, 0, 3, 1)
        expected = shapely.box(0, 0, 3, 1)
        path = _write(tmp_path / "geometry.parquet", [("a", -1, left), ("a", 0, right)])
        mocker.patch.object(shapely, "union", side_effect=[shapely.errors.GEOSException("overlay"), expected])
        data = read_boundaries(
            path, cell_ids=pd.Index(["a"]), calibration=_CALIBRATED, boundaries="footprints", policy="keep"
        )
        assert data["cell_footprints"].geometry.iloc[0].equals_exact(expected, 0.0)

    def test_duplicate_pair_in_later_batch(self, tmp_path: Path, mocker: MockerFixture) -> None:
        mocker.patch("spatialdata_io.experimental.pyxa._geometry._BATCH_ROWS", 1)
        path = _write(tmp_path / "geometry.parquet", [("a", 0, _VALID), ("b", 0, _VALID), ("a", 0, _VALID)])
        with pytest.raises(ReaderFormatError, match=r"duplicate .*\('a', 0\)"):
            read_boundaries(
                path, cell_ids=pd.Index(["a", "b"]), calibration=_CALIBRATED, boundaries="planes", policy="keep"
            )

    def test_unknown_cell_in_later_batch(self, tmp_path: Path, mocker: MockerFixture) -> None:
        mocker.patch("spatialdata_io.experimental.pyxa._geometry._BATCH_ROWS", 1)
        path = _write(tmp_path / "geometry.parquet", [("a", 0, _VALID), ("007", 1, _VALID)])
        with pytest.raises(ReaderFormatError, match="unknown segmentation cell ID '007'"):
            read_boundaries(
                path, cell_ids=pd.Index(["a", "7"]), calibration=_CALIBRATED, boundaries="planes", policy="keep"
            )

    @pytest.mark.parametrize(
        ("geometry", "error"),
        [
            (None, "invalid values in 'geometry'"),
            (b"incorrect", "malformed WKB"),
            (shapely.Point(0, 1), "unsupported polygonal WKB"),
            (shapely.Polygon(), "unsupported polygonal WKB"),
            (shapely.Polygon([(0, 0, 1), (1, 0, 1), (0, 1, 1)]), "unsupported polygonal WKB"),
        ],
    )
    def test_structural_errors_are_never_dropped(
        self, tmp_path: Path, geometry: shapely.Geometry | bytes | None, error: str
    ) -> None:
        path = _write(tmp_path / "geometry.parquet", [("a", 0, geometry)])
        with pytest.raises(ReaderFormatError, match=error):
            read_boundaries(path, cell_ids=pd.Index(["a"]), calibration=_CALIBRATED, boundaries="both", policy="drop")

    @pytest.mark.parametrize(
        ("metadata", "error"),
        [(None, "geo metadata"), (b"\xff", "outside UTF-8"), (b"{}", "unsupported GeoParquet")],
    )
    def test_geoparquet_requires_known_planar_encoding(
        self, tmp_path: Path, metadata: bytes | None, error: str
    ) -> None:
        path = _write(tmp_path / "geometry.parquet", [("a", 0, _VALID)])
        data = pq.read_table(path)
        pq.write_table(data.replace_schema_metadata({b"geo": metadata} if metadata is not None else None), path)
        with pytest.raises(ReaderFormatError, match=error):
            read_boundaries(path, cell_ids=pd.Index(["a"]), calibration=_CALIBRATED, boundaries="planes", policy="keep")

    @pytest.mark.parametrize(("version", "accepted"), [("1.1.0", True), ("2.0.0", False), ("1.x", False)])
    def test_geoparquet_version_family(self, tmp_path: Path, version: str, *, accepted: bool) -> None:
        path = _write(tmp_path / "geometry.parquet", [("a", 0, _VALID)])
        data = pq.read_table(path)
        geo = json.loads(data.schema.metadata[b"geo"])
        geo["version"] = version
        pq.write_table(data.replace_schema_metadata({b"geo": json.dumps(geo).encode()}), path)
        if accepted:
            result = read_boundaries(
                path, cell_ids=pd.Index(["a"]), calibration=_CALIBRATED, boundaries="planes", policy="keep"
            )
            assert result["cell_boundaries_z"].geometry.iloc[0].equals_exact(_VALID, 0)
        else:
            with pytest.raises(ReaderFormatError, match="GeoParquet"):
                read_boundaries(
                    path, cell_ids=pd.Index(["a"]), calibration=_CALIBRATED, boundaries="planes", policy="keep"
                )

    @pytest.mark.parametrize("edges", ["planar", "spherical"])
    def test_explicit_geoparquet_edges(self, tmp_path: Path, edges: str) -> None:
        path = _write(tmp_path / "geometry.parquet", [("a", 0, _VALID)])
        data = pq.read_table(path)
        geo = json.loads(data.schema.metadata[b"geo"])
        geo["columns"]["geometry"]["edges"] = edges
        pq.write_table(data.replace_schema_metadata({b"geo": json.dumps(geo).encode()}), path)
        if edges == "spherical":
            with pytest.raises(ReaderFormatError, match=r"planar edges.*edges 'spherical'"):
                read_boundaries(
                    path, cell_ids=pd.Index(["a"]), calibration=_CALIBRATED, boundaries="planes", policy="keep"
                )
        else:
            shapes = read_boundaries(
                path, cell_ids=pd.Index(["a"]), calibration=_CALIBRATED, boundaries="planes", policy="keep"
            )
            assert shapes["cell_boundaries_z"].geometry.iloc[0].equals(_VALID)

    def test_plane_calibration_overflow_has_context(self, tmp_path: Path) -> None:
        path = _write(tmp_path / "geometry.parquet", [("a", 10, _VALID)])
        with pytest.raises(ReaderFormatError, match="overflowed Z plane centres"):
            read_boundaries(
                path,
                cell_ids=pd.Index(["a"]),
                calibration=SegmentationCalibration(1.0, 1.0, 1e308),
                boundaries="planes",
                policy="keep",
            )
