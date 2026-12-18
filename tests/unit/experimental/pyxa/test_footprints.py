"""Verify Pyxa native geometry, projection and whole-cell validation."""

from __future__ import annotations

import sqlite3
from functools import partial
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import pandas as pd
import pytest
import shapely
from numpy.testing import assert_array_equal
from spatialdata.transformations import Scale, get_transformation

from spatialdata_io.experimental.pyxa._geometry import read_segmentation
from spatialdata_io.experimental.pyxa._schemas import BoundarySource
from spatialdata_io.experimental.pyxa._transforms import SegmentationCalibration
from spatialdata_io.readers._utils.errors import ReaderFormatError
from tests.integration.experimental.pyxa._fixtures import write_planes

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


_CALIBRATED = SegmentationCalibration(0.25, 0.5, 2.0)
_BOWTIE = shapely.Polygon([(0, 0), (1, 1), (0, 1), (1, 0), (0, 0)])
_VALID = shapely.box(3, 0, 4, 1)


@pytest.fixture
def footprint_workdir(tmp_path: Path, mocker: MockerFixture) -> Path:
    directory = tmp_path / "scratch"
    directory.mkdir()
    mocker.patch("spatialdata_io.experimental.pyxa._footprints._IN_MEMORY_FOOTPRINT_ROWS", 1)
    mocker.patch("spatialdata_io.experimental.pyxa._geometry._BATCH_ROWS", 1)
    mocker.patch("spatialdata_io.experimental.pyxa._footprints._PARALLEL_FOOTPRINT_CELLS", 2)
    mocker.patch(
        "spatialdata_io.experimental.pyxa._footprints.TemporaryDirectory", partial(TemporaryDirectory, dir=directory)
    )
    return directory


class TestFootprints:
    def test_disk_footprints_match_eager_geometry_and_source_order(
        self, tmp_path: Path, footprint_workdir: Path
    ) -> None:
        ring = shapely.Polygon([(0, 0), (5, 0), (5, 5), (0, 5)], [[(1, 1), (2, 1), (2, 2), (1, 2)]])
        multi = shapely.MultiPolygon([ring, shapely.box(6, 0, 7, 1)])
        path = write_planes(
            tmp_path / "geometry.parquet",
            [("007", 2, multi), ("7", -2, _VALID), ("007", -3, shapely.box(2, 2, 6, 4))],
        )
        cell_ids = pd.Index(["7", "unrepresented", "007"], name="cell_id")
        eager, _ = read_segmentation(
            BoundarySource(path),
            cell_ids=cell_ids,
            calibration=_CALIBRATED,
            planes=True,
            footprints=True,
            policy="keep",
        )
        staged, _ = read_segmentation(
            BoundarySource(path),
            cell_ids=cell_ids,
            calibration=_CALIBRATED,
            planes=False,
            footprints=True,
            policy="keep",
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
        path = write_planes(tmp_path / "geometry.parquet", [("a", 0, _VALID), ("b", 0, _VALID), ("a", 1, _BOWTIE)])
        cell_ids = pd.Index(["a", "b"])
        dropped, _ = read_segmentation(
            BoundarySource(path),
            cell_ids=cell_ids,
            calibration=_CALIBRATED,
            planes=False,
            footprints=True,
            policy="drop",
        )
        assert dropped["cell_footprints"].index.tolist() == ["b"]
        with pytest.raises(ReaderFormatError, match=r"invalid geometries .*'a'"):
            read_segmentation(
                BoundarySource(path),
                cell_ids=cell_ids,
                calibration=_CALIBRATED,
                planes=False,
                footprints=True,
                policy="raise",
            )
        with pytest.raises(ReaderFormatError, match=r"invalid XY union for 'a' from ZIndex \[0, 1\]"):
            read_segmentation(
                BoundarySource(path),
                cell_ids=cell_ids,
                calibration=_CALIBRATED,
                planes=False,
                footprints=True,
                policy="keep",
            )
        assert not list(footprint_workdir.iterdir())

    @pytest.mark.usefixtures("footprint_workdir")
    def test_disk_footprints_cannot_return_empty_output(self, tmp_path: Path) -> None:
        path = write_planes(tmp_path / "geometry.parquet", [("a", -3, _BOWTIE), ("a", 0, _VALID)])
        with pytest.raises(ReaderFormatError, match="no retained source planes"):
            read_segmentation(
                BoundarySource(path),
                cell_ids=pd.Index(["a"]),
                calibration=_CALIBRATED,
                planes=False,
                footprints=True,
                policy="drop",
            )

    def test_disk_footprints_validate_late_duplicates_before_topology_filtering(
        self, tmp_path: Path, footprint_workdir: Path
    ) -> None:
        path = write_planes(tmp_path / "geometry.parquet", [("a", -3, _BOWTIE), ("b", 0, _VALID), ("a", -3, _VALID)])
        with pytest.raises(ReaderFormatError, match=r"duplicate .*\('a', -3\)") as caught:
            read_segmentation(
                BoundarySource(path),
                cell_ids=pd.Index(["a", "b"]),
                calibration=_CALIBRATED,
                planes=False,
                footprints=True,
                policy="drop",
            )
        assert any(str(path) in note for note in caught.value.__notes__)
        assert not list(footprint_workdir.iterdir())

    def test_disk_footprints_cleans_up_after_structural_error(self, tmp_path: Path, footprint_workdir: Path) -> None:
        path = write_planes(tmp_path / "geometry.parquet", [("a", 0, _VALID), ("a", 1, b"broken WKB")])
        with pytest.raises(ReaderFormatError, match="malformed WKB"):
            read_segmentation(
                BoundarySource(path),
                cell_ids=pd.Index(["a"]),
                calibration=_CALIBRATED,
                planes=False,
                footprints=True,
                policy="drop",
            )
        assert not list(footprint_workdir.iterdir())

    def test_parallel_union_reports_first_cell_in_group_order(self, tmp_path: Path, footprint_workdir: Path) -> None:
        path = write_planes(tmp_path / "geometry.parquet", [("b", 0, _BOWTIE), ("a", 0, _BOWTIE)])
        with pytest.raises(ReaderFormatError, match=r"invalid XY union for 'a'"):
            read_segmentation(
                BoundarySource(path),
                cell_ids=pd.Index(["a", "b"]),
                calibration=_CALIBRATED,
                planes=False,
                footprints=True,
                policy="keep",
            )
        assert not list(footprint_workdir.iterdir())

    def test_disk_footprint_store_error_has_context(
        self, tmp_path: Path, footprint_workdir: Path, mocker: MockerFixture
    ) -> None:
        path = write_planes(tmp_path / "geometry.parquet", [("a", 0, _VALID), ("a", 1, _VALID)])
        mocker.patch.object(sqlite3, "connect", side_effect=sqlite3.OperationalError("disk is full"))
        with pytest.raises(sqlite3.OperationalError, match="disk is full") as caught:
            read_segmentation(
                BoundarySource(path),
                cell_ids=pd.Index(["a"]),
                calibration=_CALIBRATED,
                planes=False,
                footprints=True,
                policy="keep",
            )
        assert str(path) in caught.value.__notes__[0]
        assert not list(footprint_workdir.iterdir())

    def test_large_file_uses_disk_footprints_for_few_records(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = write_planes(tmp_path / "geometry.parquet", [("a", 0, _VALID)])
        mocker.patch("spatialdata_io.experimental.pyxa._footprints._IN_MEMORY_FOOTPRINT_BYTES", 1)
        store = mocker.spy(sqlite3, "connect")
        result, _ = read_segmentation(
            BoundarySource(path),
            cell_ids=pd.Index(["a"]),
            calibration=_CALIBRATED,
            planes=False,
            footprints=True,
            policy="keep",
        )
        assert result["cell_footprints"].index.tolist() == ["a"]
        store.assert_called_once()

    def test_footprint_keep_reports_invalid_union(self, tmp_path: Path) -> None:
        path = write_planes(tmp_path / "geometry.parquet", [("a", -10, _BOWTIE)])
        with pytest.raises(ReaderFormatError, match=r"invalid XY union for 'a' from ZIndex \[-10\]"):
            read_segmentation(
                BoundarySource(path),
                cell_ids=pd.Index(["a"]),
                calibration=_CALIBRATED,
                planes=False,
                footprints=True,
                policy="keep",
            )

    def test_footprint_context_when_geos_cannot_union(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = write_planes(tmp_path / "geometry.parquet", [("a", 0, _VALID), ("a", 1, shapely.box(3, 0, 5, 2))])
        mocker.patch.object(shapely, "union", side_effect=shapely.errors.GEOSException("test native union"))
        with pytest.raises(ReaderFormatError, match=r"invalid XY union for 'a'") as caught:
            read_segmentation(
                BoundarySource(path),
                cell_ids=pd.Index(["a"]),
                calibration=_CALIBRATED,
                planes=False,
                footprints=True,
                policy="keep",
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
        path = write_planes(tmp_path / "geometry.parquet", [("a", 0, ring), ("a", 1, parts[-1])])
        mocker.patch.object(shapely, "union", return_value=[collection])
        data, _ = read_segmentation(
            BoundarySource(path),
            cell_ids=pd.Index(["a"]),
            calibration=_CALIBRATED,
            planes=False,
            footprints=True,
            policy="keep",
        )
        assert data["cell_footprints"].geometry.iloc[0].equals_exact(polygonal, 0.0)

    def test_footprint_requires_positive_polygonal_area(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = write_planes(tmp_path / "geometry.parquet", [("a", 0, _VALID), ("a", 1, _VALID)])
        mocker.patch.object(shapely, "union", return_value=[shapely.Polygon()])
        with pytest.raises(ReaderFormatError, match="finite positive area"):
            read_segmentation(
                BoundarySource(path),
                cell_ids=pd.Index(["a"]),
                calibration=_CALIBRATED,
                planes=False,
                footprints=True,
                policy="keep",
            )

    def test_footprint_retries_geos_overlay_with_another_grouping(self, tmp_path: Path, mocker: MockerFixture) -> None:
        left, right = shapely.box(0, 0, 2, 1), shapely.box(1, 0, 3, 1)
        expected = shapely.box(0, 0, 3, 1)
        path = write_planes(tmp_path / "geometry.parquet", [("a", -1, left), ("a", 0, right)])
        mocker.patch.object(shapely, "union", side_effect=[shapely.errors.GEOSException("overlay"), expected])
        data, _ = read_segmentation(
            BoundarySource(path),
            cell_ids=pd.Index(["a"]),
            calibration=_CALIBRATED,
            planes=False,
            footprints=True,
            policy="keep",
        )
        assert data["cell_footprints"].geometry.iloc[0].equals_exact(expected, 0.0)
