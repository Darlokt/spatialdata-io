"""Verify Pyxa native geometry, projection and whole-cell validation."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import shapely
from numpy.testing import assert_array_equal
from spatialdata.transformations import Identity, Scale, get_transformation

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


class TestReadBoundaries:
    def test_exact_native_planes_and_complete_footprints_across_batches(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        mocker.patch("spatialdata_io.experimental.pyxa._geometry._BATCH_ROWS", 2)
        ring = shapely.Polygon([(0, 0), (5, 0), (5, 5), (0, 5)], [[(1, 1), (2, 1), (2, 2), (1, 2)]])
        multi = shapely.MultiPolygon([ring, shapely.box(6, 0, 7, 1)])
        path = write_planes(tmp_path / "geometry.parquet", [("007", -2, multi), ("7", -2, _VALID), ("007", 0, _VALID)])
        result, _ = read_segmentation(
            BoundarySource(path),
            cell_ids=pd.Index(["7", "007", "unrepresented"], name="cell_id"),
            calibration=_CALIBRATED,
            planes=True,
            footprints=True,
            policy="keep",
        )
        planes = result["cell_boundaries"]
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

    def test_degenerate_calibration_leaves_native_coordinates(self, tmp_path: Path) -> None:
        path = write_planes(tmp_path / "geometry.parquet", [("a", 0, _VALID)])
        result, _ = read_segmentation(
            BoundarySource(path),
            cell_ids=pd.Index(["a"]),
            calibration=SegmentationCalibration(0.25, None, None),
            planes=True,
            footprints=False,
            policy="raise",
        )
        planes = result["cell_boundaries"]
        assert "Z_um" not in planes
        assert get_transformation(planes, "segmentation_pixels") == Identity()
        assert_array_equal(planes.geometry.bounds.to_numpy(), [[3, 0, 4, 1]])

    def test_drop_removes_every_plane_for_invalid_cell(self, tmp_path: Path) -> None:
        path = write_planes(tmp_path / "geometry.parquet", [("a", 0, _VALID), ("b", 0, _VALID), ("a", 1, _BOWTIE)])
        kwargs = {"cell_ids": pd.Index(["a", "b"]), "calibration": _CALIBRATED}
        kept, _ = read_segmentation(BoundarySource(path), **kwargs, planes=True, footprints=False, policy="keep")
        assert shapely.to_wkb(kept["cell_boundaries"].geometry.iloc[2]) == shapely.to_wkb(_BOWTIE)
        with pytest.raises(ReaderFormatError, match=r"invalid geometries .*'a'"):
            read_segmentation(BoundarySource(path), **kwargs, planes=True, footprints=False, policy="raise")
        dropped, _ = read_segmentation(BoundarySource(path), **kwargs, planes=True, footprints=True, policy="drop")
        assert dropped["cell_boundaries"].index.tolist() == [1]
        assert dropped["cell_boundaries"]["cell_id"].tolist() == ["b"]
        assert dropped["cell_footprints"].index.tolist() == ["b"]

    def test_no_retained_planes_is_contextual(self, tmp_path: Path) -> None:
        path = write_planes(tmp_path / "geometry.parquet", [("a", 0, _BOWTIE)])
        with pytest.raises(ReaderFormatError, match="no retained source planes"):
            read_segmentation(
                BoundarySource(path),
                cell_ids=pd.Index(["a"]),
                calibration=_CALIBRATED,
                planes=True,
                footprints=True,
                policy="drop",
            )

    def test_duplicate_pair_in_later_batch(self, tmp_path: Path, mocker: MockerFixture) -> None:
        mocker.patch("spatialdata_io.experimental.pyxa._geometry._BATCH_ROWS", 1)
        path = write_planes(tmp_path / "geometry.parquet", [("a", 0, _VALID), ("b", 0, _VALID), ("a", 0, _VALID)])
        with pytest.raises(ReaderFormatError, match=r"duplicate .*\('a', 0\)"):
            read_segmentation(
                BoundarySource(path),
                cell_ids=pd.Index(["a", "b"]),
                calibration=_CALIBRATED,
                planes=True,
                footprints=False,
                policy="keep",
            )

    def test_unknown_cell_in_later_batch(self, tmp_path: Path, mocker: MockerFixture) -> None:
        mocker.patch("spatialdata_io.experimental.pyxa._geometry._BATCH_ROWS", 1)
        path = write_planes(tmp_path / "geometry.parquet", [("a", 0, _VALID), ("007", 1, _VALID)])
        with pytest.raises(ReaderFormatError, match="unknown segmentation cell ID '007'"):
            read_segmentation(
                BoundarySource(path),
                cell_ids=pd.Index(["a", "7"]),
                calibration=_CALIBRATED,
                planes=True,
                footprints=False,
                policy="keep",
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
        path = write_planes(tmp_path / "geometry.parquet", [("a", 0, geometry)])
        with pytest.raises(ReaderFormatError, match=error):
            read_segmentation(
                BoundarySource(path),
                cell_ids=pd.Index(["a"]),
                calibration=_CALIBRATED,
                planes=True,
                footprints=True,
                policy="drop",
            )

    @pytest.mark.parametrize(
        ("metadata", "error"),
        [(None, "geo metadata"), (b"\xff", "not valid UTF-8"), (b"{}", "unsupported GeoParquet")],
    )
    def test_geoparquet_requires_known_planar_encoding(
        self, tmp_path: Path, metadata: bytes | None, error: str
    ) -> None:
        path = write_planes(tmp_path / "geometry.parquet", [("a", 0, _VALID)])
        data = pq.read_table(path)
        pq.write_table(data.replace_schema_metadata({b"geo": metadata} if metadata is not None else None), path)
        with pytest.raises(ReaderFormatError, match=error):
            read_segmentation(
                BoundarySource(path),
                cell_ids=pd.Index(["a"]),
                calibration=_CALIBRATED,
                planes=True,
                footprints=False,
                policy="keep",
            )

    @pytest.mark.parametrize(("version", "accepted"), [("1.1.0", True), ("2.0.0", False), ("1.x", False)])
    def test_geoparquet_version_family(self, tmp_path: Path, version: str, *, accepted: bool) -> None:
        path = write_planes(tmp_path / "geometry.parquet", [("a", 0, _VALID)])
        data = pq.read_table(path)
        geo = json.loads(data.schema.metadata[b"geo"])
        geo["version"] = version
        pq.write_table(data.replace_schema_metadata({b"geo": json.dumps(geo).encode()}), path)
        if accepted:
            result, _ = read_segmentation(
                BoundarySource(path),
                cell_ids=pd.Index(["a"]),
                calibration=_CALIBRATED,
                planes=True,
                footprints=False,
                policy="keep",
            )
            assert result["cell_boundaries"].geometry.iloc[0].equals_exact(_VALID, 0)
        else:
            with pytest.raises(ReaderFormatError, match="GeoParquet"):
                read_segmentation(
                    BoundarySource(path),
                    cell_ids=pd.Index(["a"]),
                    calibration=_CALIBRATED,
                    planes=True,
                    footprints=False,
                    policy="keep",
                )

    @pytest.mark.parametrize("edges", ["planar", "spherical"])
    def test_explicit_geoparquet_edges(self, tmp_path: Path, edges: str) -> None:
        path = write_planes(tmp_path / "geometry.parquet", [("a", 0, _VALID)])
        data = pq.read_table(path)
        geo = json.loads(data.schema.metadata[b"geo"])
        geo["columns"]["geometry"]["edges"] = edges
        pq.write_table(data.replace_schema_metadata({b"geo": json.dumps(geo).encode()}), path)
        if edges == "spherical":
            with pytest.raises(ReaderFormatError, match=r"planar edges.*edges 'spherical'"):
                read_segmentation(
                    BoundarySource(path),
                    cell_ids=pd.Index(["a"]),
                    calibration=_CALIBRATED,
                    planes=True,
                    footprints=False,
                    policy="keep",
                )
        else:
            shapes, _ = read_segmentation(
                BoundarySource(path),
                cell_ids=pd.Index(["a"]),
                calibration=_CALIBRATED,
                planes=True,
                footprints=False,
                policy="keep",
            )
            assert shapes["cell_boundaries"].geometry.iloc[0].equals(_VALID)

    def test_plane_calibration_overflow_has_context(self, tmp_path: Path) -> None:
        path = write_planes(tmp_path / "geometry.parquet", [("a", 10, _VALID)])
        with pytest.raises(ReaderFormatError, match="overflowed Z plane centres"):
            read_segmentation(
                BoundarySource(path),
                cell_ids=pd.Index(["a"]),
                calibration=SegmentationCalibration(1.0, 1.0, 1e308),
                planes=True,
                footprints=False,
                policy="keep",
            )

    def test_failed_boundary_decode_closes_parquet_before_retry(self, tmp_path: Path, mocker: MockerFixture) -> None:
        mocker.patch("spatialdata_io.experimental.pyxa._geometry._BATCH_ROWS", 1)
        path = write_planes(tmp_path / "geometry.parquet", [("Region_10", -1, _VALID), ("Region_2", -1, b"broken")])
        close = mocker.spy(pq.ParquetFile, "close")

        ids = pd.Index(["Region_10", "Region_2"])
        with pytest.raises(ReaderFormatError, match="malformed WKB") as caught:
            read_segmentation(
                BoundarySource(path),
                cell_ids=ids,
                calibration=_CALIBRATED,
                planes=True,
                footprints=False,
                policy="keep",
            )

        assert any(str(path) in note for note in caught.value.__notes__)
        close.assert_called_once()

        write_planes(path, [("Region_2", -1, _VALID)])
        shapes, _ = read_segmentation(
            BoundarySource(path), cell_ids=ids, calibration=_CALIBRATED, planes=True, footprints=False, policy="keep"
        )
        assert shapes["cell_boundaries"]["cell_id"].tolist() == ["Region_2"]
