"""Verify Pyxa label sampling, lazy execution and source ownership."""

from __future__ import annotations

import pickle
import subprocess
import sys
import tempfile
from typing import TYPE_CHECKING

import dask.array as da
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import shapely
from dask.core import get_dependencies
from numpy.testing import assert_array_equal
from spatialdata.transformations import get_transformation
from xarray import DataArray

from spatialdata_io.experimental.pyxa import _geometry, _labels
from spatialdata_io.experimental.pyxa._label_tiles import LabelTileBuilder
from spatialdata_io.experimental.pyxa._labels import _Tile, read_segmentation
from spatialdata_io.experimental.pyxa._metadata import MosaicGrid
from spatialdata_io.experimental.pyxa._transforms import SegmentationCalibration
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.image.zarr import ZarrArraySource
from spatialdata_io.readers._utils.paths.artifacts import ArtifactDirectory, DatasetRoot
from tests.unit.experimental.pyxa.test_geometry import _write

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture

    from spatialdata_io.readers._utils.geometry.policy import InvalidGeometryPolicy
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_CELL_IDS = pd.Index(["Region_10", "Region_2", "private-unrepresented-cell-sentinel"])
_CALIBRATION = SegmentationCalibration(1.0, 1.0, 1.0)
_BOX = shapely.box(-1, -1, 2, 2)
_BOWTIE = shapely.Polygon([(0, 0), (1, 1), (0, 1), (1, 0), (0, 0)])


def _label_array(path: ArtifactFile, grid: MosaicGrid, *, policy: InvalidGeometryPolicy = "keep") -> DataArray:
    """Read only the native label volume and verify its single-element contract."""
    shapes, labels = read_segmentation(
        path,
        cell_ids=_CELL_IDS,
        grid=grid,
        calibration=_CALIBRATION,
        boundaries="none",
        policy=policy,
        scale_factors=None,
        chunks=dict(zip(("z", "y", "x"), _labels._CHUNKS, strict=True)),
    )

    assert not shapes
    assert set(labels) == {"cell_labels"}
    result = labels["cell_labels"]
    assert isinstance(result, DataArray)
    assert isinstance(result.data, da.Array)
    assert result.dtype == np.uint32
    assert result.dims == ("z", "y", "x")
    return result


class TestTile:
    @pytest.mark.parametrize("reverse", [False, True])
    def test_exact_edge_and_next_float_use_highest_uint32_label(self, *, reverse: bool) -> None:
        maximum = np.iinfo(np.uint32).max
        x = np.array([0.0, 1.0, np.nextafter(1.0, 2.0), 2.0, 3.0])
        tile = _Tile(np.array([0.0]), x, np.zeros((1, len(x)), dtype=np.uint32))
        polygons = [
            (shapely.box(0, -1, 3, 1), 7),
            (shapely.box(0.25, -1, 2, 1), 20),
            (shapely.box(0, -1, 1, 1), maximum),
        ]
        for polygon, label in reversed(polygons) if reverse else polygons:
            tile.sample(polygon, label)

        assert tile.owners.dtype == np.uint32
        assert_array_equal(tile.owners, [[maximum, maximum, 20, 20, 7]])

    def test_hole_and_disconnected_component_coverage(self) -> None:
        ring = shapely.Polygon(
            [(0, 0), (4, 0), (4, 4), (0, 4)],
            [[(1, 1), (3, 1), (3, 3), (1, 3)]],
        )
        polygon = shapely.MultiPolygon([ring, shapely.box(6, 0, 8, 4)])
        tile = _Tile(np.array([2.0]), np.arange(10.0), np.zeros((1, 10), dtype=np.uint32))

        tile.sample(polygon, 2)
        tile.sample(shapely.box(20, 20, 21, 21), 9)

        assert_array_equal(tile.owners, [[2, 2, 0, 2, 2, 0, 2, 2, 2, 0]])


class TestReadSegmentation:
    @pytest.fixture
    def grid(self, tmp_path: Path) -> MosaicGrid:
        source = ZarrArraySource(
            store=DatasetRoot(ArtifactDirectory(tmp_path / "metadata-only-mosaic"), "strict"),
            key="level",
            zarr_format=3,
            shape=(1, 1, 5, 5, 7),
            chunks=(1, 1, 2, 2, 2),
            dtype=np.dtype("uint8"),
        )
        return MosaicGrid(source, spacing=(0.5, 1, 1), origin=(-1, 0, 0))

    @pytest.fixture
    def geometry(self, tmp_path: Path) -> ArtifactFile:
        polygon = shapely.Polygon([(-1, -1), (4, -1), (4, 4), (-1, 4)], [[(1, 1), (3, 1), (3, 3), (1, 3)]])
        first = shapely.MultiPolygon([polygon, shapely.box(5, -1, 7, 1)])
        second = shapely.box(0, -1, 4, 1.5)
        last = shapely.box(5, 3, 8, 6)
        return _write(
            tmp_path / "segmentation.parquet",
            [("Region_10", -1, first), ("Region_2", -1, second), ("Region_2", 1, last)],
        )

    def test_graph_is_lazy_and_samples_only_the_selected_slab(
        self, grid: MosaicGrid, geometry: ArtifactFile, mocker: MockerFixture
    ) -> None:
        mocker.patch.object(_labels, "_CHUNKS", (2, 2, 3))
        read_tile = mocker.spy(_labels, "_read_tile")
        sample = mocker.spy(_Tile, "sample")
        labels = _label_array(geometry, grid)
        read_tile.assert_not_called()
        sample.assert_not_called()
        assert labels.data.chunks == ((2, 2, 1), (2, 2, 1), (3, 3, 1))
        assert get_transformation(labels, "global") == grid.transformation()

        # Both requested slices share a tile and the half-open native slab [-1, 0).
        assert_array_equal(labels.data[:2, 0, 1].compute(scheduler="synchronous"), [2, 2])
        read_tile.assert_called_once()
        assert sample.call_count == 2

        read_tile.reset_mock()
        sample.reset_mock()
        assert labels.data[4, 4, 6].compute(scheduler="synchronous").item() == 2
        read_tile.assert_called_once()
        sample.assert_called_once()

    def test_shapes_without_a_label_grid_skip_tile_staging(self, geometry: ArtifactFile, mocker: MockerFixture) -> None:
        build = mocker.spy(LabelTileBuilder, "__init__")
        shapes, labels = read_segmentation(
            geometry,
            cell_ids=_CELL_IDS,
            grid=None,
            calibration=_CALIBRATION,
            boundaries="planes",
            policy="keep",
            scale_factors=None,
            chunks={"z": 1, "y": 1024, "x": 1024},
        )

        assert list(shapes) == ["cell_boundaries_z"]
        assert len(shapes["cell_boundaries_z"]) == 3
        assert not labels
        build.assert_not_called()

    def test_graph_shares_one_candidate_dependency_across_a_tile_seam(
        self, tmp_path: Path, grid: MosaicGrid, mocker: MockerFixture
    ) -> None:
        mocker.patch.object(_labels, "_CHUNKS", (2, 2, 3))
        path = _write(
            tmp_path / "geometry.parquet",
            [
                ("Region_10", -1, shapely.box(-1, -1, 4, 0)),
                ("Region_2", -1, shapely.box(6, 0, 7, 1)),
            ],
        )
        unpack = mocker.spy(_labels, "_unpack_block")
        array = _label_array(path, grid).data
        graph = array.__dask_graph__()
        left, middle, right = (get_dependencies(graph, (array.name, 0, 0, x)) for x in range(3))

        assert left == middle
        assert len(left - right) == 1
        assert len(right - left) == 1
        # Computing both sides of the seam shares one decompression task.
        assert_array_equal(array[0, 0, :6].compute(scheduler="synchronous"), [1, 1, 1, 1, 1, 0])
        unpack.assert_called_once()
        assert_array_equal(array[0, 0].compute(scheduler="synchronous"), [1, 1, 1, 1, 1, 0, 2])

    def test_edges_holes_and_components_keep_native_coverage(
        self, grid: MosaicGrid, geometry: ArtifactFile, mocker: MockerFixture
    ) -> None:
        mocker.patch.object(_labels, "_CHUNKS", (2, 2, 3))
        values = _label_array(geometry, grid).to_numpy()

        # Label 2 is Region_2 and label 1 is Region_10. The higher published
        # label wins on polygon interiors and edges alike.
        assert_array_equal(values[0, 0], [2, 2, 2, 2, 2, 1, 1])
        assert_array_equal(values[0, 2], [1, 1, 0, 1, 1, 0, 0])
        assert_array_equal(values[0], values[1])
        assert not values[2:4].any()
        assert_array_equal(values[4, 4], [0, 0, 0, 0, 0, 2, 2])

    def test_tiles_without_any_candidate_are_zero(
        self, tmp_path: Path, grid: MosaicGrid, mocker: MockerFixture
    ) -> None:
        path = _write(
            tmp_path / "geometry.parquet",
            [("Region_10", 100, _BOX), ("Region_2", -1, shapely.box(20, 20, 30, 30))],
        )
        sample = mocker.spy(_Tile, "sample")
        labels = _label_array(path, grid)

        assert_array_equal(labels.to_numpy(), np.zeros(grid.shape, dtype=np.uint32))
        sample.assert_not_called()

    def test_graph_serializes_without_input_paths_or_unrepresented_ids(
        self, grid: MosaicGrid, geometry: ArtifactFile, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cache = tmp_path / "cache"
        work = tmp_path / "work"
        cache.mkdir()
        work.mkdir()
        monkeypatch.setenv("XDG_CACHE_HOME", str(cache))
        monkeypatch.setenv("TMPDIR", str(work))
        monkeypatch.setattr(tempfile, "tempdir", str(work))

        labels = _label_array(geometry, grid, policy="raise")
        payload = pickle.dumps(labels.data, protocol=pickle.HIGHEST_PROTOCOL)
        assert str(tmp_path).encode() not in payload
        assert b"private-unrepresented-cell-sentinel" not in payload
        assert not list(cache.iterdir())
        assert not list(work.iterdir())

        geometry.unlink()
        code = """
import pickle
import sys

graph = pickle.load(sys.stdin.buffer)
print(graph[4, 4, 6].compute(scheduler="synchronous").item())
"""
        result = subprocess.run(  # noqa: S603 - Fixed script and a locally serialized graph.
            [sys.executable, "-c", code], input=payload, stdout=subprocess.PIPE, check=True, timeout=60
        )
        assert result.stdout.strip() == b"2"

    def test_multiple_graphs_use_their_own_label_mappings(self, grid: MosaicGrid, geometry: ArtifactFile) -> None:
        original = _label_array(geometry, grid)
        assert original.data.name == _label_array(geometry, grid).data.name

        updated = _write(geometry, [("Region_10", 1, shapely.box(5, 3, 8, 6))])
        changed = _label_array(updated, grid)
        assert original.data.name != changed.data.name
        first, second = da.compute(original.data[4, 4, 6], changed.data[4, 4, 6], scheduler="synchronous")
        assert (first.item(), second.item()) == (2, 1)

    @pytest.mark.parametrize("policy", ["keep", "raise"])
    def test_late_off_grid_invalid_slice_rejects_label_request(
        self, tmp_path: Path, grid: MosaicGrid, mocker: MockerFixture, policy: InvalidGeometryPolicy
    ) -> None:
        mocker.patch.object(_geometry, "_BATCH_ROWS", 1)
        path = _write(
            tmp_path / "geometry.parquet",
            [("Region_2", -1, _BOX), ("Region_10", -1, _BOX), ("Region_2", 100, _BOWTIE)],
        )

        with pytest.raises(ReaderFormatError, match=r"invalid_geometries='drop'.*Region_2") as caught:
            _label_array(path, grid, policy=policy)

        assert caught.value.path == path

    def test_dropped_off_grid_slice_removes_the_entire_cell(
        self, tmp_path: Path, grid: MosaicGrid, mocker: MockerFixture
    ) -> None:
        mocker.patch.object(_geometry, "_BATCH_ROWS", 1)
        path = _write(
            tmp_path / "geometry.parquet",
            [("Region_2", -1, _BOX), ("Region_10", -1, _BOX), ("Region_2", 100, _BOWTIE)],
        )

        values = _label_array(path, grid, policy="drop").to_numpy()

        assert_array_equal(values[:2, :3, :3], np.ones((2, 3, 3), dtype=np.uint32))
        assert set(np.unique(values)) == {0, 1}

    def test_duplicate_pair_outside_sampled_grid_still_fails(
        self, tmp_path: Path, grid: MosaicGrid, mocker: MockerFixture
    ) -> None:
        mocker.patch.object(_geometry, "_BATCH_ROWS", 1)
        path = _write(
            tmp_path / "geometry.parquet",
            [("Region_10", 99, _BOX), ("Region_2", -1, _BOX), ("Region_10", 99, _BOX)],
        )

        with pytest.raises(ReaderFormatError, match=r"duplicate .*\('Region_10', 99\)") as caught:
            _label_array(path, grid)

        assert caught.value.path == path

    def test_failed_boundary_decode_closes_parquet_before_retry(
        self, tmp_path: Path, grid: MosaicGrid, mocker: MockerFixture
    ) -> None:
        mocker.patch.object(_geometry, "_BATCH_ROWS", 1)
        path = _write(tmp_path / "geometry.parquet", [("Region_10", -1, _BOX), ("Region_2", -1, b"broken")])
        close = mocker.spy(pq.ParquetFile, "close")

        with pytest.raises(ReaderFormatError, match="malformed WKB") as caught:
            _label_array(path, grid)

        assert caught.value.path == path
        close.assert_called_once()

        _write(path, [("Region_2", -1, _BOX)])
        assert _label_array(path, grid).data[0, 0, 0].compute(scheduler="synchronous").item() == 2
