"""Verify point ownership and lazy shared Pyxa label raster work."""

from __future__ import annotations

import os
import pickle
import sqlite3
from typing import TYPE_CHECKING, Never

import numpy as np
import pandas as pd
import pytest
import shapely
from dask import compute
from numpy.testing import assert_array_equal
from spatialdata.transformations import get_transformation
from xarray import DataArray

from spatialdata_io.experimental.pyxa import _labels
from spatialdata_io.experimental.pyxa._label_index import _cache_directory
from spatialdata_io.experimental.pyxa._labels import _Tile, read_segmentation
from spatialdata_io.experimental.pyxa._metadata import MosaicGrid
from spatialdata_io.experimental.pyxa._transforms import SegmentationCalibration
from spatialdata_io.readers._utils.image import ZarrArraySource, make_raster_options
from spatialdata_io.readers._utils.paths import ArtifactDirectory
from tests.unit.experimental.pyxa.test_geometry import _write

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray
    from pytest_mock import MockerFixture

    from spatialdata_io.readers._utils.paths import ArtifactFile


class TestTile:
    @pytest.mark.parametrize("reverse", [False, True])
    def test_exact_edges_and_next_float_use_highest_precedence(self, *, reverse: bool) -> None:
        tile = _Tile(np.array([0.0]), np.array([0.0, 1.0, np.nextafter(1.0, 2.0), 2.0, 3.0]))
        polygons = [(shapely.box(0, -1, 2, 1), 7), (shapely.box(1, -1, 3, 1), 10)]
        for polygon, label in reversed(polygons) if reverse else polygons:
            tile.sample(polygon, label)
        assert_array_equal(tile.ambiguity, [[False, False, True, False, False]])
        assert_array_equal(tile.owners[~tile.ambiguity], [7, 7, 10, 10])

    def test_interior_supersedes_conflicting_boundaries(self) -> None:
        tile = _Tile(np.array([1.0]), np.array([1.0]))
        tile.sample(shapely.box(0, 0, 1, 2), 1)
        tile.sample(shapely.box(1, 0, 2, 2), 2)
        assert tile.ambiguity.item()
        tile.sample(shapely.box(0, 0, 2, 2), 3)
        assert not tile.ambiguity.item()
        assert tile.owners.item() == 3


class TestReadSegmentation:
    @pytest.fixture(autouse=True)
    def isolated_cache(self, tmp_path: Path, mocker: MockerFixture) -> None:
        mocker.patch.dict(os.environ, {"XDG_CACHE_HOME": str(tmp_path / "xdg")})

    @pytest.fixture
    def grid(self, tmp_path: Path) -> MosaicGrid:
        source = ZarrArraySource(
            path=ArtifactDirectory(tmp_path / "metadata-only-mosaic"),
            storage="directory",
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
        return _write(tmp_path / "segmentation.parquet", [("007", -1, first), ("7", -1, second), ("7", 1, last)])

    def test_graph_is_lazy_shared_and_selects_only_relevant_chunk(
        self, grid: MosaicGrid, geometry: ArtifactFile, mocker: MockerFixture
    ) -> None:
        mocker.patch.object(_labels, "_CHUNKS", (2, 2, 3))
        sample = mocker.spy(_labels, "_sample_slab")
        shapes, elements = read_segmentation(
            geometry,
            cell_ids=pd.Index(["007", "01-unrepresented", "7"]),
            grid=grid,
            calibration=SegmentationCalibration(1.0, 1.0, 1.0),
            boundaries="none",
            policy="keep",
            raster=make_raster_options(),
        )
        assert not shapes
        labels, mask = elements["cell_labels"], elements["cell_label_ambiguity"]
        assert isinstance(labels, DataArray)
        assert isinstance(mask, DataArray)
        sample.assert_not_called()
        assert labels.dims == mask.dims == ("z", "y", "x")
        assert labels.dtype == np.uint32
        assert mask.dtype == np.bool_
        assert labels.data.chunks == mask.data.chunks == ((2, 2, 1), (2, 2, 1), (3, 3, 1))
        assert get_transformation(labels, "global") == get_transformation(mask, "global") == grid.transformation()

        # Both selected voxels share a chunk with two Z indices in the same
        # source slab. A joint compute needs one query for that slab.
        values, conflicts = compute(labels.data[:2, 0, 1], mask.data[:2, 0, 1], scheduler="synchronous")
        sample.assert_called_once()
        assert_array_equal(values, [0, 0])
        assert_array_equal(conflicts, [True, True])
        sample.reset_mock()
        edge, conflict = compute(labels.data[4, 4, 6], mask.data[4, 4, 6], scheduler="synchronous")
        sample.assert_called_once()
        assert (edge, conflict) == (3, False)
        assert labels.data[0, 2, 2].compute() == 0  # Uncovered hole.
        assert labels.data[0, 0, 6].compute() == 1  # Disconnected part persists.

    def test_graph_reopens_after_pickle_and_missing_index_fails(self, grid: MosaicGrid, geometry: ArtifactFile) -> None:
        cache = _cache_directory()
        shapes, elements = read_segmentation(
            geometry,
            cell_ids=pd.Index(["007", "7", "private-unrepresented-cell-sentinel"]),
            grid=grid,
            calibration=SegmentationCalibration(1.0, 1.0, 1.0),
            boundaries="none",
            policy="raise",
            raster=make_raster_options(),
        )
        assert not shapes
        labels = elements["cell_labels"]
        assert isinstance(labels, DataArray)
        payload = pickle.dumps(labels.data)
        assert b"private-unrepresented-cell-sentinel" not in payload
        restored = pickle.loads(payload)  # noqa: S301 - Locally serialized graph.
        geometry.unlink()
        assert restored[4, 4, 6].compute(scheduler="synchronous") == 2
        index = next(cache.glob("[0-9a-f]*.sqlite3"))
        index.unlink()
        with pytest.raises(FileNotFoundError, match="persistent Pyxa label index is missing"):
            restored[4, 4, 6].compute(scheduler="synchronous")

    def test_joint_representation_preserves_maximum_uint32_label(
        self, grid: MosaicGrid, geometry: ArtifactFile, mocker: MockerFixture
    ) -> None:
        maximum = np.iinfo(np.uint32).max
        mocker.patch.object(
            _labels,
            "label_candidates",
            return_value=[[(maximum, shapely.to_wkb(shapely.box(-1, -1, 8, 6)))]],
        )
        shapes, elements = read_segmentation(
            geometry,
            cell_ids=pd.Index(["007", "7"]),
            grid=grid,
            calibration=SegmentationCalibration(1.0, 1.0, 1.0),
            boundaries="none",
            policy="keep",
            raster=make_raster_options(),
        )
        assert not shapes
        labels, ambiguity = elements["cell_labels"], elements["cell_label_ambiguity"]
        assert isinstance(labels, DataArray)
        assert isinstance(ambiguity, DataArray)
        label, mask = compute(labels.data[4, 4, 6], ambiguity.data[4, 4, 6])
        assert label.dtype == np.uint32
        assert label == maximum
        assert not mask

    def test_failed_tile_query_closes_its_connection(
        self, grid: MosaicGrid, geometry: ArtifactFile, mocker: MockerFixture
    ) -> None:
        opened: list[sqlite3.Connection] = []

        def malformed(
            connection: sqlite3.Connection, _plane: int, _y: NDArray[np.float64], _x: NDArray[np.float64]
        ) -> Never:
            opened.append(connection)
            detail = "injected candidate decode failure"
            raise RuntimeError(detail)

        mocker.patch.object(_labels, "label_candidates", side_effect=malformed)
        shapes, elements = read_segmentation(
            geometry,
            cell_ids=pd.Index(["007", "7"]),
            grid=grid,
            calibration=SegmentationCalibration(1.0, 1.0, 1.0),
            boundaries="none",
            policy="keep",
            raster=make_raster_options(),
        )
        assert not shapes
        labels = elements["cell_labels"]
        assert isinstance(labels, DataArray)
        with pytest.raises(RuntimeError, match="injected candidate decode"):
            labels.data[4, 4, 6].compute(scheduler="synchronous")
        assert len(opened) == 1
        with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
            opened[0].execute("SELECT 1")
