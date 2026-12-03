"""Verify Pyxa label index validation, key reuse and publication."""

from __future__ import annotations

import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from functools import partial
from threading import Barrier
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
import shapely
from numpy.testing import assert_array_equal

from spatialdata_io.experimental.pyxa import _label_index
from spatialdata_io.experimental.pyxa._geometry import decode_boundary_batch, open_boundary_batches, read_boundaries
from spatialdata_io.experimental.pyxa._label_index import (
    LabelIndex,
    LabelIndexBuild,
    SamplingGrid,
    _cache_directory,
    label_candidates,
    open_label_index,
    sampling_grid,
)
from spatialdata_io.experimental.pyxa._metadata import MosaicGrid
from spatialdata_io.experimental.pyxa._transforms import SegmentationCalibration
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.image import ZarrArraySource
from spatialdata_io.readers._utils.paths import ArtifactDirectory, ArtifactFile
from tests.unit.experimental.pyxa.test_geometry import _write

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator
    from pathlib import Path

    from pytest_mock import MockerFixture

    from spatialdata_io.experimental.pyxa._schemas import BoundaryBatch
    from spatialdata_io.readers._utils.geometry import InvalidGeometryPolicy

_GRID = SamplingGrid((1, 5, 6), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
_CELLS = pd.Index(["007", "7"])
_POLYGON = shapely.box(0, 0, 2, 2)
_BOWTIE = shapely.Polygon([(0, 0), (1, 1), (0, 1), (1, 0), (0, 0)])


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path: Path, mocker: MockerFixture) -> None:
    mocker.patch.dict(os.environ, {"XDG_CACHE_HOME": str(tmp_path / "xdg")})


def _index(path: ArtifactFile, *, cell_ids: pd.Index, grid: SamplingGrid, policy: InvalidGeometryPolicy) -> LabelIndex:
    """Open or complete the index for a label-only read of the fixture."""
    with open_label_index(path, cell_ids=cell_ids, grid=grid, policy=policy) as (index, build):
        if build is not None:
            read_boundaries(
                path,
                cell_ids=cell_ids,
                calibration=SegmentationCalibration(1.0, 1.0, 1.0),
                boundaries="none",
                policy=policy,
                index_build=build,
            )
        return index


class TestSamplingGrid:
    @pytest.fixture
    def array(self, tmp_path: Path) -> ZarrArraySource:
        return ZarrArraySource(
            path=ArtifactDirectory(tmp_path),
            storage="directory",
            key="level",
            zarr_format=3,
            shape=(1, 1, 4, 2, 2),
            chunks=(1, 1, 2, 2, 2),
            dtype=np.dtype("uint8"),
        )

    def test_native_centres_use_absolute_indices_independently_per_axis(
        self, tmp_path: Path, array: ZarrArraySource
    ) -> None:
        mosaic = MosaicGrid(array, spacing=(0.5, 1, 2), origin=(-0.5, -2, 1))
        grid = sampling_grid(mosaic, SegmentationCalibration(1.0, 0.5, 1.0), ArtifactFile(tmp_path / "geometry"))
        assert_array_equal(np.floor(grid.centres(0, 0, 4)), [-1, 0, 0, 1])
        assert_array_equal(grid.extent(1), [-4, -2])
        assert_array_equal(grid.centres(2, 1, 2), [3])

    @pytest.mark.parametrize(
        ("calibration", "z_origin", "message"),
        [
            (SegmentationCalibration(None, 1.0, 1.0), 0.0, "incomplete centroid calibration"),
            (SegmentationCalibration(1.0, None, 1.0), 0.0, "incomplete centroid calibration"),
            (SegmentationCalibration(1.0, 1.0, None), 0.0, "incomplete centroid calibration"),
            (SegmentationCalibration(1.0, 1.0, 1.0), float(2**63), "outside the native coordinate range"),
            (SegmentationCalibration(1.0, 1.0, 1.0), float(-(2**64)), "outside the native coordinate range"),
            (SegmentationCalibration(1.0, 1.0, 1e-308), 10.0, "outside the native coordinate range"),
        ],
    )
    def test_unrepresentable_grid_is_rejected(
        self,
        tmp_path: Path,
        array: ZarrArraySource,
        calibration: SegmentationCalibration,
        z_origin: float,
        message: str,
    ) -> None:
        mosaic = MosaicGrid(array, spacing=(1, 1, 1), origin=(z_origin, 0, 0))
        with pytest.raises(ReaderFormatError, match=message):
            sampling_grid(mosaic, calibration, ArtifactFile(tmp_path / "geometry"))


class TestCacheDirectory:
    def test_absolute_environment_override_precedes_defaults(self, tmp_path: Path, mocker: MockerFixture) -> None:
        mocker.patch.dict(os.environ, {"XDG_CACHE_HOME": str(tmp_path)})
        assert _cache_directory() == tmp_path / "spatialdata-io" / "pyxa-labels"


class TestOpenLabelIndex:
    def test_key_uses_grid_ordered_source_cell_ids_policy_and_file_identity(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        path = _write(tmp_path / "geometry.parquet", [("7", 0, _POLYGON)])
        build = mocker.spy(_label_index, "_stage_index_batches")
        cached = partial(_index, path)
        original = cached(cell_ids=_CELLS, grid=_GRID, policy="keep")
        assert cached(cell_ids=_CELLS, grid=_GRID, policy="raise") == original
        build.assert_called_once()

        assert cached(cell_ids=_CELLS, grid=replace(_GRID, origin=(0.0, 1.0, 0.0)), policy="keep") != original
        assert cached(cell_ids=_CELLS, grid=_GRID, policy="drop") != original
        reranked = cached(cell_ids=pd.Index(["007", "01", "7"]), grid=_GRID, policy="keep")
        with reranked.open() as database:
            assert database.execute("SELECT label FROM polygons").fetchone() == (3,)
        assert reranked != original

        _write(path, [("007", 0, _POLYGON), ("7", 0, _POLYGON)])
        assert cached(cell_ids=_CELLS, grid=_GRID, policy="keep") != original
        assert original.path.is_file()
        assert build.call_count == 5

    def test_concurrent_cold_calls_publish_one_complete_index(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = _write(tmp_path / "geometry.parquet", [("007", 0, _POLYGON)])
        cache = _cache_directory()
        build = mocker.spy(_label_index, "_stage_index_batches")
        barrier = Barrier(4)

        def assemble() -> LabelIndex:
            barrier.wait(timeout=5)
            return _index(path, cell_ids=_CELLS, grid=_GRID, policy="keep")

        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(assemble) for _ in range(4)]
            indices = [future.result() for future in futures]
        assert len(set(indices)) == 1
        build.assert_called_once()
        assert sorted(file.name for file in cache.iterdir()) == [f".{indices[0].key}.lock", indices[0].path.name]
        with indices[0].open() as database:
            assert database.execute("SELECT label FROM polygons").fetchone() == (1,)

    def test_build_locks_allow_independent_grids_to_progress(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = _write(tmp_path / "geometry.parquet", [("007", 0, _POLYGON)])
        original = _label_index._stage_index_batches
        inside_build = Barrier(2)

        def build(
            database: sqlite3.Connection,
            entry: LabelIndexBuild,
            batches: Iterator[BoundaryBatch],
        ) -> Generator[BoundaryBatch]:
            """Wait for both grids to enter their independent build transactions."""
            inside_build.wait(timeout=5)
            yield from original(database, entry, batches)

        mocker.patch.object(_label_index, "_stage_index_batches", side_effect=build)
        assemble = partial(_index, path, cell_ids=_CELLS, policy="keep")
        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(assemble, grid=_GRID)
            second = executor.submit(assemble, grid=replace(_GRID, origin=(1, 0, 0)))
            assert first.result() != second.result()

    def test_deep_grid_stage_uses_bounds_and_queries_the_exact_slab(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        source = _write(
            tmp_path / "geometry.parquet",
            [("007", -2, _POLYGON), ("007", 0, _POLYGON), ("7", 1, _POLYGON)],
        )
        mocker.patch.object(SamplingGrid, "centres", side_effect=AssertionError("allocated a full target axis"))
        grid = replace(_GRID, shape=(1_000_000_000, 5, 6), spacing=(2, 1, 1), origin=(-1, 0, 0))
        index = _index(source, cell_ids=_CELLS, grid=grid, policy="keep")
        with index.open() as database:
            assert database.execute("SELECT z FROM polygons WHERE wkb IS NOT NULL ORDER BY z").fetchall() == [
                (0,),
                (1,),
            ]
            candidates = label_candidates(database, 1, np.array([0.0]), np.array([0.0]))
            assert [label for batch in candidates for label, _ in batch] == [2]

    def test_late_invalid_off_grid_excludes_all_planes_of_affected_cell(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        mocker.patch("spatialdata_io.experimental.pyxa._geometry._BATCH_ROWS", 1)
        path = _write(tmp_path / "geometry.parquet", [("007", 0, _POLYGON), ("7", 0, _POLYGON), ("007", 100, _BOWTIE)])
        cache = _cache_directory()
        with pytest.raises(ReaderFormatError, match=r"invalid_geometries='drop'.*007"):
            _index(path, cell_ids=_CELLS, grid=_GRID, policy="keep")
        assert not list(cache.glob("[0-9a-f]*.sqlite3"))
        index = _index(path, cell_ids=_CELLS, grid=_GRID, policy="drop")
        with index.open() as database:
            candidates = label_candidates(database, 0, np.array([0.0, 1.0]), np.array([0.0, 1.0]))
            assert [label for batch in candidates for label, _ in batch] == [2]
            assert not list(label_candidates(database, 100, np.array([0.0]), np.array([0.0])))

    def test_duplicate_pair_outside_sampled_grid_still_fails(self, tmp_path: Path) -> None:
        path = _write(tmp_path / "geometry.parquet", [("007", 100, _POLYGON), ("007", 100, _POLYGON)])
        cache = _cache_directory()
        with pytest.raises(ReaderFormatError, match=r"duplicate .*\('007', 100\)"):
            _index(path, cell_ids=_CELLS, grid=_GRID, policy="keep")
        assert set(cache.iterdir()) == set(cache.glob(".*.lock"))

    def test_changed_source_never_publishes_entry(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = _write(tmp_path / "geometry.parquet", [("007", 0, _POLYGON)])
        cache = _cache_directory()
        actual = _label_index._source_stat(path)
        changed = (*actual[:-1], actual[-1] + 1)
        mocker.patch.object(_label_index, "_source_stat", side_effect=[actual, changed])
        with pytest.raises(ReaderFormatError, match="changed Parquet source"):
            _index(path, cell_ids=_CELLS, grid=_GRID, policy="keep")
        assert set(cache.iterdir()) == set(cache.glob(".*.lock"))

    def test_partial_batch_consumer_cleans_up_and_releases_the_key(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """Close a partly consumed scan and retry the same cache key."""
        mocker.patch("spatialdata_io.experimental.pyxa._geometry._BATCH_ROWS", 1)
        path = _write(tmp_path / "geometry.parquet", [("007", 0, _POLYGON), ("007", 1, _POLYGON)])
        with (
            open_label_index(path, cell_ids=_CELLS, grid=_GRID, policy="keep") as (index, build),
            open_boundary_batches(path, include_annotations=False) as (_, records),
        ):
            assert build is not None
            batches = (decode_boundary_batch(record, _CELLS, path, classify_topology=True) for record in records)
            with closing(build.batches(batches)) as staged:
                assert_array_equal(next(staged).planes, [0])

        assert list(index.path.parent.iterdir()) == [index.path.parent / f".{index.key}.lock"]
        assert _index(path, cell_ids=_CELLS, grid=_GRID, policy="keep") == index
        with index.open() as database:
            assert database.execute("SELECT z FROM polygons ORDER BY z").fetchall() == [(0,), (1,)]


class TestLabelIndex:
    def test_reopened_index_is_read_only_and_validates_key(self, tmp_path: Path) -> None:
        path = _write(tmp_path / "geometry.parquet", [("007", 0, _POLYGON)])
        index = _index(path, cell_ids=_CELLS, grid=_GRID, policy="keep")
        with index.open() as database, pytest.raises(sqlite3.OperationalError, match="readonly"):
            database.execute("DELETE FROM polygons")
        wrong_index = replace(index, key="different")
        with pytest.raises(ReaderFormatError, match="mismatched index identity"), wrong_index.open():
            pytest.fail("A mismatched index yielded an open connection.")

    def test_corrupt_index_raises_with_context(self, tmp_path: Path) -> None:
        path = tmp_path / "corrupt.sqlite3"
        path.write_text("invalid SQLite file contents")
        with pytest.raises(sqlite3.DatabaseError) as caught, LabelIndex(path, "key").open():
            pytest.fail("A corrupt index yielded an open connection.")
        assert "persistent label index" in " ".join(caught.value.__notes__)
