"""Verify Pyxa label-grid validation and in-memory tile candidate routing."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import shapely

from spatialdata_io.experimental.pyxa import _geometry, _label_tiles
from spatialdata_io.experimental.pyxa._label_tiles import LabelTileBuilder
from spatialdata_io.experimental.pyxa._schemas import BoundarySource
from spatialdata_io.experimental.pyxa._transforms import SamplingGrid
from tests.integration.experimental.pyxa._fixtures import write_planes

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray
    from pytest_mock import MockerFixture

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_CELLS = pd.Index(["Region_10", "Region_2"])


def _add_records(builder: LabelTileBuilder, path: ArtifactFile) -> None:
    """Send the reader's validated Arrow batches to the tile builder."""
    with _geometry.open_boundary_batches(BoundarySource(path), include_annotations=False) as (_, records):
        for record in records:
            batch = _geometry.decode_boundary_batch(record, _CELLS, BoundarySource(path), classify_topology=False)
            builder.add(batch.codes, batch.planes, batch.geometry, record.column("geometry"), np.zeros(2, dtype=bool))


def _unpack(payload: bytes) -> pa.Table:
    """Inspect one serialized candidate block without invoking the label sampler."""
    with pa.ipc.open_stream(payload) as stream:
        return stream.read_all()


class TestLabelTileBuilder:
    def test_spanning_candidates_share_one_lossless_block_across_tiles(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        mocker.patch.object(_geometry, "_BATCH_ROWS", 1)
        grid = SamplingGrid((2, 5, 6), (0.5, 1, 1), (0, 0, 0), (1, 1, 1))
        builder = LabelTileBuilder(grid, (1, 2, 3), ranks=np.array([1, 2], dtype=np.uint32))
        polygon = shapely.box(0, 0, 3, 2)
        big_endian = shapely.to_wkb(polygon, byte_order=0)
        little_endian = shapely.to_wkb(polygon, byte_order=1)
        path = write_planes(
            tmp_path / "geometry.parquet",
            [("Region_2", 0, big_endian), ("Region_10", 0, little_endian), ("Region_10", 1, polygon)],
        )

        _add_records(builder, path)
        blocks, dropped, _ = builder.finish(np.zeros(2, dtype=bool))

        assert set(blocks) == {(0, 1, 0, 1, 0, 1)}
        (block,) = blocks[0, 1, 0, 1, 0, 1]
        records = _unpack(block)
        assert records["plane"].to_pylist() == [0, 0]
        assert records["label"].type == pa.uint32()
        assert records["label"].to_pylist() == [2, 1]
        assert records["wkb"].to_pylist() == [big_endian, little_endian]
        assert not np.frombuffer(dropped, dtype=np.bool_).any()

    def test_long_axes_use_exact_bounds_and_skip_unsampled_slabs(self, tmp_path: Path, mocker: MockerFixture) -> None:
        original_centres = SamplingGrid.centres

        def bounded_centres(grid: SamplingGrid, axis: int, start: int, stop: int) -> NDArray[np.float64]:
            """Fail before any full billion-entry axis can be allocated."""
            assert stop - start <= 6
            return original_centres(grid, axis, start, stop)

        mocker.patch.object(SamplingGrid, "centres", bounded_centres)
        grid = SamplingGrid((1_000_000_000, 5, 1_000_000_000), (2, 1, 1), (-1, 0, 0), (1, 1, 1))
        builder = LabelTileBuilder(grid, (8, 2, 256), ranks=np.array([1, 2], dtype=np.uint32))
        polygon = shapely.box(256, 0, np.nextafter(257.0, 256.0), 1)
        path = write_planes(
            tmp_path / "geometry.parquet",
            [
                ("Region_10", -2, polygon),
                ("Region_10", 0, polygon),
                ("Region_2", 1_999_999_997, polygon),
            ],
        )

        _add_records(builder, path)
        blocks, _, _ = builder.finish(np.zeros(2, dtype=bool))

        assert set(blocks) == {(124_999_999, 124_999_999, 0, 0, 1, 1)}
        (block,) = blocks[124_999_999, 124_999_999, 0, 0, 1, 1]
        records = _unpack(block)
        assert records["plane"].to_pylist() == [1_999_999_997]
        assert records["label"].to_pylist() == [2]
        assert records["wkb"].to_pylist() == [shapely.to_wkb(polygon)]

    @pytest.mark.parametrize("threshold", ["_BLOCK_BYTES", "_PENDING_BYTES"])
    def test_byte_thresholds_flush_pending_rows(self, tmp_path: Path, mocker: MockerFixture, threshold: str) -> None:
        mocker.patch.object(_geometry, "_BATCH_ROWS", 1)
        mocker.patch.object(_label_tiles, threshold, 1)
        grid = SamplingGrid((3, 3, 3), (1, 1, 1), (0, 0, 0), (1, 1, 1))
        builder = LabelTileBuilder(grid, grid.shape, ranks=np.array([1, 2], dtype=np.uint32))
        polygon = shapely.box(0, 0, 2, 2)
        path = write_planes(tmp_path / "geometry.parquet", [("Region_10", 0, polygon), ("Region_2", 1, polygon)])

        _add_records(builder, path)

        records = [_unpack(block) for block in builder.blocks[0, 0, 0, 0, 0, 0]]
        assert [record["plane"].to_pylist() for record in records] == [[0], [1]]
        assert [record["label"].to_pylist() for record in records] == [[1], [2]]
