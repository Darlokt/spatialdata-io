"""Verify Pyxa label-grid validation and in-memory tile candidate routing."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import shapely
from numpy.testing import assert_array_equal

from spatialdata_io.experimental.pyxa import _geometry, _label_tiles
from spatialdata_io.experimental.pyxa._label_tiles import LabelTileBuilder, SamplingGrid, sampling_grid
from spatialdata_io.experimental.pyxa._metadata import MosaicGrid
from spatialdata_io.experimental.pyxa._transforms import SegmentationCalibration
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.image.zarr import ZarrArraySource
from spatialdata_io.readers._utils.paths.artifacts import ArtifactDirectory, ArtifactFile, DatasetRoot
from tests.unit.experimental.pyxa.test_geometry import _write

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray
    from pytest_mock import MockerFixture

_CELLS = pd.Index(["Region_10", "Region_2"])


def _add_records(builder: LabelTileBuilder, path: ArtifactFile) -> None:
    """Send the reader's validated Arrow batches to the tile builder."""
    with _geometry.open_boundary_batches(path, include_annotations=False) as (_, records):
        for record in records:
            builder.add(_geometry.decode_boundary_batch(record, _CELLS, path, classify_topology=True))


def _unpack(payload: bytes) -> pa.Table:
    """Inspect one serialized candidate block without invoking the label sampler."""
    with pa.ipc.open_stream(payload) as stream:
        return stream.read_all()


class TestSamplingGrid:
    @pytest.fixture
    def array(self, tmp_path: Path) -> ZarrArraySource:
        return ZarrArraySource(
            store=DatasetRoot(ArtifactDirectory(tmp_path), "strict"),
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
        assert_array_equal(grid.centres(0, 0, 4), [-0.5, 0, 0.5, 1])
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

    @pytest.mark.parametrize("axis", ["x", "y"])
    def test_scaled_xy_extents_must_be_finite(self, tmp_path: Path, array: ZarrArraySource, axis: str) -> None:
        calibration = SegmentationCalibration(1e-308 if axis == "x" else 1.0, 1e-308 if axis == "y" else 1.0, 1.0)
        mosaic = MosaicGrid(array, spacing=(1, 1, 1), origin=(0, 10, 10))
        path = ArtifactFile(tmp_path / "geometry")

        with pytest.raises(ReaderFormatError, match="outside the native coordinate range") as caught:
            sampling_grid(mosaic, calibration, path)

        assert caught.value.path == path


class TestLabelTileBuilder:
    def test_spanning_candidates_share_one_lossless_block_across_tiles(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        mocker.patch.object(_geometry, "_BATCH_ROWS", 1)
        grid = SamplingGrid((2, 5, 6), (0.5, 1, 1), (0, 0, 0), (1, 1, 1))
        builder = LabelTileBuilder(grid, (1, 2, 3), cell_count=len(_CELLS))
        polygon = shapely.box(0, 0, 3, 2)
        big_endian = shapely.to_wkb(polygon, byte_order=0)
        little_endian = shapely.to_wkb(polygon, byte_order=1)
        path = _write(
            tmp_path / "geometry.parquet",
            [("Region_2", 0, big_endian), ("Region_10", 0, little_endian), ("Region_10", 1, polygon)],
        )

        _add_records(builder, path)
        blocks, dropped, _ = builder.finish()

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
        builder = LabelTileBuilder(grid, (8, 2, 256), cell_count=len(_CELLS))
        polygon = shapely.box(256, 0, np.nextafter(257.0, 256.0), 1)
        path = _write(
            tmp_path / "geometry.parquet",
            [
                ("Region_10", -2, polygon),
                ("Region_10", 0, polygon),
                ("Region_2", 1_999_999_997, polygon),
            ],
        )

        _add_records(builder, path)
        blocks, _, _ = builder.finish()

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
        builder = LabelTileBuilder(grid, grid.shape, cell_count=len(_CELLS))
        polygon = shapely.box(0, 0, 2, 2)
        path = _write(tmp_path / "geometry.parquet", [("Region_10", 0, polygon), ("Region_2", 1, polygon)])

        _add_records(builder, path)

        records = [_unpack(block) for block in builder.blocks[0, 0, 0, 0, 0, 0]]
        assert [record["plane"].to_pylist() for record in records] == [[0], [1]]
        assert [record["label"].to_pylist() for record in records] == [[1], [2]]
