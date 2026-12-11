"""Verify bounded Atera transcript reads and exact native row semantics."""

from __future__ import annotations

import pickle
from typing import TYPE_CHECKING
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import zarr
from spatialdata import SpatialData, read_zarr
from spatialdata.models import PointsModel
from spatialdata.transformations import Identity, get_transformation
from zarr.storage import ZipStore

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.atera import _transcripts
from spatialdata_io.readers.atera._transcripts import read_transcripts
from tests.integration.readers.atera.transcripts_fixture import EXPECTED_TRANSCRIPTS, FEATURE_NAMES, write_transcripts

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture
    from zarr.core.common import JSON


_COLUMNS = ["x", "y", "z", "qv", "codeword", "feature_index", "feature_name", "cell_id", "overlaps_nucleus"]


def _expected() -> pd.DataFrame:
    positions, x, y, z, qv, codes, feature_ix, features, cells, overlaps = zip(*EXPECTED_TRANSCRIPTS, strict=True)
    return pd.DataFrame(
        {
            "x": np.asarray(x, dtype=np.float32),
            "y": np.asarray(y, dtype=np.float32),
            "z": np.asarray(z, dtype=np.float32),
            "qv": pd.arrays.ArrowExtensionArray(pa.array(qv, type=pa.float32())),
            "codeword": pd.arrays.ArrowExtensionArray(pa.array(codes, type=pa.uint32())),
            "feature_index": pd.arrays.ArrowExtensionArray(pa.array(feature_ix, type=pa.uint32())),
            "feature_name": pd.Categorical(features, categories=FEATURE_NAMES),
            "cell_id": pd.arrays.ArrowExtensionArray(pa.array(cells, type=pa.int64())),
            "overlaps_nucleus": pd.arrays.ArrowExtensionArray(pa.array(overlaps, type=pa.bool_())),
        },
        index=pd.Index(positions, dtype=np.int64),
    )


def _grid(root: zarr.Group) -> zarr.Group:
    grid = root["grid"]
    assert isinstance(grid, zarr.Group)
    return grid


def _tile(root: zarr.Group) -> zarr.Group:
    tile = root["grid/0,0"]
    assert isinstance(tile, zarr.Group)
    return tile


class TestReadTranscripts:
    """Native points retain source order, cells and quality across projections."""

    def test_complete_order_types_and_identity(self, tmp_path: Path, mocker: MockerFixture) -> None:
        archive = write_transcripts(tmp_path / "transcripts.zarr.zip")
        payload = mocker.spy(zarr.Array, "__getitem__")
        points = read_transcripts(ArtifactFile(archive), features=None)
        payload.assert_not_called()
        PointsModel.validate(points)
        assert get_transformation(points, to_coordinate_system="global") == Identity()
        assert points.known_divisions
        pd.testing.assert_frame_equal(points.compute()[_COLUMNS], _expected())

    def test_subset_preserves_ordinals_and_known_categories(self, tmp_path: Path) -> None:
        archive = write_transcripts(tmp_path / "transcripts.zarr.zip")
        points = read_transcripts(ArtifactFile(archive), features=("NegativeControl", "G1"))
        assert points.known_divisions
        pd.testing.assert_frame_equal(points.compute()[_COLUMNS], _expected().loc[[0, 1, 3, 6]])

    def test_feature_ranges_share_one_task_local_archive(self, tmp_path: Path, mocker: MockerFixture) -> None:
        archive = write_transcripts(tmp_path / "transcripts.zarr.zip")
        points = read_transcripts(ArtifactFile(archive), features=("G2",))
        assert points.npartitions == 1
        native_open = mocker.spy(ZipStore, "_sync_open")
        pd.testing.assert_frame_equal(points.compute(scheduler="synchronous")[_COLUMNS], _expected().loc[[2, 4, 5]])
        native_open.assert_called_once()

    def test_projection_batches_bound_native_chunks(self, tmp_path: Path, mocker: MockerFixture) -> None:
        archive = write_transcripts(tmp_path / "transcripts.zarr.zip")
        # Three selected rows total 81 source bytes, but they touch two sets of 54-byte chunks.
        mocker.patch.object(_transcripts, "_PROJECTED_CHUNK_BYTES", 100)
        points = read_transcripts(ArtifactFile(archive), features=("G2",))
        assert points.npartitions > 1
        pd.testing.assert_frame_equal(points.loc[4:5].compute()[_COLUMNS], _expected().loc[[4, 5]])

    def test_projection_excludes_values_outside_selection(self, tmp_path: Path) -> None:
        def nonfinite_unselected(root: zarr.Group) -> None:
            array = _tile(root)["quality_score"]
            assert isinstance(array, zarr.Array)
            array[2, 0] = np.float16(np.nan)

        archive = write_transcripts(tmp_path / "transcripts.zarr.zip", configure=nonfinite_unselected)
        projected = read_transcripts(ArtifactFile(archive), features=("G1",))
        pd.testing.assert_frame_equal(projected.compute()[_COLUMNS], _expected().loc[[0, 1]])
        full = read_transcripts(ArtifactFile(archive), features=None)
        with pytest.raises(ReaderFormatError, match="quality_score"):
            full.compute()

    def test_empty_feature_and_empty_archive(self, tmp_path: Path) -> None:
        archive = write_transcripts(tmp_path / "transcripts.zarr.zip")
        empty_feature = read_transcripts(ArtifactFile(archive), features=("EMPTY",))
        pd.testing.assert_frame_equal(empty_feature.compute()[_COLUMNS], _expected().iloc[:0])

        def delete_nonempty_tiles(root: zarr.Group) -> None:
            grid = _grid(root)
            del grid["0,0"]
            del grid["-1,0"]
            grid.attrs.update({"grid_keys": ["2,-1"], "grid_number_objects": [0]})
            root.attrs["number_rnas"] = 0

        empty = write_transcripts(tmp_path / "empty.zarr.zip", configure=delete_nonempty_tiles)
        points = read_transcripts(ArtifactFile(empty), features=None)
        pd.testing.assert_frame_equal(points.compute()[_COLUMNS], _expected().iloc[:0])

    def test_persist_empty_selection(self, tmp_path: Path) -> None:
        archive = write_transcripts(tmp_path / "transcripts.zarr.zip")
        points = read_transcripts(ArtifactFile(archive), features=("EMPTY",))
        store = tmp_path / "empty.zarr"
        SpatialData(points={"transcripts": points}).write(store)
        persisted = read_zarr(store).points["transcripts"]
        assert get_transformation(persisted, to_coordinate_system="global") == Identity()
        # A zero-row Parquet column preserves its categorical dtype but has no dictionary values.
        pd.testing.assert_frame_equal(persisted.compute()[_COLUMNS], _expected().iloc[:0], check_categorical=False)

    def test_process_scheduler_and_persistence(self, tmp_path: Path) -> None:
        archive = write_transcripts(tmp_path / "transcripts.zarr.zip")
        points = read_transcripts(ArtifactFile(archive), features=("G2", "G1"))
        # A graph with open ZIP handles would fail serialization or computing in a separate worker.
        serialized = pickle.loads(pickle.dumps(points))  # noqa: S301 - Graph created from the local synthetic fixture.
        expected = _expected().loc[[0, 1, 2, 4, 5]]
        pd.testing.assert_frame_equal(serialized.compute(scheduler="processes", num_workers=2)[_COLUMNS], expected)
        destination = tmp_path / "subset.zarr"
        SpatialData(points={"transcripts": points}).write(destination)
        persisted = read_zarr(destination).points["transcripts"].compute()
        pd.testing.assert_frame_equal(persisted[_COLUMNS], expected)

    def test_different_version_uses_the_recognized_schema(self, tmp_path: Path) -> None:
        def different_version(root: zarr.Group) -> None:
            root.attrs.update({"major_version": 42, "minor_version": 7})

        archive = write_transcripts(tmp_path / "transcripts.zarr.zip", configure=different_version)
        points = read_transcripts(ArtifactFile(archive), features=None)
        pd.testing.assert_frame_equal(points.compute()[_COLUMNS], _expected())

    @pytest.mark.parametrize(
        ("name", "value", "match"),
        [
            ("name", "BinnedTranscripts", "RnaDataset"),
            ("spatial_units", "pixel", "micron"),
            ("coordinate_space", "other", "coordinate_space"),
            ("gene_names", ["G1", "", "NegativeControl", "EMPTY"], "gene_names"),
            ("codeword_gene_mapping", [1, 4, 2, 0], "codeword_gene_mapping"),
            ("codeword_gene_mapping", [1, True, 2, 0], "codeword_gene_mapping"),
            ("codeword_gene_mapping", [1, 0], "codeword_gene_mapping"),
        ],
    )
    def test_malformed_root_metadata(self, tmp_path: Path, name: str, value: JSON, match: str) -> None:
        def configure(root: zarr.Group) -> None:
            root.attrs[name] = value

        archive = write_transcripts(tmp_path / "transcripts.zarr.zip", configure=configure)
        with pytest.raises(ReaderFormatError, match=match):
            _ = read_transcripts(ArtifactFile(archive), features=None)

    @pytest.mark.parametrize(
        ("name", "value", "match"),
        [
            ("grid_keys", ["0,0", "0,0", "-1,0"], "grid_keys"),
            ("grid_keys", ["0,0", "2,-1", "unexpected"], "grid_keys"),
            ("grid_number_objects", [4, -1, 3], "grid_number_objects"),
            ("grid_number_objects", [4, 0], "grid_number_objects"),
            ("grid_number_objects", [4, 0, 4], "grid_number_objects|location"),
        ],
    )
    def test_malformed_grid_metadata(self, tmp_path: Path, name: str, value: JSON, match: str) -> None:
        def configure(root: zarr.Group) -> None:
            _grid(root).attrs[name] = value

        archive = write_transcripts(tmp_path / "transcripts.zarr.zip", configure=configure)
        with pytest.raises(ReaderFormatError, match=match):
            _ = read_transcripts(ArtifactFile(archive), features=None)

    def test_unknown_and_ambiguous_feature(self, tmp_path: Path) -> None:
        archive = write_transcripts(tmp_path / "transcripts.zarr.zip")
        with pytest.raises(ValueError, match="unknown"):
            _ = read_transcripts(ArtifactFile(archive), features=("Unknown",))

        def configure(root: zarr.Group) -> None:
            root.attrs["gene_names"] = ["G1", "G1", "NegativeControl", "EMPTY"]
            root.attrs["codeword_gene_names"] = ["G1", "G1", "NegativeControl", "G1"]

        ambiguous = write_transcripts(tmp_path / "ambiguous.zarr.zip", configure=configure)
        with pytest.raises(ValueError, match="ambiguous"):
            _ = read_transcripts(ArtifactFile(ambiguous), features=("G1",))
        points = read_transcripts(ArtifactFile(ambiguous), features=None).compute()
        assert points["feature_name"].cat.categories.tolist() == ["G1", "NegativeControl", "EMPTY"]
        assert points["feature_index"].tolist() == [0, 0, 1, 2, 1, 1, 2]

    @pytest.mark.parametrize("value", [(0, 5), (1, 2), (0, 3)])
    def test_invalid_gene_offsets(self, tmp_path: Path, value: tuple[int, int]) -> None:
        def configure(root: zarr.Group) -> None:
            array = _tile(root)["gene_offset"]
            assert isinstance(array, zarr.Array)
            array[0, :] = np.asarray(value, dtype=np.uint32)

        archive = write_transcripts(tmp_path / "transcripts.zarr.zip", configure=configure)
        with pytest.raises(ReaderFormatError, match="gene_offset"):
            _ = read_transcripts(ArtifactFile(archive), features=("G1",))

    def test_offset_ranges_must_match_selected_codewords(self, tmp_path: Path) -> None:
        def incorrect_ranges(root: zarr.Group) -> None:
            array = _tile(root)["gene_offset"]
            assert isinstance(array, zarr.Array)
            array[:2, :] = np.array([[0, 3], [3, 3]], dtype=np.uint32)

        archive = write_transcripts(tmp_path / "transcripts.zarr.zip", configure=incorrect_ranges)
        points = read_transcripts(ArtifactFile(archive), features=("G1",))
        with pytest.raises(ReaderFormatError, match=r"gene_offset.*unselected codeword"):
            points.compute()

    def test_reopened_archive_must_keep_array_metadata(self, tmp_path: Path, mocker: MockerFixture) -> None:
        def different_version(root: zarr.Group) -> None:
            root.attrs.update({"major_version": 42, "minor_version": 7})

        archive = write_transcripts(tmp_path / "transcripts.zarr.zip", configure=different_version)
        points = read_transcripts(ArtifactFile(archive), features=None)

        def wrong_width(root: zarr.Group) -> None:
            different_version(root)
            tile = _tile(root)
            del tile["location"]
            tile.create_array("location", data=np.zeros((4, 2), dtype=np.float32), chunks=(2, 2))

        write_transcripts(archive, configure=wrong_width)
        close = mocker.spy(ZipStore, "close")
        with pytest.raises(ReaderFormatError, match="grid/0,0/location") as error:
            points.get_partition(0).compute(scheduler="synchronous")
        assert error.value.context.detected_version == "42.7"
        close.assert_called_once()

    @pytest.mark.parametrize(
        ("name", "bad"),
        [("location", float("inf")), ("codeword_identity", 999), ("overlaps_nucleus", 2)],
    )
    def test_malformed_lazy_payload(self, tmp_path: Path, name: str, bad: float) -> None:
        def configure(root: zarr.Group) -> None:
            array = _tile(root)[name]
            assert isinstance(array, zarr.Array)
            array[0, 0] = bad

        archive = write_transcripts(tmp_path / "transcripts.zarr.zip", configure=configure)
        points = read_transcripts(ArtifactFile(archive), features=None)
        with pytest.raises(ReaderFormatError, match=name):
            points.compute()

    def test_partition_row_limit(self, tmp_path: Path, mocker: MockerFixture) -> None:
        archive = write_transcripts(tmp_path / "transcripts.zarr.zip")
        mocker.patch.object(_transcripts, "_MAX_PARTITION_ROWS", 2)
        points = read_transcripts(ArtifactFile(archive), features=None)
        parts = [part.compute() for part in points.to_delayed()]
        assert [list(part.index) for part in parts] == [[0, 1], [2, 3], [4, 5], [6]]
        pd.testing.assert_frame_equal(points.compute()[_COLUMNS], _expected())

    def test_partition_never_rereads_global_metadata(self, tmp_path: Path, mocker: MockerFixture) -> None:
        archive = write_transcripts(tmp_path / "transcripts.zarr.zip")
        points = read_transcripts(ArtifactFile(archive), features=None)
        reads = mocker.spy(ZipFile, "open")
        actual = points.get_partition(0).compute(scheduler="synchronous")
        pd.testing.assert_frame_equal(actual[_COLUMNS], _expected().iloc[:4])
        opened_members = {call.args[1] for call in reads.mock_calls}
        assert "grid/0,0/location/.zarray" in opened_members
        assert ".zattrs" not in opened_members
        assert "grid/.zattrs" not in opened_members
