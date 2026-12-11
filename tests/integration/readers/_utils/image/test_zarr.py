"""Path-backed Zarr raster workflows with real ZIP members and logical chunks."""

from __future__ import annotations

import pickle
from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest
import zarr
from dask.callbacks import Callback
from zarr.abc.store import RangeByteRequest, SuffixByteRequest
from zarr.storage import LocalStore, ZipStore

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.image.zarr import ZarrArraySource, read_zarr
from spatialdata_io.readers._utils.paths.artifacts import ArtifactDirectory, ArtifactFile, DatasetRoot

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture

CONTEXT = ReaderErrorContext("test reader", "selection", detected_version="v1")


class TestReadZarr:
    """Keep graph creation metadata-only and open only intersecting source chunks."""

    @pytest.mark.parametrize(
        ("storage", "zarr_format", "sharded"),
        [("zip", 2, False), ("directory", 3, False), ("directory", 3, True), ("zip", 3, True)],
    )
    def test_native_selection_and_edge(
        self,
        tmp_path: Path,
        mocker: MockerFixture,
        *,
        storage: Literal["zip", "directory"],
        zarr_format: Literal[2, 3],
        sharded: bool,
    ) -> None:
        # A ZIP may be reached through a symlink with a different suffix.
        location: DatasetRoot | ArtifactFile
        if storage == "zip":
            alias = tmp_path / "mosaic.ome.zarr.zip"
            alias.symlink_to(tmp_path / "mosaic-payload")
            path = ArtifactFile(alias.resolve())
            location = path
            output = ZipStore(path, mode="w")
        else:
            path = ArtifactDirectory(tmp_path / "mosaic.ome.zarr")
            location = DatasetRoot(path, "strict")
            output = LocalStore(path)
        if zarr_format == 2:
            values = np.arange(60, dtype=np.uint32).reshape(6, 10) + np.uint32(2**31)
            chunks = (4, 4)
            window = (slice(4, 6), slice(9, 10))
            edge_chunk = (slice(4, 6), slice(8, 10))
            shards = None
        else:
            values = np.arange(3 * 7 * 9, dtype=np.uint8).reshape(3, 7, 9)
            chunks = (2, 3, 4)
            window = (slice(2, 3), slice(6, 7), slice(8, 9))
            edge_chunk = window
            shards = (2, 6, 8) if sharded else None
        with output:
            array = (
                zarr.create_group(store=output, zarr_format=zarr_format)
                .create_group("image")
                .create_array("level", data=values, chunks=chunks, shards=shards)
            )
            source = ZarrArraySource(location, array.path, zarr_format, array.shape, array.chunks, array.dtype)
        opened = mocker.spy(zarr, "open_array")
        read = mocker.spy(zarr.Array, "__getitem__")
        closed = mocker.spy(type(output), "close")
        tasks: list[object] = []
        with Callback(posttask=lambda *args: tasks.append(args)):
            data = read_zarr(source, context=CONTEXT)
        assert tasks == []
        opened.assert_not_called()
        read.assert_not_called()
        assert data.dtype == values.dtype
        assert data.shape == values.shape
        assert data.chunksize == chunks

        # The store that supplied metadata has exited before serialization and compute.
        cropped = pickle.loads(pickle.dumps(data[window]))  # noqa: S301 - Test-owned graph.
        np.testing.assert_array_equal(cropped.compute(scheduler="synchronous"), values[window])
        opened.assert_called_once()
        read.assert_called_once()
        assert read.call_args.args[1] == edge_chunk
        closed.assert_called_once()

    def test_reads_part_of_a_stored_shard(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = ArtifactFile(tmp_path / "sharded.zip")
        values = np.random.default_rng(2026).integers(0, 256, size=(2, 256, 256), dtype=np.uint8)
        chunks = (2, 64, 64)
        with ZipStore(path, mode="w") as store:
            zarr.create_group(store=store, zarr_format=3).create_array(
                "level", data=values, chunks=chunks, shards=(2, 256, 256)
            )
        source = ZarrArraySource(path, "level", 3, values.shape, chunks, values.dtype)
        requests = mocker.spy(ZipStore, "_get")
        data = read_zarr(source, context=CONTEXT)

        window = (0, slice(130, 132), slice(193, 196))
        np.testing.assert_array_equal(data[window].compute(scheduler="synchronous"), values[window])

        shard_reads = [call.kwargs["byte_range"] for call in requests.call_args_list if call.args[1] == "level/c/0/0/0"]
        assert len(shard_reads) == 2
        index, payload = shard_reads
        assert isinstance(index, SuffixByteRequest)
        assert index.suffix == 16 * 16 + 4
        assert isinstance(payload, RangeByteRequest)
        assert payload.start > 0
        assert 0 < payload.end - payload.start < values.nbytes // 4

    @pytest.mark.parametrize("linked_member", ["level/zarr.json", "level", "level/c/0/1", "level/c/0/0"])
    def test_directory_checks_members_at_read_time(self, tmp_path: Path, linked_member: str) -> None:
        path = ArtifactDirectory(tmp_path / "mosaic.ome.zarr")
        # The last case stores two logical chunks in one shard.
        shards = (2, 8) if linked_member == "level/c/0/0" else None
        values = np.arange(10, dtype=np.uint8).reshape((2, 5))
        with LocalStore(path) as output:
            array = zarr.create_group(store=output, zarr_format=3).create_array(
                "level", data=values, chunks=(2, 4), shards=shards
            )
            chunks = array.chunks
        link = path / linked_member
        target = tmp_path / "linked-member"
        link.rename(target)
        link.symlink_to(target, target_is_directory=target.is_dir())
        strict = ZarrArraySource(DatasetRoot(path, "strict"), "level", 3, values.shape, chunks, values.dtype)
        relaxed = ZarrArraySource(DatasetRoot(path, "relaxed"), "level", 3, values.shape, chunks, values.dtype)

        data = read_zarr(strict, context=CONTEXT)
        if linked_member == "level/c/0/1":
            np.testing.assert_array_equal(data[:, :1].compute(scheduler="synchronous"), values[:, :1])
        with pytest.raises(ReaderFormatError, match="Zarr member resolving outside the store"):
            data[:, 4:5].compute(scheduler="synchronous")

        observed = read_zarr(relaxed, context=CONTEXT)[:, 4:5].compute(scheduler="synchronous")
        np.testing.assert_array_equal(observed, values[:, 4:5])

    def test_absent_directory_chunk_keeps_fill(self, tmp_path: Path) -> None:
        path = ArtifactDirectory(tmp_path / "mosaic.ome.zarr")
        chunks = (2, 4)
        shape = (4, 5)
        dtype = np.dtype(np.uint8)
        with LocalStore(path) as output:
            zarr.create_group(store=output, zarr_format=3).create_array(
                "level", shape=shape, chunks=chunks, dtype=dtype, fill_value=17
            )
        source = ZarrArraySource(DatasetRoot(path, "strict"), "level", 3, shape, chunks, dtype)
        observed = read_zarr(source, context=CONTEXT).compute(scheduler="synchronous")
        np.testing.assert_array_equal(observed, np.full(shape, 17, dtype=dtype))

    @pytest.mark.parametrize("policy", ["strict", "relaxed"])
    @pytest.mark.parametrize("version", [2, 3])
    @pytest.mark.parametrize("damage", ["dangling", "directory", "parent"])
    def test_broken_members_never_become_fill(
        self, tmp_path: Path, policy: Literal["strict", "relaxed"], version: Literal[2, 3], damage: str
    ) -> None:
        path = ArtifactDirectory(tmp_path / "mosaic.zarr")
        values = np.full((2, 4), 73, dtype=np.uint16)
        with LocalStore(path) as output:
            zarr.create_group(store=output, zarr_format=version).create_array(
                "level", data=values, chunks=(2, 2), fill_value=17
            )
        member = path / ("level/0.1" if version == 2 else "level/c/0/1")
        if damage == "parent":
            member.parent.rename(path / "detached")
            member.parent.symlink_to("missing", target_is_directory=True)
        else:
            member.unlink()
            if damage == "directory":
                member.mkdir()
            else:
                member.symlink_to("missing")

        source = ZarrArraySource(DatasetRoot(path, policy), "level", version, values.shape, (2, 2), values.dtype)
        data = read_zarr(source, context=CONTEXT)
        if damage != "parent":
            np.testing.assert_array_equal(data[:, :2].compute(scheduler="synchronous"), values[:, :2])
        with pytest.raises(ReaderFormatError, match="Zarr member") as caught:
            data[:, 2:].compute(scheduler="synchronous")
        assert caught.value.context == CONTEXT
