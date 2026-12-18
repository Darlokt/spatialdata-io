"""Errors and empty selections at the lazy Zarr array boundary."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING

import numpy as np
import pytest
import zarr
from zarr.abc.store import RangeByteRequest
from zarr.core.buffer import default_buffer_prototype
from zarr.storage import LocalStore, ZipStore

from spatialdata_io.readers._utils.errors import RasterFormatError, ReaderFormatError, SourceIdentity
from spatialdata_io.readers._utils.image.zarr import ZarrArraySource, _ContainedLocalStore, read_zarr
from spatialdata_io.readers._utils.paths.artifacts import ArtifactDirectory, ArtifactFile, DatasetRoot

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture

CONTEXT = SourceIdentity("test reader", "volume", version="v1")


class TestContainedLocalStore:
    @pytest.mark.parametrize("key", ["../sibling", "/absolute", "level\\other"])
    def test_relaxed_still_requires_relative_keys(self, tmp_path: Path, key: str) -> None:
        with (
            _ContainedLocalStore(tmp_path, path_policy="relaxed") as store,
            pytest.raises(ReaderFormatError, match="a relative Zarr storage key"),
        ):
            store.get_sync(key)

    def test_disappearing_store_is_not_an_absent_chunk(self, tmp_path: Path) -> None:
        root = tmp_path / "store"
        root.mkdir()
        with _ContainedLocalStore(root, path_policy="strict") as store:
            root.rmdir()
            with pytest.raises(FileNotFoundError):
                store.get_sync("c/0/0")

    def test_partial_values_accept_internal_symlink(self, tmp_path: Path) -> None:
        (tmp_path / "target").write_bytes(b"012345")
        (tmp_path / "chunk").symlink_to(tmp_path / "target")
        with _ContainedLocalStore(tmp_path, path_policy="strict") as store:
            (buffer,) = asyncio.run(
                store.get_partial_values(default_buffer_prototype(), [("chunk", RangeByteRequest(1, 4))])
            )
        assert buffer is not None
        assert buffer.to_bytes() == b"123"


class TestReadZarr:
    @pytest.mark.parametrize("fill", [None, 0])
    def test_omitted_v2_chunk_respects_fill_on_access(self, tmp_path: Path, fill: int | None) -> None:
        path = ArtifactDirectory(tmp_path / "labels.zarr")
        with LocalStore(path) as output:
            array = zarr.create_array(store=output, shape=(3, 5), chunks=(2, 4), dtype=np.uint32, zarr_format=2)
            array[:2, :4] = np.ones((2, 4), np.uint32)
        header = path / ".zarray"
        header.write_text(json.dumps({**json.loads(header.read_text()), "fill_value": fill}))
        source = ZarrArraySource(DatasetRoot(path, "strict"), "", 2, (3, 5), (2, 4), np.dtype(np.uint32))
        pixels = read_zarr(source, identity=CONTEXT)
        assert pixels[0, 0].compute() == 1
        if fill is None:
            with pytest.raises(ReaderFormatError) as caught:
                pixels[2, 4].compute()
            assert "1.1" in str(caught.value)
            assert any("v1" in note for note in caught.value.__notes__)
        else:
            assert pixels[2, 4].compute() == 0

    def test_missing_zip_at_compute_preserves_filename(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "raster.zip")
        source = ZarrArraySource(path, "level", 2, (3, 5), (2, 4), np.dtype(np.uint32))
        pixels = read_zarr(source, identity=CONTEXT)

        with pytest.raises(FileNotFoundError) as error:
            pixels[0, 0].compute(scheduler="synchronous")

        assert error.value.filename == str(path)
        assert any("volume" in note and "v1" in note for note in error.value.__notes__)

    def test_closes_zip_when_decoding_fails(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = ArtifactFile(tmp_path / "raster.zip")
        with ZipStore(path, mode="w") as store:
            zarr.create_array(store=store, name="level", shape=(3, 5), chunks=(2, 4), dtype=np.uint32, zarr_format=2)
        source = ZarrArraySource(path, "level", 2, (3, 5), (2, 4), np.dtype(np.uint32))
        close = mocker.spy(ZipStore, "close")
        injected_error = ValueError("invalid coded chunk")
        mocker.patch.object(zarr.Array, "__getitem__", side_effect=injected_error)

        with pytest.raises(ValueError, match="invalid coded chunk") as error:
            read_zarr(source, identity=CONTEXT)[2:3, 4:5].compute(scheduler="synchronous")

        assert error.value is injected_error
        assert any("Zarr array 'level'" in note for note in error.value.__notes__)
        assert any(str(path) in note and "v1" in note and "volume" in note for note in error.value.__notes__)
        close.assert_called_once()

    @pytest.mark.parametrize(("shape", "dtype"), [((3, 3), "uint32"), ((3, 5), "uint8")])
    def test_detects_array_that_changed_after_inspection(
        self, tmp_path: Path, shape: tuple[int, int], dtype: str
    ) -> None:
        path = ArtifactDirectory(tmp_path / "raster.zarr")
        source = ZarrArraySource(DatasetRoot(path, "strict"), "", 3, (3, 5), (2, 4), np.dtype(np.uint32))
        with LocalStore(path) as output:
            zarr.create_array(store=output, shape=shape, chunks=(2, 4), dtype=dtype, zarr_format=3)

        with pytest.raises(RasterFormatError, match=r"Expected chunk shape \(2, 4\) and dtype uint32"):
            read_zarr(source, identity=CONTEXT)[:2, :4].compute(scheduler="synchronous")

    def test_empty_array_does_not_open_store(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = ArtifactDirectory(tmp_path / "empty.zarr")
        source = ZarrArraySource(DatasetRoot(path, "strict"), "level", 3, (0, 9), (2, 4), np.dtype(np.uint8))
        open_array = mocker.spy(zarr, "open_array")
        data = read_zarr(source, identity=CONTEXT)

        computed = data.compute(scheduler="synchronous")

        assert computed.shape == (0, 9)
        assert computed.dtype == np.uint8
        open_array.assert_not_called()
