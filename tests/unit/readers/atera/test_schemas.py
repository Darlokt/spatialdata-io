"""Native Atera archive ownership, node types, codecs and integer packing."""

from __future__ import annotations

from typing import TYPE_CHECKING
from zipfile import ZipFile

import numpy as np
import pytest
import zarr
from zarr.storage import ZipStore

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.atera._schemas import array, group_at, open_group, pack_ids, validate_codecs

if TYPE_CHECKING:
    from pathlib import Path


class TestPackIds:
    def test_all_bits_survive_integer_conversion(self) -> None:
        pairs = np.array([[0xFFFFFFFF, 1], [1, 0x200000], [0, 0x80000000], [0xFFFFFFFF, 0xFFFFFFFF]], dtype=">u4")
        assert pack_ids(pairs).tolist() == [2**33 - 1, 2**53 + 1, -(2**63), -1]


class TestOpenGroup:
    def test_missing_group_and_corrupt_zip(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "bad.zip")
        with ZipFile(path, "w"):
            pass
        for contents in (path.read_bytes(), b"broken zip"):
            path.write_bytes(contents)
            with pytest.raises(ReaderFormatError, match="native Zarr v2") as exc, open_group(path):
                pass
            assert exc.value.path == path

    def test_node_kinds_and_error_context(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "nodes.zip")
        with ZipStore(path, mode="w") as store:
            root = zarr.open_group(store, mode="w", zarr_format=2)
            root.create_group("nodes").create_array("a", data=np.arange(4))
        with pytest.raises(ReaderFormatError, match="native array") as caught, open_group(path) as root:
            array(root, "nodes")
        assert "nodes.zip" in " ".join(caught.value.__notes__)
        with open_group(path) as root:
            assert array(group_at(root, "nodes"), "a").shape == (4,)
            with pytest.raises(ReaderFormatError, match="native group"):
                group_at(root, "nodes/a")


class TestValidateCodecs:
    @pytest.mark.parametrize("codec", ["blosc", "bz2", "gzip", "lz4", "lzma", "zlib", "zstd"])
    def test_lossless_byte_compressors(self, codec: str) -> None:
        root = zarr.group(zarr_format=2)
        root.create_array("a", data=np.arange(3), compressor={"id": codec})
        np.testing.assert_array_equal(array(root, "a")[:], [0, 1, 2])

    def test_other_encoding(self) -> None:
        root = zarr.group(zarr_format=3)
        node = root.create_array("a", data=np.arange(3))
        with pytest.raises(ReaderFormatError, match="unsupported array encoding"):
            validate_codecs(node)
