"""Native Atera archive ownership, node types and codecs."""

from __future__ import annotations

from typing import TYPE_CHECKING
from zipfile import ZipFile

import numpy as np
import pytest
import zarr
from zarr.storage import ZipStore

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.atera._archive import array, group_at, open_group, validate_codecs

if TYPE_CHECKING:
    from pathlib import Path


class TestOpenGroup:
    def test_missing_group_and_corrupt_zip(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "bad.zip")
        with ZipFile(path, "w"):
            pass
        for contents in (path.read_bytes(), b"broken zip"):
            path.write_bytes(contents)
            with pytest.raises(ReaderFormatError, match="native Zarr v2") as exc, open_group(path):
                pass
            assert any(str(path) in note for note in exc.value.__notes__)

    def test_node_kinds_and_error_context(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "nodes.zip")
        with ZipStore(path, mode="w") as store:
            root = zarr.open_group(store, mode="w", zarr_format=2)
            root.create_group("nodes").create_array("a", data=np.arange(4))
        with (
            pytest.raises(ReaderFormatError, match="native array") as caught,
            open_group(path, version="1.0") as (root, _),
        ):
            array(root, "nodes")
        assert "nodes.zip" in " ".join(caught.value.__notes__)
        with open_group(path, version="1.0") as (root, _):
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
