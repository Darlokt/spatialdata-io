"""Parquet source lifetimes."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.xenium._tabular import open_parquet

if TYPE_CHECKING:
    from pathlib import Path


class TestOpenParquet:
    def test_closes_on_success(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "transcripts.parquet")
        pq.write_table(pa.table({"feature_name": ["GeneA"]}), path)
        with open_parquet(path) as source:
            assert source.read().column("feature_name").to_pylist() == ["GeneA"]
        assert source.closed

    def test_closes_on_consumer_io_failure(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "transcripts.parquet")
        pq.write_table(pa.table({"feature_name": ["GeneA"]}), path)
        message = "interrupted"
        with pytest.raises(OSError, match="interrupted"), open_parquet(path) as source:
            raise OSError(message)
        assert source.closed
