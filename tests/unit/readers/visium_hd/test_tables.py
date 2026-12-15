"""Shared count ingestion, HD population validation and independent linkage."""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING

import pandas as pd
import pytest
from scipy.sparse import csr_array

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.visium_hd import _tables as tables

if TYPE_CHECKING:
    from pathlib import Path


class TestLinkTable:
    """Link only against the independent materialized target IDs."""

    @pytest.mark.parametrize("last_id", [5, 3])
    def test_target_membership(self, tmp_path: Path, last_id: int) -> None:
        obs = pd.DataFrame({"instance_id": pd.Series([2, 5], dtype="int64[pyarrow]").array}, index=["first", "second"])
        with nullcontext() if last_id == 5 else pytest.raises(ReaderFormatError):
            result = tables.link_table(
                csr_array([[1], [2]]),
                obs,
                pd.DataFrame(index=["Gene"]),
                "boundaries",
                pd.Index([2, last_id]),
                centres=None,
                make_var_names_unique=True,
                position="vendor cell centroid",
                counts_path=ArtifactFile(tmp_path / "matrix.h5"),
                version="4.1.0",
            )
            assert result.uns["spatialdata_attrs"]["region"] == "boundaries"
            assert not result.obsm
            assert "spatialdata_io_positions" not in result.uns
            assert result.obs["region"].cat.categories.tolist() == ["boundaries"]
            result.write_h5ad(tmp_path / "roundtrip.h5ad")
