"""Seeker H5AD validity, direct storage keys and named analysis fields."""

from __future__ import annotations

from typing import TYPE_CHECKING

import anndata as ad
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.curio._layout import CLUSTER_FEATURES, METRICS, MORAN
from spatialdata_io.readers.curio._schemas import cluster_feature_types, metric_types, moran_types, validate_h5ad

if TYPE_CHECKING:
    from pathlib import Path


class TestH5ad:
    @pytest.mark.parametrize("shape", [(3, 0), (0, 3), None])
    def test_requires_expression(self, tmp_path: Path, shape: tuple[int, int] | None) -> None:
        table = ad.AnnData(shape=(2, 2)) if shape is None else ad.AnnData(np.zeros(shape))
        with pytest.raises(ReaderFormatError, match="nonempty bead-by-feature"):
            validate_h5ad(table, ArtifactFile(tmp_path / "sample.h5ad"))

    @pytest.mark.parametrize("bad_index", [["", "x"], ["x", "x"], [None, "x"], [7, 8]])
    def test_decoded_ids(self, tmp_path: Path, bad_index: list[str | None] | list[int]) -> None:
        table = ad.AnnData(np.ones((2, 2)))
        assert isinstance(table.var, pd.DataFrame)
        table.var.index = pd.Index(bad_index)
        with pytest.raises(ReaderFormatError, match="var index"):
            validate_h5ad(table, ArtifactFile(tmp_path / "sample.h5ad"))

    def test_duplicate_annotation_names(self, tmp_path: Path) -> None:
        table = ad.AnnData(np.ones((2, 2)), obs=pd.DataFrame({"a": [1, 2], "b": [2, 1]}, index=["x", "y"]))
        assert isinstance(table.obs, pd.DataFrame)
        table.obs.columns = ["x", "x"]
        with pytest.raises(ReaderFormatError, match="obs columns"):
            validate_h5ad(table, ArtifactFile(tmp_path / "sample.h5ad"))

    @pytest.mark.parametrize("slot", ["obs", "var", "uns", "layers", "obsm"])
    def test_reserved_storage_name(self, tmp_path: Path, slot: str) -> None:
        table = ad.AnnData(np.ones((2, 2)))
        if slot == "obs":
            table.obs_names.name = "zarr.json"
        elif slot == "var":
            table.var["zarr.json"] = [1, 2]
        else:
            getattr(table, slot)["zarr.json"] = np.ones((2, 2))
        with pytest.raises(ReaderFormatError, match=f"zarr.json in {slot}"):
            validate_h5ad(table, ArtifactFile(tmp_path / "sample.h5ad"))


class TestReportTypes:
    def test_positional_moran_header(self, tmp_path: Path) -> None:
        assert moran_types(("", "I", "rank"), ArtifactFile(tmp_path / "stats")) == pa.schema(
            [("", pa.string()), ("I", pa.float64()), ("rank", pa.float64())]
        )

    @pytest.mark.parametrize("columns", [("gene",), ("gene", ""), ("id", "I\0x"), ("i\0d", "I"), ("id", "zarr.json")])
    def test_missing_or_unstorable_statistics(self, tmp_path: Path, columns: tuple[str, ...]) -> None:
        with pytest.raises(ReaderFormatError) as error:
            moran_types(columns, ArtifactFile(tmp_path / "stats"))
        assert error.value.context == MORAN

    @pytest.mark.parametrize("name", ["", "_index", ".", "..", "p/q", "zarr.json"])
    def test_unstorable_report_headers(self, tmp_path: Path, name: str) -> None:
        with pytest.raises(ReaderFormatError) as error:
            cluster_feature_types(("gene", "cluster", name), ArtifactFile(tmp_path / "report"))
        assert error.value.context == CLUSTER_FEATURES

    def test_no_positional_metric_fallback(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "metrics")
        with pytest.raises(ReaderFormatError) as caught:
            metric_types(("Metric", "Description", "Category"), path)
        assert caught.value.context == METRICS
        assert caught.value.path == path
        assert "Description" in caught.value.found
        assert "Value" in caught.value.expected
