"""Seeker H5AD validity, direct storage keys and named analysis fields."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.curio._schemas import cluster_feature_types, metric_types, moran_types, validate_h5ad


class TestH5ad:
    @pytest.mark.parametrize("shape", [(3, 0), (0, 3), None])
    def test_requires_expression(self, shape: tuple[int, int] | None) -> None:
        table = ad.AnnData(shape=(2, 2)) if shape is None else ad.AnnData(np.zeros(shape))
        with pytest.raises(ReaderFormatError, match="nonempty bead-by-feature"):
            validate_h5ad(table)

    @pytest.mark.parametrize("bad_index", [["", "x"], ["x", "x"], [None, "x"], [7, 8]])
    def test_decoded_ids(self, bad_index: list[str | None] | list[int]) -> None:
        table = ad.AnnData(np.ones((2, 2)))
        assert isinstance(table.var, pd.DataFrame)
        table.var.index = pd.Index(bad_index)
        with pytest.raises(ReaderFormatError, match="var index"):
            validate_h5ad(table)

    def test_duplicate_annotation_names(self) -> None:
        table = ad.AnnData(np.ones((2, 2)), obs=pd.DataFrame({"a": [1, 2], "b": [2, 1]}, index=["x", "y"]))
        assert isinstance(table.obs, pd.DataFrame)
        table.obs.columns = ["x", "x"]
        with pytest.raises(ReaderFormatError, match="obs columns"):
            validate_h5ad(table)

    @pytest.mark.parametrize("slot", ["obs", "var", "uns", "layers", "obsm"])
    def test_reserved_storage_name(self, slot: str) -> None:
        table = ad.AnnData(np.ones((2, 2)))
        if slot == "obs":
            table.obs_names.name = "zarr.json"
        elif slot == "var":
            table.var["zarr.json"] = [1, 2]
        else:
            getattr(table, slot)["zarr.json"] = np.ones((2, 2))
        with pytest.raises(ReaderFormatError, match=f"zarr.json in {slot}"):
            validate_h5ad(table)


class TestReportTypes:
    def test_positional_moran_header(self) -> None:
        assert moran_types(("", "I", "rank")) == pa.schema(
            [("", pa.string()), ("I", pa.float64()), ("rank", pa.float64())]
        )

    @pytest.mark.parametrize("columns", [("gene",), ("gene", ""), ("id", "I\0x"), ("i\0d", "I"), ("id", "zarr.json")])
    def test_missing_or_unstorable_statistics(self, columns: tuple[str, ...]) -> None:
        with pytest.raises(ReaderFormatError):
            moran_types(columns)

    @pytest.mark.parametrize("name", ["", "_index", ".", "..", "p/q", "zarr.json"])
    def test_unstorable_report_headers(self, name: str) -> None:
        with pytest.raises(ReaderFormatError):
            cluster_feature_types(("gene", "cluster", name))

    @pytest.mark.parametrize(
        "fields",
        [
            ("", "Value", "Category"),
            ("", "Values", "Metric", "Category"),
            ("", "Value", "Values", "Category"),
            ("Values", "", "Category"),
        ],
    )
    def test_invalid_or_ambiguous_r_metrics(self, fields: tuple[str, ...]) -> None:
        with pytest.raises(ReaderFormatError, match="header"):
            metric_types(fields)

    def test_r_reports_require_seurat_fields(self) -> None:
        with pytest.raises(ReaderFormatError, match="cluster"):
            cluster_feature_types(("gene", "type"), r_row_names=True)
        with pytest.raises(ReaderFormatError, match="MoransI_observed"):
            moran_types(("id", "I"), r_row_names=True)

    def test_no_positional_metric_fallback(self) -> None:
        with pytest.raises(ReaderFormatError) as caught:
            metric_types(("Metric", "Description", "Category"))
        assert "Description" in str(caught.value)
        assert "Value" in str(caught.value)
