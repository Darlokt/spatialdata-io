"""Atera writer validation independent of reader discovery and parsing."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.sparse import csr_array
from spatialdata import SpatialData

from spatialdata_io.writers import write_atera_cell_feature_matrix

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.atera


@pytest.fixture
def table() -> AnnData:
    obs = pd.DataFrame(
        {
            "barcode": ["a", "b"],
            "cell_id": [2**53 + 1, 4],
            "cluster": pd.Categorical(["A", "B"]),
            "centroid_column": [1.5, 2.0],
            "centroid_row": [3.0, 4.0],
        },
        index=["a", "b"],
    )
    var = pd.DataFrame(
        {
            "feature_id": ["id1", "id2"],
            "feature_name": ["G", "G"],
            "feature_type": ["Gene Expression", "Negative Control Probe"],
        },
        index=["id1", "id2"],
    )
    return AnnData(X=csr_array(np.array([[0, 1], [2, 0]], dtype=np.int32)), obs=obs, var=var)


@pytest.mark.parametrize("bad", [1.5, -1, 2**31, float("nan")])
def test_bad_count(tmp_path: Path, table: AnnData, bad: float) -> None:
    assert isinstance(table.X, csr_array)
    counts = table.X.astype(np.float32)
    counts.data[-1] = bad
    table.X = counts
    output = tmp_path / "invalid.zip"
    with pytest.raises(ValueError, match=r"int32|finite"):
        write_atera_cell_feature_matrix(table, output)
    assert not output.exists()


def test_matrix_selection_and_missing_data(tmp_path: Path, table: AnnData) -> None:
    data = SpatialData(tables={"table": table})
    path = tmp_path / "proposed.zip"
    with pytest.raises(ValueError, match="Missing Atera table"):
        write_atera_cell_feature_matrix(data, path, table_name="absent")
    with pytest.raises(ValueError, match="table_name"):
        write_atera_cell_feature_matrix(table, path, table_name="absent")
    with pytest.raises(ValueError, match="Missing raw count layer"):
        write_atera_cell_feature_matrix(data, path, x_layer="raw")
    table.X = None
    with pytest.raises(TypeError, match="in-memory"):
        write_atera_cell_feature_matrix(table, path)
    assert not path.exists()


@pytest.mark.parametrize(
    ("column", "values", "reason"),
    [
        ("cell_id", [1, 1], "cell_id"),
        ("cell_id", [1, -1], "cell_id"),
        ("barcode", ["b", "a"], "barcode"),
        ("centroid_row", [1.0, np.inf], "centroid_row"),
        ("../invalid", ["run", "control"], "Zarr array name"),
        ("batch", ["run", None], "batch"),
        ("qc", pd.array([None, 2**60 + 1], dtype="UInt64"), "missing integer"),
    ],
)
def test_invalid_observations(
    tmp_path: Path,
    table: AnnData,
    column: str,
    values: list[int] | list[float] | list[str | None] | pd.api.extensions.ExtensionArray,
    reason: str,
) -> None:
    assert isinstance(table.obs, pd.DataFrame)
    table.obs[column] = values
    path = tmp_path / "out.zip"
    with pytest.raises(ValueError, match=reason):
        write_atera_cell_feature_matrix(table, path)
    assert not path.exists()


def test_feature_identity(tmp_path: Path, table: AnnData) -> None:
    path = tmp_path / "out.zip"
    assert isinstance(table.var, pd.DataFrame)
    table.var_names = ["id2", "id1"]
    with pytest.raises(ValueError, match="feature_id"):
        write_atera_cell_feature_matrix(table, path)
    table.var_names = ["id1", "id2"]
    table.var["feature_name"] = ["", "A"]
    with pytest.raises(ValueError, match="feature_name"):
        write_atera_cell_feature_matrix(table, path)
    del table.var["feature_id"]
    with pytest.raises(ValueError, match="feature_id"):
        write_atera_cell_feature_matrix(table, path)


def test_analysis_metadata(tmp_path: Path, table: AnnData) -> None:
    path = tmp_path / "out.zip"
    table.uns["atera"] = {"clusterings": '{"name":"incomplete"}'}
    with pytest.raises(ValueError, match="clusterings"):
        write_atera_cell_feature_matrix(table, path)
    del table.uns["atera"]
    table.obsm["invalid"] = np.zeros((2, 1, 1))
    with pytest.raises(ValueError, match="invalid"):
        write_atera_cell_feature_matrix(table, path)
    del table.obsm["invalid"]
    table.uns["cluster_colors"] = ["#eee"]
    with pytest.raises(ValueError, match="color"):
        write_atera_cell_feature_matrix(table, path)
    assert not path.exists()
