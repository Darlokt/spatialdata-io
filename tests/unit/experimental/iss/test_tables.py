"""ISS H5AD ownership, annotation edits and exact sparse expression."""

from __future__ import annotations

from typing import TYPE_CHECKING

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from anndata._io.specs.registry import IORegistryError
from scipy import sparse

from spatialdata_io.experimental.iss._tables import read_table
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


def _read(path: Path, column: str | None = None) -> ad.AnnData:
    table, _ = read_table(
        ArtifactFile(path),
        region="cell_labels",
        label_dtype=np.dtype("int32"),
        label_id_column=column,
        make_var_names_unique=True,
    )
    return table


@pytest.mark.parametrize(("damage", "error"), [("index", KeyError), ("encoding", IORegistryError)])
def test_decode_error_keeps_type_and_path(tmp_path: Path, damage: str, error: type[Exception]) -> None:
    path = tmp_path / "cells.h5ad"
    ad.AnnData(np.zeros((1, 1))).write_h5ad(path)
    with h5py.File(path, "r+") as file:
        if damage == "index":
            del file["obs/_index"]
        else:
            file["X"].attrs["encoding-type"] = "unknown"
    with pytest.raises(error) as caught:
        _read(path)
    assert any("iss" in note and str(path) in note for note in caught.value.__notes__)


@pytest.mark.parametrize("column", ["label_id", "Label_ID", "Region"])
def test_explicit_id_source_and_reserved_names(tmp_path: Path, column: str) -> None:
    path = tmp_path / "cells.h5ad"
    obs = pd.DataFrame({column: pd.array([2, 7], dtype="Int8"), "note": [1, 2]}, index=["b", "a"])
    table = ad.AnnData(np.zeros((2, 1)), obs=obs)
    table.obsm["spatial_source"] = np.array([[10], [20]])
    table.write_h5ad(path)
    if column == "label_id":
        result = _read(path, column)
        assert list(result.obs) == ["label_id", "note", "region"]
    else:
        with pytest.warns(UserWarning, match="obs"):
            result = _read(path, column)
        assert result.obs[column + "_1"].dtype == pd.Int8Dtype()
    assert result.obs_names.tolist() == ["b", "a"]
    np.testing.assert_array_equal(result.obs["label_id"], np.array([2, 7], dtype=np.uint32), strict=True)
    np.testing.assert_array_equal(result.obsm["spatial_source"], [[10], [20]])


def test_generated_region_cannot_claim_imported_colors(tmp_path: Path) -> None:
    path = tmp_path / "cells.h5ad"
    table = ad.AnnData(np.zeros((1, 1)), obs=pd.DataFrame(index=["7"]))
    table.uns["region_colors"] = ["red"]
    table.write_h5ad(path)
    with pytest.raises(ReaderFormatError, match="region_colors") as caught:
        _read(path)
    assert any(str(path) in note for note in caught.value.__notes__)


def test_repaired_named_index_collision(tmp_path: Path) -> None:
    path = tmp_path / "named.h5ad"
    obs = pd.DataFrame({"Cell Name": ["a", "b"]}, index=pd.Index(["7", "2"], name="Cell_Name"))
    ad.AnnData(np.zeros((2, 1)), obs=obs).write_h5ad(path)
    with pytest.warns(UserWarning, match="Cell Name"), pytest.raises(ReaderFormatError, match=r"obs.*Cell_Name"):
        _read(path)


def test_categorical_features_and_namespaces(tmp_path: Path, recwarn: pytest.WarningsRecorder) -> None:
    path = tmp_path / "features.h5ad"
    table = ad.AnnData(np.ones((2, 3)), obs=pd.DataFrame(index=["7", "2"]))
    table.var.index = pd.CategoricalIndex(["g", "h", "g"], name="target")
    table.var["group ID"] = [1, 2, 3]
    table.var["gene class"] = pd.Categorical(["a", "b", "a"])
    table.uns["gene class_colors"] = ["red", "blue"]
    table.varm["annotation"] = pd.DataFrame({"score": [1, 2, 3]}, index=table.var_names)
    table.varm["array"] = np.array([[2], [3], [1]])
    table.uns["run ID"] = {"note key": 7}
    table.uns["SpatialData_Attrs"] = "extra"
    table.write_h5ad(path)
    recwarn.clear()
    result = _read(path)
    assert not any("Variable names are not unique" in str(w.message) for w in recwarn)
    assert result.var_names.tolist() == ["g", "h", "g-1"]
    assert result.var_names.name == "target"
    assert result.var["group_ID"].tolist() == [1, 2, 3]
    assert result.var["gene_class"].cat.categories.tolist() == ["a", "b"]
    np.testing.assert_array_equal(result.uns["gene_class_colors"], ["red", "blue"])
    frame = result.varm["annotation"]
    assert isinstance(frame, pd.DataFrame)
    assert frame.index.equals(result.var_names)
    assert frame["score"].tolist() == [1, 2, 3]
    np.testing.assert_array_equal(result.varm["array"], [[2], [3], [1]])
    assert result.uns["run_ID"] == {"note key": 7}
    assert result.uns["SpatialData_Attrs_1"] == "extra"
    with pytest.warns(UserWarning, match="Variable names are not unique"):
        assert ad.read_h5ad(path).var_names.tolist() == ["g", "h", "g"]


def test_sparse_expression_stays_sparse(tmp_path: Path, mocker: MockerFixture) -> None:
    path = tmp_path / "sparse.h5ad"
    rows = np.arange(1000)
    expression = sparse.coo_array((np.ones(1000, dtype=np.float32), (rows, rows)), shape=(1000, 20000)).tocsr()
    ad.AnnData(expression, obs=pd.DataFrame(index=[str(value) for value in range(1, 1001)])).write_h5ad(path)
    for storage in (sparse.csr_array, sparse.csr_matrix):
        mocker.patch.object(storage, "toarray", side_effect=AssertionError("expression densified"))
    counts = _read(path).X
    assert isinstance(counts, sparse.csr_array)
    assert counts.shape == (1000, 20000)
    np.testing.assert_array_equal(counts.indices, rows)
    np.testing.assert_array_equal(counts.data, np.ones(1000, dtype=np.float32))


@pytest.mark.parametrize("slot", ["X", "counts"])
def test_nonfinite_expression(tmp_path: Path, slot: str) -> None:
    path = tmp_path / "nonfinite.h5ad"
    source = ad.AnnData(np.ones((1, 1)), obs=pd.DataFrame(index=["7"]))
    if slot == "counts":
        source.layers["counts"] = np.array([[np.inf]])
    else:
        source.X = np.array([[np.nan]])
    source.write_h5ad(path)
    with pytest.raises(ValueError, match="finite"):
        _read(path)
