"""Read written Atera matrices with AnnData and the native ROI reader."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import pandas as pd
import pytest
import zarr
from anndata import AnnData
from anndata.io import read_elem
from scipy.sparse import csr_array, csr_matrix
from zarr.storage import ZipStore

from spatialdata_io import atera, write_atera_cell_feature_matrix
from spatialdata_io._cli import cli
from tests.integration._guides import run_guide
from tests.integration.readers.atera._fixtures import (
    COUNTS,
    DESCRIPTORS,
    FEATURE_IDS,
    MATRIX_CELL_IDS,
    TYPE_CATEGORIES,
    write_cells,
    write_manifest,
    write_matrices,
)

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import CliRunner
    from spatialdata import SpatialData

    from tests.integration._docstrings import RunDocstring

pytestmark = pytest.mark.atera


def _dataset(root: Path) -> SpatialData:
    write_matrices(root)
    write_manifest(root)
    return atera(root, elements=("table",), table_target=None, feature_types="all")


def test_docstring_write_atera_cell_feature_matrix(tmp_path: Path, run_docstring: RunDocstring) -> None:
    _dataset(tmp_path / "ROI")
    run_docstring(write_atera_cell_feature_matrix)


def test_guide_preserves_missing_review_labels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = _dataset(tmp_path / "source")
    obs = data.tables["table"].obs
    assert isinstance(obs, pd.DataFrame)
    obs["review_status"] = ["yes", "no", None]
    original = obs["review_status"].copy()
    monkeypatch.chdir(tmp_path)
    run_guide("writers/atera.md", {"data": data}, heading="Use an existing table")
    pd.testing.assert_series_equal(obs["review_status"], original)

    write_manifest(tmp_path)
    (tmp_path / "reviewed.zarr.zip").rename(tmp_path / "cell_feature_matrix.zarr.zip")
    restored = atera(tmp_path, elements=("table",), table_target=None, feature_types="all")
    result = restored.tables["table"].obs
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_series_equal(result["review_status"], original.astype("category"))


def test_native_roundtrip(tmp_path: Path) -> None:
    data = _dataset(tmp_path / "source")
    table = data.tables["table"]
    folder = tmp_path / "export"
    folder.mkdir()
    write_manifest(folder)
    for axis, filename, encoding in (
        ("cell", "cell_feature_matrix.zarr.zip", "csr_matrix"),
        ("feature", "csc_cell_feature_matrix.zarr.zip", "csc_matrix"),
    ):
        path = folder / filename
        assert write_atera_cell_feature_matrix(data, path, major_axis=axis) == path
        with ZipFile(path) as archive:
            assert len(set(archive.namelist())) == len(archive.namelist())
            attrs = json.loads(archive.read(".zattrs"))
            assert all(member.compress_type == ZIP_STORED for member in archive.infolist())
            assert attrs == {
                "encoding-type": "anndata",
                "encoding-version": "0.1.0",
                "version": {"major": 0, "minor": 1},
                "matrix_properties": {
                    "major_axis": axis,
                    "num_cells": 3,
                    "num_features": 4,
                    "feature_types": ["Gene Expression", "Negative Control Probe", "Unassigned Codeword"],
                },
                "obs": [
                    {"name": "barcode", "dtype": "string"},
                    {"name": "cell_id", "dtype": "integer"},
                    {"name": "centroid_column", "dtype": "float"},
                    {"name": "centroid_row", "dtype": "float"},
                    {
                        "name": "azimuth_broad",
                        "dtype": "categorical",
                        "ordered": True,
                        "categories": ["type B", "type A"],
                    },
                    {"name": "filtered", "dtype": "boolean"},
                ],
                "var": [
                    {"name": "feature_id", "dtype": "string"},
                    {"name": "feature_name", "dtype": "string"},
                    {
                        "name": "feature_type",
                        "dtype": "categorical",
                        "ordered": True,
                        "categories": list(TYPE_CATEGORIES),
                    },
                    {"name": "de_azimuth_type_A_logfc", "dtype": "float"},
                ],
                "obsm": [{"name": "X_pca", "length": 2}],
                "varm": [{"name": "loadings", "length": 1}],
                "downsampled_obsm": None,
                **DESCRIPTORS,
            }
            assert json.loads(archive.read("X/.zattrs"))["encoding-type"] == encoding
        with ZipStore(path, mode="r") as store:
            group = zarr.open_group(store, mode="r")
            var, obs = read_elem(group["var"]), read_elem(group["obs"])
            assert isinstance(var, pd.DataFrame)
            assert isinstance(obs, pd.DataFrame)
            assert var.index.tolist() == list(FEATURE_IDS)
            assert obs["cell_id"].tolist() == list(MATRIX_CELL_IDS)
            expected = csr_array(np.array(COUNTS))
            stored = expected if axis == "cell" else expected.tocsc()
            for column, dtype in (("data", np.int32), ("indices", np.int64), ("indptr", np.int64)):
                node = group[f"X/{column}"]
                assert isinstance(node, zarr.Array)
                assert node.dtype == dtype
                np.testing.assert_array_equal(node[:], getattr(stored, column))
    result = atera(folder, elements=("table",), table_target=None, feature_types="all").tables["table"]
    assert isinstance(result.X, csr_array)
    expected = csr_array(np.array(COUNTS))
    np.testing.assert_array_equal(result.X.data, expected.data)
    np.testing.assert_array_equal(result.X.indices, expected.indices)
    np.testing.assert_array_equal(result.X.indptr, expected.indptr)
    assert isinstance(table.obs, pd.DataFrame)
    assert isinstance(result.obs, pd.DataFrame)
    assert isinstance(table.var, pd.DataFrame)
    assert isinstance(result.var, pd.DataFrame)
    pd.testing.assert_frame_equal(result.obs, table.obs)
    pd.testing.assert_frame_equal(result.var, table.var)
    assert {key: json.loads(val) for key, val in result.uns["atera"].items()} == DESCRIPTORS
    assert list(result.uns["azimuth_broad_colors"]) == ["#125678ff", "#fe762100"]
    np.testing.assert_array_equal(result.obsm["X_pca"], table.obsm["X_pca"])
    np.testing.assert_array_equal(result.varm["loadings"], table.varm["loadings"])
    subset = atera(folder, elements=("table",), table_target=None, feature_ids=("ENSG_B",)).tables["table"]
    assert isinstance(subset.X, csr_array)
    np.testing.assert_array_equal(subset.X.data, [13, 19])


def test_linked_table_preserves_input(tmp_path: Path) -> None:
    write_manifest(tmp_path)
    write_matrices(tmp_path)
    write_cells(tmp_path / "cells.zarr.zip")
    source = atera(tmp_path, elements=("table", "cell_labels"), feature_types="all")
    table = source.tables["table"]
    assert isinstance(table.obs, pd.DataFrame)
    original = table.obs.copy()
    table.X = np.array(COUNTS, dtype=np.float32)
    path = write_atera_cell_feature_matrix(table, tmp_path / "out.zip")
    pd.testing.assert_frame_equal(original, table.obs)
    with ZipStore(path, mode="r") as store:
        result = read_elem(zarr.open_group(store, mode="r"))
        assert isinstance(result, AnnData)
        assert "region" not in result.obs
        assert "label_id" not in result.obs
        assert "spatial" not in result.obsm
        assert isinstance(result.X, (csr_array, csr_matrix))
        np.testing.assert_array_equal(result.X.data, [11, 3, 1, 5, 13, 17, 19, 7])
    with pytest.raises(FileExistsError):
        write_atera_cell_feature_matrix(table, path)


@pytest.mark.cli
def test_write_layer_from_store(tmp_path: Path, runner: CliRunner) -> None:
    data = _dataset(tmp_path / "ROI")
    source = tmp_path / "input.zarr"
    table = data.tables["table"]
    assert isinstance(table.X, csr_array)
    table.layers["counts"] = table.X.copy()
    table.X = table.X * 0.25
    data.write(source)
    result = runner.invoke(
        cli,
        [
            "write-atera-cell-feature-matrix",
            "-i",
            str(source),
            "-o",
            str(tmp_path / "out.zip"),
            "--x-layer",
            "counts",
            "--major-axis",
            "feature",
        ],
    )
    assert result.exit_code == 0, result.exception
    with ZipFile(tmp_path / "out.zip") as archive:
        assert json.loads(archive.read("X/.zattrs"))["encoding-type"] == "csc_matrix"
    with ZipStore(tmp_path / "out.zip", mode="r") as store:
        counts = read_elem(zarr.open_group(store, mode="r")["X/data"])
        np.testing.assert_array_equal(counts, [11, 17, 3, 5, 13, 19, 1, 7])
