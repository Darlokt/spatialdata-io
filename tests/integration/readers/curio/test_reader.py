"""Public Seeker workflows, staged commands and persistence of native and physical positions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from anndata.tests.helpers import assert_equal
from scipy import sparse
from spatialdata import SpatialData
from spatialdata.models import get_table_keys
from spatialdata.transformations import Scale, get_transformation

from spatialdata_io import __version__, curio
from spatialdata_io._cli import cli
from spatialdata_io.readers._utils.errors import ReaderFormatError
from tests._assertions import numeric_array
from tests.integration._coordinates import check_mapping
from tests.integration.readers.curio._fixtures import write_curio, write_r_reports

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from click.testing import CliRunner

    from tests.integration._docstrings import RunDocstring


def _check_positions(table: ad.AnnData) -> None:
    assert set(table.obsm) == {"spatial_pixels", "spatial", "X_pca"}
    np.testing.assert_array_equal(table.obsm["spatial_pixels"], [[-9253.7, 14319.3], [-10400, 1860], [20, -2]])
    physical = numeric_array(table.obsm["spatial"])
    assert physical.dtype == np.float64
    np.testing.assert_allclose(
        physical, [[-5987.1439, 9264.5871], [-6728.8, 1203.42], [12.94, -1.294]], rtol=0, atol=2e-12
    )
    positions = table.uns["spatialdata_io_positions"]
    assert positions["schema_version"] == 1
    coords = positions["coordinates"]
    assert set(coords) == {"spatial", "spatial_pixels"}
    for description in coords.values():
        assert list(description["axes"]) == ["x", "y"]
        assert description["position"] == "source bead reference position"
    assert coords["spatial"]["frame"] == "global"
    assert coords["spatial"]["units"] == "micrometer"
    assert "0.647" in coords["spatial"]["calibration"]["global"]
    assert coords["spatial_pixels"]["units"] == "pixel"
    assert coords["spatial_pixels"]["frame"] == "seeker_pixels"


def _check_table(table: ad.AnnData, *, analysis: bool) -> None:
    assert table.obs_names.name == "bead_id"
    assert table.obs_names.tolist() == table.obs["bead_id"].tolist() == ["002", "NA", "001"]
    assert table.obs["region"].tolist() == ["spot_circles"] * 3
    assert isinstance(table.obs["region"].dtype, pd.CategoricalDtype)
    assert get_table_keys(table) == ("spot_circles", "region", "bead_id")
    assert table.obs["seurat_clusters"].tolist() == ["2", "0007", "2"]
    assert table.obs["quality"].tolist() == [3, 2, 1]
    assert table.var_names.tolist() == ["b", "a", "c", "d"]
    assert table.var["name"].tolist() == ["a", "c", "d", "b"]
    assert table.uns["QC"] == {"note": "from H5AD"}
    assert isinstance(table.X, (sparse.csr_array, sparse.csr_matrix))
    assert table.X.shape == (3, 4)
    assert table.X.has_canonical_format
    assert table.X.dtype == np.dtype(np.int32)
    np.testing.assert_array_equal(table.X.data, [1, 2, 3, 4, 5])
    np.testing.assert_array_equal(table.X.indices, [0, 2, 1, 0, 3])
    np.testing.assert_array_equal(table.X.indptr, [0, 2, 3, 5])
    _check_positions(table)

    if not analysis:
        assert "cluster" not in table.obs
        assert list(table.var.columns) == ["name"]
        assert set(table.uns) == {"QC", "spatialdata_io_positions", "spatialdata_attrs"}
        return
    assert table.obs["cluster"].tolist() == ["10", "2", "0007"]
    assert table.obs["cluster"].cat.categories.tolist() == ["10", "2", "0007"]
    assert list(table.var.columns[-2:]) == ["MoransI_observed", "MoransI_p.value"]
    assert table.var["MoransI_observed"].dtype == table.var["MoransI_p.value"].dtype == np.float64
    np.testing.assert_array_equal(table.var["MoransI_observed"], [0.4, np.nan, 0.8, np.nan])
    np.testing.assert_array_equal(table.var["MoransI_p.value"], [0.05, np.nan, 0.01, np.nan])
    metrics = table.uns["curio_metrics"]
    assert list(metrics.columns) == ["Metric", "Value", "Category"]
    assert list(metrics.itertuples(index=False, name=None)) == [
        ("median reads/UMI", "007", "QC"),
        ("Reads, total", "", "Run Metrics"),
    ]
    report = table.uns["curio_cluster_features"]
    for frame in (metrics, report):
        assert all(isinstance(dtype, pd.StringDtype) for dtype in frame.dtypes)
    assert list(report.columns) == ["gene", "cluster", "note"]
    assert report["gene"].tolist() == ["other"] * 3
    assert report["cluster"].tolist() == ["9", "9", "10"]
    assert report["note"].iloc[:2].tolist() == ["NA", "NA"]
    assert pd.isna(report["note"].iloc[2])


def _check_result(result: SpatialData, *, analysis: bool) -> None:
    assert list(result.shapes) == ["spot_circles"]
    assert list(result.tables) == ["table"]
    assert not result.images
    assert not result.labels
    assert not result.points
    table = result.tables["table"]
    _check_table(table, analysis=analysis)
    assert result.coordinate_systems == ["global"]
    circles = result.shapes["spot_circles"]
    assert circles.index.equals(table.obs_names)
    xy = np.column_stack((circles.geometry.x, circles.geometry.y))
    np.testing.assert_array_equal(xy, table.obsm["spatial_pixels"])
    transform = get_transformation(circles, "global")
    assert isinstance(transform, Scale)
    check_mapping(transform, xy, numeric_array(table.obsm["spatial"]))
    np.testing.assert_allclose(circles["radius"] * 0.647, [5.0] * 3)
    assert result.attrs == {
        "spatialdata_io": {"reader": "curio", "package_version": __version__, "dataset": {"sample_id": "sample"}},
    }


def test_primary_only(tmp_path: Path) -> None:
    write_curio(tmp_path)
    (tmp_path / "sample_Metrics.csv").write_bytes(b"\xff")
    table = curio(tmp_path).tables["table"]
    assert isinstance(table.X, sparse.csr_array)
    assert not isinstance(table.X, sparse.spmatrix)
    _check_table(table, analysis=False)
    assert "X_spatial" in ad.read_h5ad(tmp_path / "sample_anndata.h5ad").obsm


@pytest.mark.parametrize("storage", ["h5ad", "anndata_zarr", "spatialdata_zarr"])
def test_named_index_and_reports_persist(tmp_path: Path, storage: str) -> None:
    write_curio(tmp_path, analysis=True)
    path = tmp_path / "sample_anndata.h5ad"
    original = ad.read_h5ad(path)
    original.obs["nullable"] = pd.array([1, None, 3], dtype="Int16")
    original.var["large"] = np.array([2**53 + 1, 0, 1, 2], dtype=np.int64)
    original.varm["embedding"] = np.arange(8).reshape(4, 2)
    original.obsp["graph"] = sparse.eye_array(3, format="csr")
    original.varp["graph"] = sparse.eye_array(4, format="csc")
    original.layers["sparse"] = sparse.eye_array(3, 4, format="csc")
    original.write_h5ad(path)
    original = ad.read_h5ad(path)
    result = curio(tmp_path, analysis=True)
    table = result.tables["table"]
    assert isinstance(table.X, sparse.csr_array)
    _check_result(result, analysis=True)
    target = tmp_path / storage
    if storage == "spatialdata_zarr":
        result.write(target)
        opened = SpatialData.read(target)
        _check_result(opened, analysis=True)
        restored = opened.tables["table"]
    else:
        if storage == "h5ad":
            table.write_h5ad(target)
            restored = ad.read_h5ad(target)
        else:
            table.write_zarr(target)
            restored = ad.read_zarr(target)
        _check_table(restored, analysis=True)
    for actual in (table, restored):
        assert_equal(actual.raw, original.raw, exact=True)
        for slot in ("layers", "obsp", "varp", "varm"):
            assert_equal(getattr(actual, slot), getattr(original, slot), exact=True)
        assert_equal(actual.obsm["X_pca"], original.obsm["X_pca"], exact=True)
        assert isinstance(actual.obs, pd.DataFrame)
        assert isinstance(original.obs, pd.DataFrame)
        assert isinstance(actual.var, pd.DataFrame)
        assert isinstance(original.var, pd.DataFrame)
        pd.testing.assert_series_equal(actual.obs["nullable"], original.obs["nullable"])
        pd.testing.assert_series_equal(actual.var["large"], original.var["large"], check_exact=True)
    assert_equal(ad.read_h5ad(path), original, exact=True)


def test_cluster_palette_only_conflicts_with_selected_analysis(tmp_path: Path) -> None:
    write_curio(tmp_path, analysis=True)
    path = tmp_path / "sample_anndata.h5ad"
    table = ad.read_h5ad(path)
    table.uns["cluster_colors"] = ["red", "blue"]
    table.write_h5ad(path)
    assert "cluster" not in curio(tmp_path).tables["table"].obs
    with pytest.raises(ReaderFormatError, match="cluster_colors") as caught:
        curio(tmp_path, analysis=True)
    assert any(str(path) in note for note in caught.value.__notes__)


def test_imported_palette_cannot_change_owners(tmp_path: Path) -> None:
    write_curio(tmp_path)
    path = tmp_path / "sample_anndata.h5ad"
    table = ad.read_h5ad(path)
    table.obs["cell type"] = pd.Categorical(["B", "T", "B"])
    table.obs["cell_type"] = pd.Categorical(["a", "b", "b"])
    table.uns["cell type_colors"] = ["red", "blue"]
    table.write_h5ad(path)
    with pytest.warns(UserWarning, match="cell type"), pytest.raises(ReaderFormatError, match="cell_type_colors"):
        curio(tmp_path)


def test_annotation_names_stable_across_modes(tmp_path: Path) -> None:
    write_curio(tmp_path, analysis=True)
    path = tmp_path / "sample_anndata.h5ad"
    source = ad.read_h5ad(path)
    source.obs["my note"] = pd.Categorical(["x", "y", "z"])
    source.uns["my note_colors"] = ["red", "blue", "green"]
    source.var["Moran score"] = [9, 8, 7, 6]
    source.uns["my key"] = {"nested key": "kept"}
    source.write_h5ad(path)
    (tmp_path / "sample_variable_features_spatial_moransi.txt").write_text(
        "id\tMORAN_SCORE\tcustom field\nc\t1\t2\n", encoding="utf-8"
    )
    with pytest.warns(UserWarning, match="curio:") as warnings:
        default = curio(tmp_path).tables["table"]
    assert any("Moran_score" in str(w.message) for w in warnings)
    with pytest.warns(UserWarning, match="curio:") as warnings:
        result = curio(tmp_path, analysis=True)
    assert any("MORAN_SCORE_1" in str(w.message) for w in warnings)
    result.write(tmp_path / "out.zarr")
    restored = SpatialData.read(tmp_path / "out.zarr").tables["table"]
    assert restored.obs["my_note"].tolist() == ["x", "y", "z"]
    np.testing.assert_array_equal(restored.uns["my_note_colors"], ["red", "blue", "green"])
    assert restored.uns["my_key"] == {"nested key": "kept"}
    assert restored.var["Moran_score"].tolist() == default.var["Moran_score"].tolist() == [9, 8, 7, 6]
    np.testing.assert_array_equal(restored.var["MORAN_SCORE_1"], [np.nan, np.nan, 1, np.nan])
    np.testing.assert_array_equal(restored.var["custom_field"], [np.nan, np.nan, 2, np.nan])


@pytest.mark.cli
def test_staged_cli_matches_python(
    tmp_path: Path, runner: CliRunner, monkeypatch: pytest.MonkeyPatch, link_outside_root: Callable[[Path], Path]
) -> None:
    source = tmp_path / "sample"
    source.mkdir()
    write_curio(source, analysis=True)
    monkeypatch.chdir(tmp_path)
    for analysis in (False, True):
        output = "analysis.zarr" if analysis else "default.zarr"
        args = ["curio", "--input", "sample", "--output", output]
        if analysis:
            args.append("--analysis")
        run = runner.invoke(cli, args)
        assert run.exit_code == 0, run.exception
        restored = SpatialData.read(tmp_path / output)
        _check_result(restored, analysis=analysis)
        expected = curio("sample", analysis=analysis)
        _check_result(expected, analysis=analysis)
        assert_equal(restored.tables["table"].var, expected.tables["table"].var)

    link_outside_root(source / "sample_anndata.h5ad")
    args = ["curio", "-i", "sample", "-o", "linked.zarr", "--analysis"]
    rejected = runner.invoke(cli, args)
    assert rejected.exit_code != 0
    assert isinstance(rejected.exception, ReaderFormatError)
    assert not (tmp_path / "linked.zarr").exists()
    staged = runner.invoke(cli, [*args, "--path-policy", "relaxed"])
    assert staged.exit_code == 0, staged.exception
    source.rename(tmp_path / "moved")
    _check_result(SpatialData.read(tmp_path / "linked.zarr"), analysis=True)


@pytest.mark.cli
def test_missing_analysis_fails_before_write(tmp_path: Path, runner: CliRunner) -> None:
    write_curio(tmp_path, analysis=True)
    missing = tmp_path / "sample_variable_features_clusters.txt"
    missing.unlink()
    target = tmp_path / "out.zarr"
    result = runner.invoke(cli, ["curio", "-i", str(tmp_path), "-o", str(target), "--analysis"])
    assert result.exit_code != 0
    assert isinstance(result.exception, FileNotFoundError)
    assert result.exception.filename == str(missing)
    assert not target.exists()


def test_docstring_curio(tmp_path: Path, run_docstring: RunDocstring) -> None:
    sample = tmp_path / "sample"
    sample.mkdir()
    write_curio(sample, analysis=True)
    run_docstring(curio)


def test_r_report_row_names_and_logical_values(tmp_path: Path) -> None:
    write_r_reports(tmp_path)
    result = curio(tmp_path, analysis=True)
    store = tmp_path / "seeker.zarr"
    result.write(store)
    for data in (result, SpatialData.read(store)):
        table = data.tables["table"]
        assert table.obs["cluster"].tolist() == ["1", "0", "1"]
        assert table.uns["curio_metrics"].to_dict("records") == [
            {"Metric": "Total_raw_fastq_readpairs", "Value": "007", "Category": "read_quality"}
        ]
        features = table.uns["curio_cluster_features"]
        assert features.index.tolist() == ["b", "b.1"]
        assert features["gene"].tolist() == ["b", "b"]
        assert features["cluster"].tolist() == ["0", "1"]
        assert table.var_names.tolist() == ["b", "a", "c", "d"]
        np.testing.assert_array_equal(table.var["MoransI_observed"], [0.4, np.nan, 0.8, np.nan])
        np.testing.assert_array_equal(table.var["moransi.spatially.variable.rank"], [2, np.nan, 1, np.nan])
        flag = table.var["moransi.spatially.variable"]
        assert flag.dtype == pd.BooleanDtype()
        assert flag.tolist() == [False, pd.NA, True, pd.NA]
