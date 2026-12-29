"""Analysis decoding, alignment, owned expression and final target membership."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from anndata._io.specs.registry import IORegistryError
from scipy import sparse

from spatialdata_io import curio
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.curio import _tables
from spatialdata_io.readers.curio._geometry import make_circles
from spatialdata_io.readers.curio._layout import discover_layout
from spatialdata_io.readers.curio._tables import (
    _add_moran,
    _cluster_labels,
    _read_cluster_features,
    _read_metrics,
    build_beads,
)
from tests.integration.readers.curio._fixtures import write_curio

if TYPE_CHECKING:
    from pytest_mock import MockerFixture


class TestReports:
    def test_metrics_validate_all_fields_then_project(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "metrics.csv")
        path.write_bytes(
            b'\xef\xbb\xbfMetric,Description,Category,Value\r\n\r\n"reads, total","a\nb",QC,007\r\n'
            b"zarr.json,unused,QC,NA\r\n"
        )
        frame, _ = _read_metrics(path)
        pd.testing.assert_frame_equal(
            frame,
            pd.DataFrame(
                {"Metric": ["reads, total", "zarr.json"], "Value": ["007", "NA"], "Category": ["QC", "QC"]},
                dtype=pd.StringDtype(storage="pyarrow"),
            ),
        )

    @pytest.mark.parametrize("field", [b"bad\x00tail", b"bad\xff"])
    def test_invalid_unused_metric_field(self, tmp_path: Path, field: bytes) -> None:
        path = ArtifactFile(tmp_path / "metrics.csv")
        path.write_bytes(b"Metric,Value,Category,Other\nReads,007,QC," + field + b"\n")
        with pytest.raises(ReaderFormatError) as error:
            _read_metrics(path)
        assert any(str(path) in note for note in error.value.__notes__)

    @pytest.mark.parametrize("records", ["", ",1,QC\n", "Reads,2,\n", "Reads,1,QC\nReads,2,QC\n"])
    def test_metric_keys(self, tmp_path: Path, records: str) -> None:
        path = ArtifactFile(tmp_path / "metrics.csv")
        path.write_text(f"Metric,Value,Category\n{records}", encoding="utf-8")
        with pytest.raises(ReaderFormatError, match="metric keys"):
            _read_metrics(path)

    @pytest.mark.parametrize("data", [b"", b"gene\tgene\n", b"gene\tx\na\n", b"gene\nx\x00y\n", b"gene\n\xff\n"])
    def test_invalid_report_closes_with_context(self, tmp_path: Path, data: bytes, mocker: MockerFixture) -> None:
        path = ArtifactFile(tmp_path / "features.txt")
        path.write_bytes(data)
        opened = mocker.spy(Path, "open")
        with pytest.raises(ReaderFormatError) as error:
            _read_cluster_features(path)
        assert any(str(path) in note for note in error.value.__notes__)
        assert opened.spy_return_list
        assert all(stream.closed for stream in opened.spy_return_list)

    def test_report_read_failure(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = ArtifactFile(tmp_path / "assignments")
        path.write_text("a\t1\n", encoding="utf-8")
        opened = mocker.spy(Path, "open")
        mocker.patch.object(_tables.pacsv, "read_csv", side_effect=OSError("interrupted"))
        with pytest.raises(OSError, match="interrupted") as error:
            _cluster_labels(pd.Index(["a"]), path)
        assert sum("cluster assignments" in note and str(path) in note for note in error.value.__notes__) == 1
        assert all(stream.closed for stream in opened.spy_return_list)

    @pytest.mark.parametrize("names", [("a", "a"), ("a", "")])
    def test_r_marker_row_names(self, tmp_path: Path, names: tuple[str, str]) -> None:
        path = ArtifactFile(tmp_path / "features.txt")
        path.write_text(f"gene\tcluster\n{names[0]}\ta\t1\n{names[1]}\ta\t2\n", encoding="utf-8")
        with pytest.raises(ReaderFormatError, match="row names"):
            _read_cluster_features(path, r_row_names=True)

    def test_extra_field_does_not_imply_r_row_names(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "features.txt")
        path.write_text("gene\tcluster\na\ta\t1\n", encoding="utf-8")
        with pytest.raises(ReaderFormatError, match="width"):
            _read_cluster_features(path)

    def test_header_only_defining_features(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "features.txt")
        path.write_text("description\tother\n", encoding="utf-8")
        frame = _read_cluster_features(path)
        assert frame.empty
        assert frame.columns.tolist() == ["description", "other"]


class TestAssignments:
    def test_literal_labels(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "assignments")
        path.write_text("\ufeff01\tNaN\n1\tTRUE\n00\tNaN\n", encoding="utf-8")
        labels = _cluster_labels(pd.Index(["1", "00", "01"]), path)
        assert labels.tolist() == ["TRUE", "NaN", "NaN"]
        assert labels.categories.tolist() == ["TRUE", "NaN"]

    @pytest.mark.parametrize(
        "rows",
        [
            "",
            "a\n",
            "a\t1\t2\n",
            "a\t\n",
            "\t1\n",
            "a\t1\na\t2\n",
            "a\t1\n",
            "a\t1\nc\t2\n",
            "a\t1\nb\t2\nc\t3\n",
            "a\x00x\t1\n",
        ],
    )
    def test_malformed_or_wrong_population(self, tmp_path: Path, rows: str) -> None:
        path = ArtifactFile(tmp_path / "assignments")
        path.write_text(rows, encoding="utf-8")
        with pytest.raises(ReaderFormatError, match="cluster assignments") as error:
            _cluster_labels(pd.Index(["a", "b"]), path)
        assert any(str(path) in note for note in error.value.__notes__)


class TestMoran:
    @pytest.mark.parametrize(
        "rows",
        [
            "foreign\t1\n",
            "\t1\n",
            "a\t0\na\t1\n",
            "a\tinf\n",
            "a\tNaN\n",
            "a\t\n",
            "a\tTRUE\n",
            "a\t0xff\n",
            "a\t1_0\n",
        ],
    )
    def test_invalid_supplied_statistics(self, tmp_path: Path, rows: str) -> None:
        path = ArtifactFile(tmp_path / "moran")
        path.write_text(f"id\tI\n{rows}", encoding="utf-8")
        var = pd.DataFrame(index=["a"])
        with pytest.raises(ReaderFormatError, match="Moran features"):
            _add_moran(var, var.columns, path)

    @pytest.mark.parametrize("row", ["0.3\tTRUE", "a\t0.3\t1", "a\t0.3\t", "a\t0.3\tFALSE\textra"])
    def test_r_row_width_and_logical_spellings(self, tmp_path: Path, row: str) -> None:
        path = ArtifactFile(tmp_path / "moran")
        path.write_text(f"MoransI_observed\tmoransi.spatially.variable\n{row}\n", encoding="utf-8")
        var = pd.DataFrame(index=["a"])
        with pytest.raises(ReaderFormatError, match="Moran features"):
            _add_moran(var, var.columns, path, r_row_names=True)
        assert var.columns.empty

    def test_bom_only_at_file_start(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "moran")
        path.write_text("\ufeffid\tI\n\ufeffa\t1\n", encoding="utf-8")
        var = pd.DataFrame(index=["a", "\ufeffa"])
        _add_moran(var, var.columns, path)
        assert pd.isna(var["I"].iloc[0])
        assert var["I"].iloc[1] == 1

    def test_header_only_and_precision(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "moran")
        var = pd.DataFrame(index=["b", "a"])
        path.write_text("gene\tI\n", encoding="utf-8")
        _add_moran(var, var.columns, path)
        assert var["I"].isna().all()
        path.write_text(
            "gene\trank\tprecision\na\t9007199254740993\t 0.10000000000000002 \nb\t-1e1\t1e-400\n", encoding="utf-8"
        )
        _add_moran(var, var.columns, path)
        assert var.dtypes.tolist() == [pd.ArrowDtype(pa.float64())] * 3
        assert var["precision"].tolist() == [0.0, 0.10000000000000002]
        assert var["rank"].tolist() == [-10.0, float(2**53)]

    @pytest.mark.parametrize("name", ["Moran score", "Moran_score", "feature_id"])
    def test_conflicts_before_and_after_name_repair(self, tmp_path: Path, name: str) -> None:
        var = pd.DataFrame({"Moran_score": [7]}, index=pd.Index(["a"], name="feature_id"))
        path = ArtifactFile(tmp_path / "moran")
        path.write_text(f"gene\t{name}\na\t0.4\n", encoding="utf-8")
        with pytest.raises(ReaderFormatError, match=name):
            _add_moran(var, pd.Index(["Moran score"]), path)
        assert var["Moran_score"].tolist() == [7]


class TestBuildBeads:
    @pytest.mark.parametrize(
        "field",
        [
            "region",
            "bead_id",
            "cluster",
            "spatialdata_io_positions",
            "spatialdata_attrs",
            "curio_metrics",
            "curio_cluster_features",
        ],
    )
    def test_selected_destination_conflict(self, tmp_path: Path, field: str) -> None:
        write_curio(tmp_path, analysis=True)
        path = tmp_path / "sample_anndata.h5ad"
        table = ad.read_h5ad(path)
        if field in {"region", "bead_id", "cluster"}:
            table.obs_names.name = None
            table.obs[field] = ["a", "b", "c"]
        else:
            table.uns[field] = "existing"
        table.write_h5ad(path)
        if field in {"cluster", "curio_metrics", "curio_cluster_features"}:
            primary = curio(tmp_path).tables["table"]
            assert field in primary.obs or field in primary.uns
        with pytest.raises(ReaderFormatError, match=field):
            curio(tmp_path, analysis=True)

    @pytest.mark.parametrize("name", ["cluster", "region", "my_note"])
    def test_observation_index_conflict(self, tmp_path: Path, name: str) -> None:
        write_curio(tmp_path, analysis=True)
        path = tmp_path / "sample_anndata.h5ad"
        table = ad.read_h5ad(path)
        table.obs_names.name = name
        if name == "my_note":
            table.obs["my note"] = [1, 2, 3]
        table.write_h5ad(path)
        warning = pytest.warns(UserWarning, match="my_note") if name == "my_note" else nullcontext()
        with warning, pytest.raises(ReaderFormatError, match=name):
            curio(tmp_path, analysis=True)

    @pytest.mark.parametrize("axis", ["obs", "var"])
    def test_missing_axis_cannot_generate_positional_ids(self, tmp_path: Path, axis: str) -> None:
        write_curio(tmp_path)
        path = tmp_path / "sample_anndata.h5ad"
        with h5py.File(path, "a") as source:
            del source[axis]
        with pytest.raises(ReaderFormatError, match=axis) as caught:
            curio(tmp_path)
        assert any(str(path) in note for note in caught.value.__notes__)

    @pytest.mark.parametrize("error", [KeyError, IORegistryError])
    def test_hdf5_failure_names_input_and_closes(
        self, tmp_path: Path, error: type[Exception], mocker: MockerFixture
    ) -> None:
        write_curio(tmp_path)
        path = tmp_path / "sample_anndata.h5ad"
        with h5py.File(path, "a") as source:
            if error is KeyError:
                del source["obs/bead_id"]
            else:
                source["X"].attrs["encoding-type"] = "unknown"
        opened = mocker.spy(h5py, "File")
        with pytest.raises(error) as caught:
            curio(tmp_path)
        assert not opened.spy_return.id.valid
        assert any("curio" in note and str(path) in note for note in caught.value.__notes__)

    def test_materialized_target_must_match(self, tmp_path: Path, mocker: MockerFixture) -> None:
        write_curio(tmp_path)
        layout = discover_layout(tmp_path, analysis=False, path_policy="strict")
        foreign = make_circles(np.ones((3, 2)), pd.Index(["002", "NA", "other"]))
        mocker.patch.object(_tables, "make_circles", return_value=foreign)
        with pytest.raises(ReaderFormatError, match="other"):
            build_beads(layout)

    def test_dense_expression_and_nonfinite_error(self, tmp_path: Path) -> None:
        path = tmp_path / "sample_anndata.h5ad"
        table = ad.AnnData(np.eye(2, dtype=np.float32))
        table.obsm["X_spatial"] = np.ones((2, 2))
        table.write_h5ad(path)
        counts = curio(tmp_path).tables["table"].X
        assert isinstance(counts, sparse.csr_array)
        assert counts.dtype == np.dtype(np.float32)
        np.testing.assert_array_equal(counts.data, [1, 1])
        table.X = np.array([[np.inf, 0], [1, 1]])
        table.write_h5ad(path)
        with pytest.raises(ValueError, match="finite") as error:
            curio(tmp_path)
        assert any(str(path) in note for note in error.value.__notes__)

    def test_sparse_expression_stays_sparse(self, tmp_path: Path, mocker: MockerFixture) -> None:
        counts = sparse.eye_array(20000, 30000, format="csr", dtype=np.int32)
        table = ad.AnnData(counts)
        table.obsm["X_spatial"] = np.zeros((counts.shape[0], 2))
        table.write_h5ad(tmp_path / "sample_anndata.h5ad")
        for cls in (sparse.csr_array, sparse.csr_matrix):
            mocker.patch.object(cls, "toarray", side_effect=AssertionError("densification"))
        result = curio(tmp_path).tables["table"].X
        assert isinstance(result, sparse.csr_array)
        assert result.nnz == 20000
