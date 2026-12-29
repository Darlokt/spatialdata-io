"""Exact clustering identities survive complete SpatialData assembly."""

from __future__ import annotations

from typing import TYPE_CHECKING

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from anndata._io.specs.registry import IORegistryError
from anndata.tests.helpers import assert_equal
from scipy import sparse
from spatialdata import read_zarr
from spatialdata.models import get_table_keys

from spatialdata_io import stereoseq
from spatialdata_io.readers._utils.errors import ReaderFormatError
from tests._assertions import require_csr
from tests.integration.readers.stereoseq._fixtures import write_analysis, write_dataset

if TYPE_CHECKING:
    from pathlib import Path


def test_analysis_decode_error_names_input(tmp_path: Path) -> None:
    path = write_analysis(tmp_path / "sample.cellbin_0.5.h5ad")
    with h5py.File(path, "a") as source:
        source["X"].attrs["encoding-type"] = "unknown"
    with pytest.raises(IORegistryError) as caught:
        stereoseq(tmp_path, elements=("analyses",), analysis_files=(path,))
    assert any("stereoseq" in note and str(path) in note for note in caught.value.__notes__)


def test_generated_region_cannot_claim_imported_palette(tmp_path: Path) -> None:
    path = write_analysis(tmp_path / "sample.cellbin_0.5.h5ad")
    table = ad.read_h5ad(path)
    table.uns["region_colors"] = ["red"]
    table.write_h5ad(path)
    with pytest.raises(ReaderFormatError, match="region_colors") as caught:
        stereoseq(tmp_path, elements=("analyses",), analysis_files=(path,))
    assert any(str(path) in note for note in caught.value.__notes__)


def test_analysis_palette_cannot_change_owners(tmp_path: Path) -> None:
    path = write_analysis(tmp_path / "sample.cellbin_0.5.h5ad")
    table = ad.read_h5ad(path)
    table.obs["cell type"] = pd.Categorical(["B", "T"])
    table.obs["cell_type"] = pd.Categorical(["b", "a"])
    table.uns["cell type_colors"] = ["red", "blue"]
    table.write_h5ad(path)
    with pytest.warns(UserWarning, match="cell type"), pytest.raises(ReaderFormatError, match="cell_type_colors"):
        stereoseq(tmp_path, elements=("analyses",), analysis_files=(path,))


class TestStereoseqAnalysisResolution:
    """Filename resolution spellings name valid public elements."""

    @pytest.mark.parametrize(
        ("resolution", "suffix"),
        [
            ("10.0", "10_0"),
            ("1E+70", "1e70"),
            ("1e-80", "1e-80"),
            ("0.123456789012345678901234567890123", "0_123456789012345678901234567890123"),
        ],
    )
    def test_resolution_names_compose_in_public_spatialdata(self, tmp_path: Path, resolution: str, suffix: str) -> None:
        path = write_analysis(tmp_path / f"sample.cellbin_{resolution}.h5ad")
        result = stereoseq(tmp_path, elements=("analyses",), analysis_files=(path,))
        assert set(result.tables) == {f"cell_analysis_r{suffix}_table"}
        assert set(result.points) == {f"cell_analysis_r{suffix}_points"}
        table = next(iter(result.tables.values()))
        assert table.obs_names.tolist() == [str((10 << 32) | 20), str((30 << 32) | 40)]
        assert isinstance(table.X, sparse.sparray)

    def test_independent_analyses_require_distinct_keys_and_a_common_pitch(self, tmp_path: Path) -> None:
        first = write_analysis(tmp_path / "sample.cellbin_1E+3.h5ad")
        second = write_analysis(tmp_path / "sample.cellbin_1e3.h5ad")
        with pytest.raises(ReaderFormatError, match="duplicate analysis") as caught:
            stereoseq(tmp_path, elements=("analyses",), analysis_files=(first, second))
        assert first.name in str(caught.value)
        assert any(second.name in note for note in caught.value.__notes__)
        second = second.rename(tmp_path / "sample.cellbin_0.50.h5ad")
        table = ad.read_h5ad(second)
        table.uns["resolution"] = 715
        table.write_h5ad(second)
        with pytest.raises(ReaderFormatError, match="pitch"):
            stereoseq(tmp_path, elements=("analyses",), analysis_files=(first, second))

    @pytest.mark.parametrize("storage", ["h5ad", "zarr"])
    def test_inherited_analysis_slots(self, tmp_path: Path, storage: str) -> None:
        path = write_analysis(tmp_path / "sample.cellbin_0.5.h5ad")
        source = ad.read_h5ad(path)
        source.raw = ad.AnnData(
            sparse.csr_matrix([[1, 0, 2], [0, 3, 4]]),
            obs=pd.DataFrame(index=source.obs_names),
            var=pd.DataFrame({"source": ["z", "a", "b"]}, index=["raw-z", "raw-a", "raw-b"]),
        )
        source.layers["counts"] = sparse.csc_matrix([[1, 2], [3, 4]])
        source.layers["log1p"] = np.array([[0.25, -1.0], [2.5, 0.0]])
        source.layers["exon"] = sparse.csc_matrix([[0, 2], [1, 0]])
        source.layers["metadata"] = np.array([[1, 2], [3, 4]], dtype=np.int16)
        source.layers["sparse_metadata"] = sparse.csc_matrix([[5, 6], [7, 8]])
        source.varm["inherited"] = np.array([[10], [20]], dtype=np.int16)
        source.obsp["inherited"] = sparse.csr_matrix([[0, 1], [2, 0]])
        source.varp["inherited"] = sparse.csr_matrix([[0, 3], [4, 0]])
        source.uns["inherited"] = {"nested": {"note": "retained"}}
        source.write_h5ad(path)
        result = stereoseq(tmp_path, elements=("analyses",), analysis_files=(path,))
        table = next(iter(result.tables.values()))
        destination = tmp_path / f"inherited.{storage}"
        if storage == "h5ad":
            table.write_h5ad(destination)
            restored = ad.read_h5ad(destination)
        else:
            result.write(destination)
            restored = next(iter(read_zarr(destination).tables.values()))

        assert isinstance(table.X, sparse.csr_array)
        assert all(isinstance(table.layers[name], sparse.csr_array) for name in ("counts", "log1p", "exon"))
        assert isinstance(table.layers["sparse_metadata"], sparse.csc_matrix)
        for actual in (table, restored):
            assert actual.obs_names.equals(source.obs_names)
            assert actual.var_names.equals(source.var_names)
            assert_equal(actual.raw, source.raw, exact=True)
            for name in ("counts", "log1p", "exon", "metadata", "sparse_metadata"):
                assert_equal(actual.layers[name], source.layers[name], exact=True)
            np.testing.assert_array_equal(actual.obsm["spatial_grid"], source.obsm["spatial"])
            np.testing.assert_array_equal(actual.obsm["X_pca"], source.obsm["X_pca"])
            np.testing.assert_array_equal(actual.varm["inherited"], source.varm["inherited"])
            for name in ("obsp", "varp"):
                assert_equal(getattr(actual, name)["inherited"], getattr(source, name)["inherited"], exact=True)
            assert actual.uns["inherited"] == source.uns["inherited"]
            assert get_table_keys(actual) == get_table_keys(table)

    @pytest.mark.parametrize(("location", "value"), [("dense", np.nan), ("sparse", np.inf), ("counts", -np.inf)])
    def test_nonfinite_expression_fails_at_final_normalization(
        self, tmp_path: Path, value: float, location: str
    ) -> None:
        path = write_analysis(tmp_path / "sample.cellbin_0.5.h5ad")
        table = ad.read_h5ad(path)
        values = np.array([[1.0, value], [2.0, 3.0]])
        if location == "counts":
            table.layers["counts"] = values
        else:
            table.X = values if location == "dense" else sparse.csr_matrix(values)
        table.write_h5ad(path)
        with pytest.raises(ValueError, match="finite values") as caught:
            stereoseq(tmp_path, elements=("analyses",), analysis_files=(path,))
        assert any(str(path) in note and "stereoseq" in note for note in caught.value.__notes__)


class TestStereoseqAnalysisExpression:
    """Imported duplicates retain exact values and the declared numerical dtype."""

    def test_one_warning_per_imported_file_naming_its_slots(self, tmp_path: Path) -> None:
        paths = [write_analysis(tmp_path / f"sample.cellbin_{resolution}.h5ad") for resolution in ("0.6", "0.5")]
        for path in paths:
            source = ad.read_h5ad(path)
            expression = sparse.csr_array(
                (np.array([100, 100, 22], dtype=np.int8), np.array([0, 0, 1]), np.array([0, 2, 3])), shape=(2, 2)
            )
            source.X = expression
            source.layers["counts"] = expression.copy()
            source.write_h5ad(path)
        with pytest.warns(UserWarning, match="combined") as reported:
            result = stereoseq(tmp_path, elements=("analyses",), analysis_files=tuple(paths))
        messages = [str(warning.message) for warning in reported]
        assert len(messages) == len(paths)
        for path in paths:
            assert any(path.name in message and "X" in message and "counts" in message for message in messages)
        assert {warning.filename for warning in reported} == {__file__}
        assert list(result.tables) == ["cell_analysis_r0_5_table", "cell_analysis_r0_6_table"]
        for table in result.tables.values():
            assert isinstance(table.X, sparse.csr_array)
            assert table.X.dtype == require_csr(table.layers["counts"]).dtype == np.dtype(np.float32)
            assert int(table.X[0, 0]) == 200

    def test_expected_square_record_sums_do_not_warn(self, tmp_path: Path, recwarn: pytest.WarningsRecorder) -> None:
        fixture = write_dataset(tmp_path, products=("square",))
        result = stereoseq(fixture.root, elements=("bins",), bin_sizes=(1,))
        table = result.tables["bin_1_table"]
        assert isinstance(table.X, sparse.csr_array)
        assert int(table.X[0, 0]) == 6
        assert not any("combined" in str(item.message) for item in recwarn)

    @pytest.mark.parametrize(
        ("storage", "slot", "dtype", "values"),
        [("csr", "X", "uint8", [200, 100]), ("csc", "counts", "int8", [-100, -100])],
    )
    def test_narrow_duplicate_sum_promotes_and_warns_with_artifact_and_slot(
        self, tmp_path: Path, storage: str, slot: str, dtype: str, values: list[int]
    ) -> None:
        path = write_analysis(tmp_path / "sample.cellbin_0.5.h5ad")
        source = ad.read_h5ad(path)
        constructor = sparse.csr_array if storage == "csr" else sparse.csc_array
        matrix = constructor(
            (np.array([*values, 22], dtype=dtype), np.array([0, 0, 1]), np.array([0, 2, 3])), shape=(2, 2)
        )
        if slot == "X":
            source.X = matrix
        else:
            source.layers[slot] = matrix
        source.write_h5ad(path)

        with pytest.warns(UserWarning, match="combined.*promoted") as reported:
            result = stereoseq(tmp_path, elements=("analyses",), analysis_files=(path,))
        assert len(reported) == 1
        message = str(reported[0].message)
        assert path.name in message
        assert slot in message
        assert dtype in message
        table = next(iter(result.tables.values()))
        actual = table.X if slot == "X" else table.layers[slot]
        assert isinstance(actual, sparse.csr_array)
        assert actual.dtype == np.dtype(np.float32)
        assert int(actual[0, 0]) == sum(values)

    @pytest.mark.parametrize(
        ("storage", "slot", "dtype", "values"),
        [("csr", "log1p", "uint8", (200, 55)), ("csc", "exon", "int8", (127, 127, -127))],
    )
    def test_safe_unsorted_duplicates_and_stored_zeros_survive_h5ad(
        self, tmp_path: Path, storage: str, slot: str, dtype: str, values: tuple[int, ...]
    ) -> None:
        path = write_analysis(tmp_path / "sample.cellbin_0.5.h5ad")
        source = ad.read_h5ad(path)
        constructor = sparse.csr_array if storage == "csr" else sparse.csc_array
        matrix = constructor(
            (
                np.array([0, *values, 0, 22], dtype=dtype),
                np.array([1, *([0] * len(values)), 0, 1]),
                np.array([0, len(values) + 1, len(values) + 3]),
            ),
            shape=(2, 2),
        )
        source.layers[slot] = matrix
        source.write_h5ad(path)
        with pytest.warns(UserWarning, match="combined"):
            result = stereoseq(tmp_path, elements=("analyses",), analysis_files=(path,))
        table = next(iter(result.tables.values()))
        output = table.layers[slot]
        assert isinstance(output, sparse.csr_array)
        assert output.has_canonical_format
        destination = tmp_path / "normalized.h5ad"
        table.write_h5ad(destination)
        restored = ad.read_h5ad(destination)
        stored = restored.layers[slot]
        for actual in (output, stored):
            assert isinstance(actual, sparse.csr_array | sparse.csr_matrix)
            assert actual.dtype == np.dtype(dtype)
            np.testing.assert_array_equal(actual.data, [sum(values), 0, 0, 22])
            np.testing.assert_array_equal(actual.indices, [0, 1, 0, 1])
            np.testing.assert_array_equal(actual.indptr, [0, 2, 4])
        assert table.obs_names.equals(source.obs_names)
        assert table.var_names.equals(source.var_names)
        np.testing.assert_array_equal(table.obsm["spatial_grid"], source.obsm["spatial"])

    def test_safe_signed_duplicates_survive_spatialdata_zarr(self, tmp_path: Path) -> None:
        path = write_analysis(tmp_path / "sample.cellbin_0.5.h5ad")
        source = ad.read_h5ad(path)
        source.X = sparse.csr_array(
            (np.array([127, 127, -127, 22], dtype=np.int8), np.array([0, 0, 0, 1]), np.array([0, 3, 4])),
            shape=(2, 2),
        )
        source.write_h5ad(path)
        with pytest.warns(UserWarning, match="combined"):
            result = stereoseq(tmp_path, elements=("analyses",), analysis_files=(path,))
        destination = tmp_path / "analysis.zarr"
        result.write(destination)
        restored = read_zarr(destination).tables["cell_analysis_r0_5_table"]
        assert isinstance(restored.X, sparse.csr_array | sparse.csr_matrix)
        assert restored.X.dtype == np.int8
        np.testing.assert_array_equal(restored.X.data, [127, 22])
        np.testing.assert_array_equal(restored.X.indices, [0, 1])
        np.testing.assert_array_equal(restored.X.indptr, [0, 1, 2])


class TestStereoseqAnalysisAnnotations:
    """Imported column names follow SpatialData's rules; reader columns keep their names."""

    def test_repaired_column_cannot_overwrite_feature_index(self, tmp_path: Path) -> None:
        path = write_analysis(tmp_path / "sample.cellbin_0.5.h5ad")
        source = ad.read_h5ad(path)
        source.var_names.name = "feature_id"
        source.var["feature id"] = ["A", "B"]
        source.write_h5ad(path)

        with (
            pytest.warns(UserWarning, match="feature id"),
            pytest.raises(ReaderFormatError, match=r"var.*feature_id") as caught,
        ):
            stereoseq(tmp_path, elements=("analyses",), analysis_files=(path,))
        assert any(str(path) in note for note in caught.value.__notes__)

    def test_region_cannot_share_observation_index(self, tmp_path: Path) -> None:
        path = write_analysis(tmp_path / "sample.cellbin_0.5.h5ad")
        source = ad.read_h5ad(path)
        source.obs_names.name = "region"
        source.write_h5ad(path)
        with pytest.raises(ReaderFormatError, match=r"obs.*region"):
            stereoseq(tmp_path, elements=("analyses",), analysis_files=(path,))

    def test_invalid_obs_and_var_names_are_sanitized(self, tmp_path: Path) -> None:
        path = write_analysis(tmp_path / "sample.cellbin_0.5.h5ad")
        source = ad.read_h5ad(path)
        source.obs_names.name = "instance_id"
        source.obs["my note"] = ["a", "b"]
        source.obs["Region"] = ["r1", "r2"]
        source.var["gene type"] = ["coding", "noncoding"]
        source.write_h5ad(path)

        with pytest.warns(UserWarning, match="SpatialData table does not accept") as reported:
            result = stereoseq(tmp_path, elements=("analyses",), analysis_files=(path,))

        messages = [str(warning.message) for warning in reported]
        assert len(messages) == 2
        for slot, original in (("obs", "my note"), ("var", "gene type")):
            assert any(path.name in text and slot in text and original in text for text in messages)
        table = result.tables["cell_analysis_r0_5_table"]
        assert table.obs.columns.tolist() == [
            "id",
            "x",
            "y",
            "analysis_annotation",
            "my_note",
            "Region_1",
            "region",
            "instance_id",
        ]
        assert table.obs["my_note"].tolist() == ["a", "b"]
        assert table.obs["Region_1"].tolist() == ["r1", "r2"]
        assert table.var.columns.tolist() == ["analysis_feature", "gene_type"]
        assert get_table_keys(table) == ("cell_analysis_r0_5_points", "region", "instance_id")

        destination = tmp_path / "result.zarr"
        result.write(destination)
        restored = read_zarr(destination).tables["cell_analysis_r0_5_table"]
        assert restored.obs_names.name == "instance_id"
        assert restored.obs_names.equals(source.obs_names)
        assert restored.obs.columns.tolist() == table.obs.columns.tolist()
        assert restored.var["gene_type"].tolist() == ["coding", "noncoding"]

    def test_invalid_uns_key_is_sanitized_and_linked(self, tmp_path: Path) -> None:
        path = write_analysis(tmp_path / "sample.cellbin_0.5.h5ad")
        source = ad.read_h5ad(path)
        source.uns["my key"] = {"nested key": "kept"}
        source.write_h5ad(path)

        with pytest.warns(UserWarning, match="as uns keys") as reported:
            result = stereoseq(tmp_path, elements=("analyses",), analysis_files=(path,))

        assert sum(path.name in str(warning.message) for warning in reported) == 1
        table = result.tables["cell_analysis_r0_5_table"]
        assert "my key" not in table.uns
        assert table.uns["my_key"] == {"nested key": "kept"}
        assert get_table_keys(table) == ("cell_analysis_r0_5_points", "region", "instance_id")
        result.write(tmp_path / "result.zarr")
        restored = read_zarr(tmp_path / "result.zarr").tables["cell_analysis_r0_5_table"]
        assert restored.uns["my_key"] == {"nested key": "kept"}

    @pytest.mark.parametrize("slot", ["X", "counts"])
    def test_malformed_sparse_storage_fails_at_linkage_with_context(self, tmp_path: Path, slot: str) -> None:
        path = write_analysis(tmp_path / "sample.cellbin_0.5.h5ad")
        source = ad.read_h5ad(path)
        source.layers["counts"] = sparse.csr_array(np.eye(2, dtype=np.float32))
        source.write_h5ad(path)
        with h5py.File(path, "r+") as handle:
            group = handle["X"] if slot == "X" else handle["layers/counts"]
            group["indices"][0] = 7

        with pytest.raises(ValueError, match="indices") as caught:
            stereoseq(tmp_path, elements=("analyses",), analysis_files=(path,))
        notes = caught.value.__notes__
        assert any(slot in note for note in notes)
        assert any("analysis table" in note and str(path.resolve()) in note for note in notes)
