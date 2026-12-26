"""CODEX cell identity, expression and annotation fidelity across source formats and storage."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import readfcs
from scipy import sparse
from spatialdata import concatenate, read_zarr
from spatialdata.models import get_table_keys

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.codex import codex
from tests._assertions import json_object
from tests.integration.readers.codex._fixtures import (
    cell_frame,
    write_csv,
    write_fcs,
)

if TYPE_CHECKING:
    from pytest_mock import MockerFixture


def _round_trip(table: ad.AnnData, directory: Path, storage: Literal["h5ad", "zarr"]) -> ad.AnnData:
    destination = directory / f"table.{storage}"
    if storage == "h5ad":
        table.write_h5ad(destination)
        return ad.read_h5ad(destination)
    table.write_zarr(destination)
    return ad.read_zarr(destination)


class TestCellTables:
    """Compare processor CSV and FCS data and preserve annotations through storage."""

    def test_csv_and_fcs_regions_concatenate(self, tmp_path: Path) -> None:
        """Both containers give uint64 instance IDs, so their linked tables concatenate."""
        frame = cell_frame()
        frame["region"] = 2
        (tmp_path / "csv").mkdir()
        (tmp_path / "fcs").mkdir()
        write_csv(tmp_path / "csv" / "cells.csv", frame)
        write_fcs(tmp_path / "fcs" / "cells.fcs")

        result = concatenate({"csv": codex(tmp_path / "csv"), "fcs": codex(tmp_path / "fcs")}, concatenate_tables=True)

        table = result.tables["table"]
        assert sorted(result.shapes) == ["cell_circles-csv", "cell_circles-fcs"]
        assert table.obs["cell_id"].dtype == np.dtype(np.uint64)
        assert table.obs["cell_id"].tolist() == [7, 2, 11, 7, 2, 11]
        assert table.obs["region"].tolist() == ["cell_circles-csv"] * 3 + ["cell_circles-fcs"] * 3

    def test_reordered_named_fields_and_metadata_extensions(self, tmp_path: Path) -> None:
        """Reordered source names retain metadata and distinguish complete cycle feature names."""
        frame = cell_frame()
        frame["cyc001_ch002_note"] = ["DNA", "DNA", "DNA"]
        frame["extra_metadata"] = ["NA", "NULL", "sample"]
        columns = ["extra_metadata", "cyc001_ch002", "y", "cell_id", "cyc001_ch002_note", "x", "region"]
        write_csv(tmp_path / "cells.csv", frame[columns])

        result = codex(tmp_path)
        table = result.tables["table"]

        assert table.var_names.tolist() == ["cyc001_ch002"]
        assert table.obs.columns.tolist() == ["extra_metadata", "y", "cell_id", "cyc001_ch002_note", "x", "region"]
        assert table.obs["extra_metadata"].tolist() == ["NA", "NULL", "sample"]
        assert table.obs["cyc001_ch002_note"].tolist() == ["DNA"] * 3
        assert table.obs["cell_id"].tolist() == [7, 2, 11]
        assert isinstance(table.X, sparse.csr_array)
        np.testing.assert_array_equal(table.X.data, [2, 5.5])
        assert "spatial" not in table.obsm
        assert isinstance(table.obs, pd.DataFrame)
        np.testing.assert_array_equal(table.obs[["x", "y"]].to_numpy(), [[20, 1.5], [2.5, 30], [13, 8]])

    def test_metadata_field_names_are_sanitized(self, tmp_path: Path) -> None:
        frame = cell_frame()
        frame["CD45 RO"] = ["a", "b", "c"]
        frame["Region"] = ["r", "r", "r"]
        frame["tile num"] = ["1", "2", "3"]
        write_csv(tmp_path / "cells.csv", frame)

        with pytest.warns(UserWarning, match="column names") as caught:
            result = codex(tmp_path)

        assert sum("cell table header" in str(warning.message) for warning in caught) == 1
        table = result.tables["table"]
        assert table.obs.columns.tolist()[-3:] == ["CD45_RO", "Region_1", "tile_num_1"]
        assert table.obs["tile_num"].tolist() == ["2", "1", "2"]
        assert table.obs["tile_num_1"].tolist() == ["1", "2", "3"]
        assert get_table_keys(table) == ("cell_circles", "region", "cell_id")
        result.write(tmp_path / "output.zarr")
        assert read_zarr(tmp_path / "output.zarr").tables["table"].obs.columns.tolist() == table.obs.columns.tolist()

    @pytest.mark.parametrize("large", [2**63, 2**64 - 1])
    def test_metadata_types_independent_of_csv_batches(self, tmp_path: Path, mocker: MockerFixture, large: int) -> None:
        """Arbitrary batch boundaries cannot round or reject exact unsigned metadata."""
        frame = cell_frame().iloc[:2].copy()
        frame["extra_integer"] = np.asarray([2**63 - 1, large], dtype=np.uint64)
        write_csv(tmp_path / "cells.csv", frame)
        whole = codex(tmp_path).tables["table"]

        # End the first block after the header and the first identifier.
        mocker.patch("spatialdata_io.readers.codex._counts._CSV_BLOCK_BYTES", 192)
        partitioned = codex(tmp_path).tables["table"]

        assert isinstance(whole.obs, pd.DataFrame)
        assert isinstance(partitioned.obs, pd.DataFrame)
        pd.testing.assert_frame_equal(partitioned.obs, whole.obs, check_exact=True)
        assert partitioned.obs["extra_integer"].tolist() == [str(2**63 - 1), str(large)]
        assert isinstance(whole.X, sparse.csr_array)
        assert isinstance(partitioned.X, sparse.csr_array)
        np.testing.assert_array_equal(partitioned.X.data, whole.X.data)
        np.testing.assert_array_equal(partitioned.X.indices, whole.X.indices)
        np.testing.assert_array_equal(partitioned.X.indptr, whole.X.indptr)

    def test_zero_and_full_uint64_ids_link_and_persist_exactly(self, tmp_path: Path) -> None:
        """Zero and unsigned identifiers retain exact target membership through storage."""
        frame = cell_frame()
        identifiers = [0, 2**63, 2**64 - 1]
        frame["cell_id"] = pd.Series(identifiers, dtype="uint64")
        frame["region"] = "reg001"
        write_csv(tmp_path / "cells.csv", frame)

        result = codex(tmp_path)
        table = result.tables["table"]
        assert table.obs["cell_id"].tolist() == identifiers
        assert result.shapes["cell_circles"].index.tolist() == identifiers
        assert get_table_keys(table) == ("cell_circles", "region", "cell_id")
        assert isinstance(table.X, sparse.csr_array)
        np.testing.assert_array_equal(table.X.data, [2, 3.25, -1.5, 5.5])

        destination = tmp_path / "identifiers.zarr"
        result.write(destination)
        restored = read_zarr(destination)
        assert restored.tables["table"].obs["cell_id"].tolist() == identifiers
        assert restored.shapes["cell_circles"].index.tolist() == identifiers
        assert get_table_keys(restored.tables["table"]) == ("cell_circles", "region", "cell_id")

    @pytest.mark.parametrize("source_format", ["csv", "fcs"])
    @pytest.mark.parametrize("storage", ["h5ad", "zarr"])
    def test_annotation_roundtrip(self, tmp_path: Path, source_format: str, storage: Literal["h5ad", "zarr"]) -> None:
        """Persist primitive cell metadata, marker strings, exact linkage IDs, and sparse signals."""
        if source_format == "csv":
            frame = cell_frame()
            frame["optional"] = [0.25, np.nan, 0.75]
            frame["note"] = ["NA", "NULL", "sample"]
            frame["cell_id"] = [str(2**53 + 1), "2", "11"]
            write_csv(tmp_path / "cells.csv", frame)
        else:
            write_fcs(tmp_path / "reg001_uncompensated.fcs")
        result = codex(tmp_path)
        table = result.tables["table" if source_format == "csv" else "reg001_table"]
        loaded = _round_trip(table, tmp_path, storage)

        assert loaded.obs["cell_id"].tolist() == table.obs["cell_id"].tolist()
        assert loaded.var_names.tolist() == table.var_names.tolist()
        assert loaded.uns["spatialdata_io_source_region"] == "1"
        if source_format == "csv":
            assert set(json_object(result.attrs, "spatialdata_io")) == {"reader", "package_version"}
            assert "spatialdata_io_compensation" not in loaded.uns
            assert get_table_keys(loaded) == ("cell_circles", "region", "cell_id")
            assert loaded.obs["optional"].tolist() == ["0.25", "", "0.75"]
            assert loaded.obs["note"].tolist() == ["NA", "NULL", "sample"]
        else:
            assert loaded.uns["spatialdata_io_compensation"] == "uncompensated"
            assert get_table_keys(loaded) == ("reg001_cell_circles", "region", "cell_id")
            assert loaded.var["marker"].tolist() == ["CD45", "DNA"]

        assert isinstance(table.X, sparse.csr_array)
        assert isinstance(loaded.X, sparse.csr_matrix | sparse.csr_array)
        np.testing.assert_array_equal(loaded.X.data, table.X.data, strict=True)
        np.testing.assert_array_equal(loaded.X.indices, table.X.indices)
        np.testing.assert_array_equal(loaded.X.indptr, table.X.indptr)

    @pytest.mark.parametrize("storage", ["h5ad", "zarr"])
    def test_unknown_csv_annotations_remain_exact_lexemes(
        self, tmp_path: Path, mocker: MockerFixture, storage: Literal["h5ad", "zarr"]
    ) -> None:
        """Preserve unknown values and explicit empties across batches and persistence."""
        lexemes = ["0042", "42", "18446744073709551615", "1e-400", "NA", "NULL", "mixed text", ""]
        frame = pd.DataFrame(
            {
                "cell_id": np.arange(1, len(lexemes) + 1),
                "region": 1,
                "x": np.arange(len(lexemes)),
                "y": 0,
                "cyc001_ch001": 0,
                "note": lexemes,
                "numeric_note": ["0042"] * len(lexemes),
                "underflow_note": ["1e-400"] * len(lexemes),
            }
        )
        write_csv(tmp_path / "cells.csv", frame)
        mocker.patch("spatialdata_io.readers.codex._counts._CSV_BLOCK_BYTES", 96)

        table = codex(tmp_path).tables["table"]
        loaded = _round_trip(table, tmp_path, storage)

        for observation_frame in (table.obs, loaded.obs):
            assert observation_frame["note"].tolist() == lexemes
            assert not observation_frame["note"].isna().any()
            assert observation_frame["numeric_note"].tolist() == ["0042"] * len(lexemes)
            assert observation_frame["underflow_note"].tolist() == ["1e-400"] * len(lexemes)
            assert observation_frame["cell_id"].tolist() == list(range(1, len(lexemes) + 1))
        assert isinstance(table.X, sparse.csr_array)
        assert table.X.nnz == 0

    def test_fcs_fixture_is_independently_decoded(self, tmp_path: Path) -> None:
        """Verify that the fixture is actual FCS with the expected parameter and marker metadata."""
        path = tmp_path / "reg001_compensated.fcs"
        write_fcs(path)

        source = readfcs.ReadFCS(path)

        assert source.header["version"] == "3.1"
        assert source.channels["PnN"].tolist() == cell_frame().columns.tolist()
        assert source.channels["PnS"].tolist()[9:11] == ["CD45", "DNA"]
        np.testing.assert_array_equal(source.data, cell_frame().to_numpy(dtype=np.float32))

    def test_csv_multiple_batches_and_exact_identifiers(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """Keep sparse values and large lexical IDs exact across the production CSV batch boundary."""
        path = tmp_path / "cells.csv"
        with path.open("w", encoding="utf-8") as stream:
            stream.write("cell_id,region,x,y,cyc002_ch001,cyc001_ch002,note\n")
            for row in range(10_001):
                expression = "1.25" if row == 10_000 else "1"
                stream.write(f"{9007199254740993 + row},1,{row},0,{expression},0,{'fixture' * 20}\n")

        mocker.patch.object(sparse.csr_array, "toarray", side_effect=AssertionError("densification"))
        result = codex(tmp_path)
        table = result.tables["table"]
        assert isinstance(table.X, sparse.csr_array)
        assert table.X.shape == (10_001, 2)
        assert table.X.dtype == np.dtype(np.float64)
        assert table.obs_names[[0, 10_000]].tolist() == ["0", "10000"]
        assert table.obs["cell_id"].iloc[np.asarray([0, 10_000], dtype=np.int64)].tolist() == [
            9007199254740993,
            9007199254750993,
        ]
        np.testing.assert_array_equal(table.X.data, [1] * 10_000 + [1.25])
        np.testing.assert_array_equal(table.X.indptr, np.arange(10_002))
        np.testing.assert_array_equal(table.X.indices, np.zeros(10_001))
        assert table.X.nnz == 10_001

    @pytest.mark.parametrize("region", ["table", "reg 1"])
    def test_literal_region_is_metadata(self, tmp_path: Path, region: str) -> None:
        write_csv(tmp_path / "cells.csv", cell_frame().assign(region=region))
        table = codex(tmp_path).tables["table"]
        assert table.uns["spatialdata_io_source_region"] == region
        assert get_table_keys(table) == ("cell_circles", "region", "cell_id")

    def test_unsigned_integer_ids_with_leading_zero_spellings(self, tmp_path: Path) -> None:
        (tmp_path / "cells.csv").write_text(
            "cell_id,region,x,y,cyc001_ch001\n9007199254740993,001,0,0,1\n002,001,1,1,-2\n", encoding="utf-8"
        )
        result = codex(tmp_path)
        assert result.tables["table"].obs["cell_id"].tolist() == [9007199254740993, 2]
        assert result.shapes["cell_circles"].index.tolist() == [9007199254740993, 2]

    @pytest.mark.parametrize("scale", [None, 2.0])
    def test_real_akoya_qualified_header(self, tmp_path: Path, scale: float | None) -> None:
        # Original public Akoya sample, pinned to phenomenalist c35f531d0035ac6ea879bfe1b0340c6b5cc6b09e.
        # https://github.com/igordot/phenomenalist/blob/c35f531d0035ac6ea879bfe1b0340c6b5cc6b09e/inst/extdata/tonsil-akoya-2018-500.csv
        source = Path(__file__).parent / "data" / "akoya-tonsil-three-rows.csv"
        result = codex(tmp_path, cell_table_file=source, table_pixel_size_um=scale)
        table = result.tables["table"]
        assert table.obs["cell_id"].tolist() == [72993, 19306, 77026]
        assert table.var_names.tolist()[:5] == [
            "cyc001_ch001",
            "cyc001_ch002",
            "cyc001_ch003",
            "cyc001_ch004",
            "cyc002_ch001",
        ]
        assert table.var["marker"].tolist()[:5] == ["DAPI1", "Blank", "Blank", "Blank", "DAPI2"]
        assert table.obs.columns.tolist() == [
            "cell_id",
            "region",
            "tile_num",
            "x",
            "y",
            "z",
            "x_tile",
            "y_tile",
            "size",
            "homogeneity",
        ]
        native = np.asarray([[6447, 1556], [2047, 754], [5396, 3917]])
        assert isinstance(table.obs, pd.DataFrame)
        np.testing.assert_array_equal(table.obs[["x", "y"]].to_numpy(), native)
        assert isinstance(table.X, sparse.csr_array)
        assert table.X.shape == (3, 32)
        expected = np.genfromtxt(source, delimiter=",", skip_header=1, usecols=range(9, 41))
        np.testing.assert_array_equal(table.X.toarray(), expected)
        if scale is None:
            assert "spatial" not in table.obsm
        else:
            np.testing.assert_array_equal(table.obsm["spatial"], [[12894, 3112], [4094, 1508], [10792, 7834]])

    def test_qualified_duplicate_short_names(self, tmp_path: Path) -> None:
        (tmp_path / "cells.csv").write_text(
            "cell_id:id,region:region,x:x,y:y,cyc001_ch001:A,cyc001_ch001:B\n1,1,1,1,1,2\n"
        )
        with pytest.raises(ReaderFormatError, match="duplicate column"):
            codex(tmp_path)
