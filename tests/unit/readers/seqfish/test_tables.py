"""Bounded seqFISH counts, exact independent alignment, and sparse output."""

from __future__ import annotations

from typing import TYPE_CHECKING

import anndata as ad
import numpy as np
import pytest
from scipy import sparse

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.seqfish import _tables as seqfish_tables
from spatialdata_io.readers.seqfish._tables import make_table, read_cells, read_counts

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


_CELLS = "center_y,label,extra,area,center_x\n3,1,ignored,4,2\n5,2,ignored,6,7\n"


def _sources(
    path: Path,
    counts: str = ",B,A\n2,0,4\n1,7,0\n",
    cells: str = _CELLS,
) -> tuple[ArtifactFile, ArtifactFile]:
    count_path = path / "counts.csv"
    cell_path = path / "cells.csv"
    count_path.write_text(counts, encoding="utf-8")
    cell_path.write_text(cells, encoding="utf-8")
    return ArtifactFile(count_path), ArtifactFile(cell_path)


def _table(path: ArtifactFile, coordinates: ArtifactFile, *, region: str | None = None) -> ad.AnnData:
    counts = read_counts(path, "matrix")
    cells = read_cells(coordinates, ids=counts.ids, align=True)
    xy = cells[["center_x", "center_y"]].to_numpy(dtype=np.float64)
    return make_table(counts, cells, xy, path=path, frame="global", keep=None, region=region, target=None)


class TestReadTable:
    """Preserve count row/feature order while aligning metadata by exact identity."""

    @pytest.mark.parametrize("batch_bytes", [40, 64, 1024])
    def test_exact_count_columns_and_cross_batch_promotion(
        self, tmp_path: Path, mocker: MockerFixture, batch_bytes: int
    ) -> None:
        mocker.patch.object(seqfish_tables, "_BATCH_BYTES", batch_bytes)
        counts = f",B,A,C\n2,0,2,3\n1,{2**53},0,16777217\n"
        result = _table(*_sources(tmp_path, counts))
        assert isinstance(result.X, sparse.csr_array)
        assert result.X.has_canonical_format
        assert result.X.dtype == np.dtype(np.float64)
        np.testing.assert_array_equal(result.X.data, np.array([2, 3, 2**53, 2**24 + 1], dtype=np.float64))
        np.testing.assert_array_equal(result.X.indices, [1, 2, 0, 2])
        np.testing.assert_array_equal(result.X.indptr, [0, 2, 4])
        assert result.var_names.tolist() == ["B", "A", "C"]
        assert result.obs["instance_id"].tolist() == [2, 1]

    @pytest.mark.parametrize("ids", [(2**53, 2**53 + 1), (2**63 - 1, 2**63), (2**64 - 2, 2**64 - 1), (1, 2**64 - 1)])
    def test_reordered_exact_boundary_populations(self, tmp_path: Path, ids: tuple[int, int]) -> None:
        first, second = ids
        counts = f",A\n{first},11\n{second},13\n"
        cells = f"label,area,center_x,center_y\n{second},20,30,40\n{first},2,3,4\n"
        result = _table(*_sources(tmp_path, counts, cells))
        assert result.obs["instance_id"].tolist() == [first, second]
        assert result.obs["instance_id"].dtype == np.dtype(np.uint64)
        assert result.obs["area"].tolist() == [2, 20]
        np.testing.assert_array_equal(result.obsm["spatial"], [[3, 4], [30, 40]])

    @pytest.mark.parametrize(
        ("count_ids", "cell_ids"),
        [
            ((2**53, 2), (2**53 + 1, 2)),
            ((2**63 - 1, 2), (2**63 - 2, 2)),
            ((2**64 - 1, 2), (2**64 - 2, 2)),
            ((1, 2), (1,)),
            ((1,), (1, 2)),
        ],
    )
    def test_missing_extra_and_adjacent_boundary_ids_are_distinct(
        self, tmp_path: Path, count_ids: tuple[int, ...], cell_ids: tuple[int, ...]
    ) -> None:
        counts = ",A\n" + "".join(f"{identifier},1\n" for identifier in count_ids)
        cells = "label,area,center_x,center_y\n" + "".join(f"{identifier},1,2,3\n" for identifier in cell_ids)
        with pytest.raises(ReaderFormatError, match="identical unique cell populations"):
            _table(*_sources(tmp_path, counts, cells))

    def test_sparse_order_and_alignment(self, tmp_path: Path, mocker: MockerFixture) -> None:
        mocker.patch.object(seqfish_tables, "_BATCH_BYTES", 8)
        result = _table(*_sources(tmp_path))
        assert isinstance(result.X, sparse.csr_array)
        assert not isinstance(result.X, sparse.spmatrix)
        assert result.X.has_canonical_format
        np.testing.assert_array_equal(result.X.data, [4, 7])
        np.testing.assert_array_equal(result.X.indices, [1, 0])
        assert result.obs_names.tolist() == ["0", "1"]
        assert result.var_names.tolist() == ["B", "A"]
        assert result.obs["instance_id"].tolist() == [2, 1]
        assert result.obs["area"].tolist() == [6, 4]
        assert result.obs["area"].dtype == np.dtype(np.float64)
        np.testing.assert_array_equal(result.obsm["spatial"], [[7, 5], [2, 3]])
        assert "spatialdata_attrs" not in result.uns

    def test_count_batches_are_bounded_by_source_bytes(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """20,001 single-feature rows fit one 1 MiB batch; 4 KiB batches give the identical table."""
        rows = 20_001
        counts = ",A\n" + "".join(f"{row + 1},{row % 3}\n" for row in range(rows))
        cells = "label,area,center_x,center_y\n" + "".join(f"{row + 1},1,{row},2\n" for row in range(rows))
        sources = _sources(tmp_path, counts, cells)
        blocks = mocker.spy(seqfish_tables, "count_batch_to_csr")

        table = _table(*sources)

        assert [call.args[0].num_rows for call in blocks.call_args_list] == [rows]
        mocker.patch.object(seqfish_tables, "_BATCH_BYTES", 4096)
        blocks.reset_mock()
        small = _table(*sources)
        assert len(blocks.call_args_list) == len(counts.encode()) // 4096 + 1
        assert max(call.args[0].num_rows for call in blocks.call_args_list) < 4096 // 4
        expected, actual = table.X, small.X
        assert isinstance(expected, sparse.csr_array)
        assert isinstance(actual, sparse.csr_array)
        assert expected.nnz == actual.nnz == 13_334
        assert expected.dtype == actual.dtype
        np.testing.assert_array_equal(expected.data, actual.data)
        np.testing.assert_array_equal(expected.indices, actual.indices)
        np.testing.assert_array_equal(expected.indptr, actual.indptr)

    def test_records_must_fit_one_batch(self, tmp_path: Path, mocker: MockerFixture) -> None:
        mocker.patch.object(seqfish_tables, "_BATCH_BYTES", 1024)
        with pytest.raises(ReaderFormatError, match="straddles two block boundaries") as caught:
            _table(*_sources(tmp_path, ",A\n1," + "0" * 2048 + "\n"))
        assert caught.value.context.artifact == "CellxGene"

    @pytest.mark.parametrize(("large", "dtype"), [(2**24, "float32"), (2**24 + 2, "float64"), (2**53, "float64")])
    def test_count_storage_boundaries_across_batches(
        self, tmp_path: Path, mocker: MockerFixture, large: int, dtype: str
    ) -> None:
        mocker.patch.object(seqfish_tables, "_BATCH_BYTES", 16)
        counts = f",A\n65537,1\n3,{large}\n"
        cells = "label,area,center_x,center_y\n3,1,2,3\n65537,4,5,6\n"
        result = _table(*_sources(tmp_path, counts, cells))
        assert isinstance(result.X, sparse.csr_array)
        assert result.X.dtype == np.dtype(dtype)
        assert result.X.data.tolist() == [1, large]
        assert result.obs["instance_id"].tolist() == [65537, 3]

    @pytest.mark.parametrize("value", [2**53 + 1, 2**53 + 2, 2**63, 2**63 + 1, 2**64 - 1])
    def test_completed_counts_reject_above_float64_integer_range(self, tmp_path: Path, value: int) -> None:
        with pytest.raises(ReaderFormatError, match=r"counts above 2\*\*53") as caught:
            _table(*_sources(tmp_path, f",A\n1,{value}\n2,0\n"))
        assert caught.value.path == tmp_path / "counts.csv"
        assert caught.value.context.artifact == "CellxGene"

    @pytest.mark.parametrize(
        ("counts", "found"),
        [
            (",A\n", "no count rows"),
            (",A\n1,1\n0,2\n", "nonpositive cell IDs"),
            (",A\n1,1\n1,2\n", "duplicate cell IDs"),
            (",A\n1,2.0\n", "invalid value '2.0'"),
            (",A\n1,1,2\n", "Expected 2 columns, got 3"),
        ],
    )
    def test_invalid_counts(self, tmp_path: Path, counts: str, found: str) -> None:
        with pytest.raises(ReaderFormatError) as caught:
            _table(*_sources(tmp_path, counts))
        assert found in caught.value.found
        assert caught.value.context.artifact == "CellxGene"
        assert caught.value.path == tmp_path / "counts.csv"

    @pytest.mark.parametrize(
        ("cells", "found"),
        [
            ("label,area,center_x,center_y\n", "different count and metadata IDs"),
            ("label,area,center_x,center_y\n1,2,3,4\n", "different count and metadata IDs"),
            ("label,area,center_x,center_y\n0,2,3,4\n", "nonpositive cell IDs"),
            ("label,area,center_x,center_y\n-1,2,3,4\n", "invalid value '-1'"),
            ("label,area,center_x,center_y\n1,2,3,4\n1,2,3,4\n", "duplicate cell IDs"),
            ("label,area,center_x,center_y\n1,-1,3,4\n2,1,3,4\n", "negative cell area"),
            ("label,area,center_x,center_y\n1,2,nan,4\n2,1,3,4\n", "nonfinite 'center_x' values"),
            ("label,area,center_x,center_y\n1,2,3,inf\n2,1,3,4\n", "nonfinite 'center_y' values"),
        ],
    )
    def test_invalid_metadata(self, tmp_path: Path, cells: str, found: str) -> None:
        with pytest.raises(ReaderFormatError) as caught:
            _table(*_sources(tmp_path, cells=cells))
        assert found in caught.value.found
        assert caught.value.context.artifact == "CellCoordinates"
        assert caught.value.path == tmp_path / "cells.csv"

    def test_quoted_fields_and_multiline_annotations(self, tmp_path: Path) -> None:
        """Quoted names and numbers parse like unquoted ones; an ignored annotation may span lines."""
        counts = ',"Gene,A",B\r\n"1","2",3\r\n'
        cells = '"",label,area,center_x,center_y,ignored\r\n0,"1",0,"1.5",2,"line\nbreak"\r\n'

        result = _table(*_sources(tmp_path, counts, cells))

        assert isinstance(result.X, sparse.csr_array)
        assert result.X.data.tolist() == [2, 3]
        assert result.obs["instance_id"].tolist() == [1]
        assert result.obs["area"].tolist() == [0]
        assert result.var_names.tolist() == ["Gene,A", "B"]
        np.testing.assert_array_equal(result.obsm["spatial"], [[1.5, 2]])


class TestFinalizeTable:
    """Normalize final owned annotations and link only to the selected target."""

    @pytest.mark.parametrize("region", [None, "cell_labels_Roi1"])
    @pytest.mark.parametrize("identifiers", [(2, 1), (2**64 - 1, 2**63)])
    def test_linkage_and_serialization(self, tmp_path: Path, region: str | None, identifiers: tuple[int, int]) -> None:
        first, second = identifiers
        counts = f",B,A\n{first},0,4\n{second},7,0\n"
        cells = f"label,area,center_x,center_y\n{second},4,2,3\n{first},6,7,5\n"
        result = _table(*_sources(tmp_path, counts, cells), region=region)
        assert result.uns["spatialdata_io_positions"]["coordinates"]["spatial"]["frame"] == "global"
        assert result.obs["instance_id"].tolist() == list(identifiers)
        assert result.obs["instance_id"].dtype == np.dtype(np.uint64)
        assert isinstance(result.X, sparse.csr_array)
        if region is None:
            assert "spatialdata_attrs" not in result.uns
            assert "region" not in result.obs
            assert result.obs.columns.tolist() == ["area", "instance_id"]
        else:
            assert result.uns["spatialdata_attrs"]["region"] == region
            assert result.obs["region"].tolist() == [region, region]
            assert result.obs.columns.tolist() == ["area", "region", "instance_id"]
        destination = tmp_path / "table.h5ad"
        result.write_h5ad(destination)
        restored = ad.read_h5ad(destination)
        assert restored.obs["instance_id"].tolist() == list(identifiers)
        assert restored.obs["instance_id"].dtype == np.dtype(np.uint64)
        assert restored.var_names.tolist() == ["B", "A"]


class TestProjections:
    @pytest.mark.parametrize("records", ["", "0,1\n", "1,0\n1,1\n", "-1,2\n", "1,0,5\n", "1\n", "\ufeff1,2\n"])
    def test_owner_projection_checks_the_same_ids_and_width(self, tmp_path: Path, records: str) -> None:
        path, _ = _sources(tmp_path, ",A\n" + records)
        assert read_counts(path, "features").features == ("A",)
        with pytest.raises(ReaderFormatError):
            read_counts(path, "ids")
        with pytest.raises(ReaderFormatError):
            read_counts(path, "matrix")

    def test_projection_skips_count_payloads(self, tmp_path: Path) -> None:
        path, _ = _sources(tmp_path, f"label,A\r\n{2**64 - 1},x\r\n{2**64 - 2},0\r\n")
        projected = read_counts(path, "ids")
        assert projected.ids is not None
        assert projected.ids.tolist() == [2**64 - 1, 2**64 - 2]
        assert projected.expression is None
        with pytest.raises(ReaderFormatError, match="invalid value"):
            read_counts(path, "matrix")

    def test_bounded_header_before_decoding(self, tmp_path: Path) -> None:
        path, _ = _sources(tmp_path)
        path.write_bytes(b",\xff" + b"x" * (1024 * 1024))
        with pytest.raises(ReaderFormatError, match="CSV header exceeding 1048576 bytes"):
            read_counts(path, "features")

    def test_misleading_suffix_bom_and_rewind(self, tmp_path: Path) -> None:
        counts, cells = _sources(tmp_path, "\ufeff,A\r\n1,2\r\n", "\ufeffcenter_x,area,label,center_y\r\n3,2,1,1\r\n")
        counts = ArtifactFile(counts.rename(counts.with_suffix(".gz")))
        cells = ArtifactFile(cells.rename(cells.with_suffix(".gz")))
        assert _table(counts, cells).obs["instance_id"].tolist() == [1]
        cells.write_text("center_x,area,label,center_y\r\n\ufeff3,2,1,1\r\n")
        with pytest.raises(ReaderFormatError, match="CellCoordinates"):
            read_cells(cells, ids=None, align=False)

    def test_stream_closes_on_batch_failure(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path, _ = _sources(tmp_path)
        stream = path.open("rb")
        mocker.patch.object(seqfish_tables, "open_csv_stream", return_value=stream)
        mocker.patch.object(seqfish_tables, "count_batch_to_csr", side_effect=RuntimeError("injected"))
        with pytest.raises(RuntimeError, match="injected"):
            read_counts(path, "matrix")
        assert stream.closed
