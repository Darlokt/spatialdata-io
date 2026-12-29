"""CODEX CSV and FCS cell-table decoding and sparse assembly."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from scipy import sparse

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.codex import _counts
from spatialdata_io.readers.codex._counts import read_cells
from spatialdata_io.readers.codex._layout import CellTableSource
from tests.integration.readers.codex._fixtures import cell_frame, write_csv, write_fcs

if TYPE_CHECKING:
    from pytest_mock import MockerFixture


def _source(path: Path) -> CellTableSource:
    return CellTableSource(ArtifactFile(path), "fcs" if path.suffix == ".fcs" else "csv")


class TestReadCellTable:
    """Exercise real source parser failures before geometry and linkage."""

    @pytest.mark.parametrize("note", ["two\nlines", "NA"])
    def test_quoted_and_literal_metadata(self, tmp_path: Path, note: str) -> None:
        """Preserve quoted embedded newlines and literal null-like text."""
        frame = cell_frame()
        frame["note"] = note
        path = tmp_path / "cells.csv"
        write_csv(path, frame)

        result = read_cells(_source(path), full=True)

        assert result.obs["note"].tolist() == [note] * 3

    def test_nul_rejected_in_text_fields(self, tmp_path: Path) -> None:
        """Reject NULs in literal text, which Arrow keeps."""
        frame = cell_frame()
        frame["note"] = ["1\x00suffix", "2", "3"]
        path = tmp_path / "cells.csv"
        write_csv(path, frame)

        with pytest.raises(ReaderFormatError, match="NUL"):
            read_cells(_source(path), full=True)

    @pytest.mark.parametrize(
        ("old", "new", "match"),
        [
            (b"FCS3.1", b"BAD3.1", "FCS version"),
            (b"FCS3.1", b"FCS/ab", "FCS version"),
            (b"$BEGINDATA/", b"$XEGINDATA/", "begindata"),
            (b"$TOT/3/", b"$TOT/9/", "TOT"),
            (b"$P11S/DNA/", b"$P17S/DNA/", "ordinals"),
            (b"$NEXTDATA/0/", b"$NEXTDATA/1/", "list-mode"),
        ],
    )
    def test_fcs_declarations(self, tmp_path: Path, old: bytes, new: bytes, match: str) -> None:
        path = tmp_path / "cells.fcs"
        write_fcs(path)
        path.write_bytes(path.read_bytes().replace(old, new))
        with pytest.raises(ReaderFormatError, match=match):
            read_cells(_source(path), full=True)

    def test_unfamiliar_fcs_major_with_consistent_offsets(self, tmp_path: Path) -> None:
        path = tmp_path / "cells.fcs"
        write_fcs(path)
        path.write_bytes(path.read_bytes().replace(b"FCS3.1", b"FCS4.0"))
        with pytest.warns(UserWarning, match=r"cells.fcs.*4\.0"):
            cells = read_cells(_source(path), full=False)
        assert cells.fcs_version == "4.0"
        assert len(cells.obs) == 3

    @pytest.mark.parametrize("version", ["2.0", "3.0", "3.9"])
    def test_optional_fcs_labels_and_compatible_version(self, tmp_path: Path, version: str) -> None:
        path = tmp_path / "cells.fcs"
        write_fcs(path)
        path.write_bytes(
            path.read_bytes()
            .replace(b"FCS3.1", f"FCS{version}".encode())
            .replace(b"$P11S/DNA/", b"$P11S/ABC/")
            .replace(b"$P10S/CD45/", b"$P10S/ABC/")
            .replace(b"$P1S/", b"$QQ1S/")
        )
        cells = read_cells(_source(path), full=True)
        assert cells.fcs_version == version
        assert cells.expression is not None
        assert cells.expression.var["marker"].tolist() == ["ABC", "ABC"]

    def test_csv_source_blocks_preserve_all_rows(self, tmp_path: Path, mocker: MockerFixture) -> None:
        rows = 20_001
        path = tmp_path / "cells.csv"
        path.write_text(
            "cell_id,region,x,y,cyc001_ch001,cyc001_ch002\n"
            + "".join(f"{row + 1},1,{row},2,{row % 3},{-(row % 5)}\n" for row in range(rows)),
            encoding="utf-8",
        )
        whole = read_cells(_source(path), full=True)
        mocker.patch.object(_counts, "_CSV_BLOCK_BYTES", 4096)
        blocks = mocker.spy(_counts, "_csv_expression")
        small = read_cells(_source(path), full=True)
        assert len(blocks.call_args_list) > 1
        assert sum(call.args[0].num_rows for call in blocks.call_args_list) == rows
        assert whole.expression is not None
        assert small.expression is not None
        expected, actual = whole.expression.X, small.expression.X
        assert isinstance(expected, sparse.csr_array)
        assert isinstance(actual, sparse.csr_array)
        np.testing.assert_array_equal(expected.data, actual.data)
        np.testing.assert_array_equal(expected.indices, actual.indices)
        np.testing.assert_array_equal(expected.indptr, actual.indptr)
        assert isinstance(whole.obs, pd.DataFrame)
        assert isinstance(small.obs, pd.DataFrame)
        pd.testing.assert_frame_equal(whole.obs, small.obs, check_exact=True)

    def test_wide_csv_expression_stays_in_source_batches(self, tmp_path: Path, mocker: MockerFixture) -> None:
        rows, width = 101, 128
        columns = [f"cyc{i:03d}_ch001" for i in range(width)]
        values = np.zeros((rows, width), dtype=np.float64)
        values[np.arange(rows), np.arange(rows) % width] = -1.25
        frame = pd.DataFrame(values, columns=columns)
        frame["cell_id"], frame["region"], frame["x"], frame["y"] = np.arange(rows), "001", 1.5, -2.5
        write_csv(tmp_path / "cells.csv", frame)
        mocker.patch.object(_counts, "_CSV_BLOCK_BYTES", 8192)
        blocks = mocker.spy(_counts, "_csv_expression")
        result = read_cells(_source(tmp_path / "cells.csv"), full=True)
        assert len(blocks.call_args_list) > 1
        assert all(call.args[0].num_rows < rows for call in blocks.call_args_list)
        assert result.expression is not None
        assert isinstance(result.expression.X, sparse.csr_array)
        np.testing.assert_array_equal(result.expression.X.data, np.full(rows, -1.25))
        np.testing.assert_array_equal(result.expression.X.indices, np.arange(rows))
        assert result.expression.X.dtype == np.dtype(np.float64)

    @pytest.mark.parametrize(
        ("column", "values", "match"),
        [
            ("cyc002_ch001", ["inf", 2, 3], "nonfinite cycle intensities"),
            ("cyc002_ch001", ["nan", 2, 3], "nonfinite cycle intensities"),
            ("x", ["nan", 2, 3], "invalid x/y"),
            ("cell_id", [7, 7, 11], "duplicate cell_id"),
            ("cell_id", [1.5, 2, 3], "malformed CSV"),
            ("cell_id", [-1, 2, 3], "malformed CSV"),
            ("region", [1, 2, 1], "multiple regions"),
            ("region", [np.nan, 1, 1], "region"),
        ],
    )
    def test_invalid_source_values(
        self, tmp_path: Path, column: str, values: list[str | int | float], match: str
    ) -> None:
        """Reject invalid source intensities, identifiers, coordinates, and region relationships."""
        frame = cell_frame()
        frame[column] = values
        path = tmp_path / "cells.csv"
        write_csv(path, frame)

        with pytest.raises(ReaderFormatError, match=match):
            read_cells(_source(path), full=True)

    @pytest.mark.parametrize("source_format", ["csv", "fcs"])
    def test_empty_cells(self, tmp_path: Path, source_format: str) -> None:
        """Reject an empty population for both supported table containers."""
        path = tmp_path / f"cells.{source_format}"
        if source_format == "csv":
            write_csv(path, cell_frame().iloc[:0])
        else:
            write_fcs(path, empty=True)

        with pytest.raises(ReaderFormatError, match="no cells"):
            read_cells(_source(path), full=True)

    def test_header_and_blank_lines_have_no_cells(self, tmp_path: Path) -> None:
        """Blank lines after the header are not records."""
        path = tmp_path / "cells.csv"
        path.write_text("cell_id,region,x,y,cyc001_ch001\n\n", encoding="utf-8")

        with pytest.raises(ReaderFormatError, match="no cells"):
            read_cells(_source(path), full=True)

    def test_invalid_utf8_record(self, tmp_path: Path) -> None:
        """Undecodable record bytes are a malformed table, not a bare decoding error."""
        path = tmp_path / "cells.csv"
        path.write_bytes(b"cell_id,region,x,y,cyc001_ch001,note\n1,1,0,0,1,\xff\n")

        with pytest.raises(ReaderFormatError, match=r"UTF.?8"):
            read_cells(_source(path), full=True)

    def test_open_failure_has_reader_context(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = tmp_path / "cells.csv"
        write_csv(path)
        mocker.patch("spatialdata_io.readers.codex._counts.csv_header", return_value=list(cell_frame().columns))
        mocker.patch("pathlib.Path.open", side_effect=PermissionError("injected"))

        with pytest.raises(PermissionError, match="injected") as caught:
            read_cells(_source(path), full=True)

        assert any("cell table" in note for note in caught.value.__notes__)

    def test_validated_population(self, tmp_path: Path) -> None:
        """Return final IDs, native coordinates and the region name with the table."""
        path = tmp_path / "cells.csv"
        write_csv(path)

        cells = read_cells(_source(path), full=True)

        assert cells.region == "1"
        assert cells.cell_ids.dtype == np.dtype(np.uint64)
        assert cells.obs["cell_id"].dtype == pd.ArrowDtype(pa.uint64())
        np.testing.assert_array_equal(cells.cell_ids, [7, 2, 11])
        np.testing.assert_array_equal(cells.coordinates, [[20, 1.5], [2.5, 30], [13, 8]])
        assert cells.obs["cell_id"].tolist() == [7, 2, 11]
        assert cells.obs["region"].tolist() == ["1"] * 3

    def test_malformed_row_width(self, tmp_path: Path) -> None:
        """Require exactly one physical field per declared source column."""
        path = tmp_path / "cells.csv"
        path.write_text("cell_id,region,x,y,cyc001_ch001\n1,1,2,3,4,5\n", encoding="utf-8")

        with pytest.raises(ReaderFormatError, match="malformed CSV"):
            read_cells(_source(path), full=True)

    def test_explicit_empty_metadata_is_distinct_from_missing_field(self, tmp_path: Path) -> None:
        """Distinguish an explicit empty optional field from a physically missing field."""
        path = tmp_path / "cells.csv"
        path.write_text("cell_id,region,x,y,cyc001_ch001,note\n1,1,0,0,1,\n", encoding="utf-8")

        result = read_cells(_source(path), full=True)

        assert result.obs["note"].tolist() == [""]
        assert not result.obs["note"].isna().any()

        path.write_text("cell_id,region,x,y,cyc001_ch001,note\n1,1,0,0,1\n", encoding="utf-8")

        with pytest.raises(ReaderFormatError, match="malformed CSV"):
            read_cells(_source(path), full=True)

    def test_fcs_without_marker_labels(self, tmp_path: Path) -> None:
        """Keep cycle feature IDs valid when optional FCS marker labels are absent."""
        path = tmp_path / "cells.fcs"
        write_fcs(path, marker_labels=False)

        table = read_cells(_source(path), full=True)

        assert table.expression is not None
        assert table.expression.var.columns.tolist() == []
        assert table.obs["cell_id"].tolist() == [7, 2, 11]

    def test_float64_rounding_and_signed_zero(self, tmp_path: Path) -> None:
        path = tmp_path / "cells.csv"
        path.write_text(
            "cell_id,region,x,y,cyc001_ch001\n0,001,12.947243945462901,-0.0,0.10000000000000002\n",
            encoding="utf-8",
        )
        cells = read_cells(_source(path), full=True)
        assert cells.coordinates[0, 0].hex() == "0x1.9e4fd288e31c0p+3"
        assert np.signbit(cells.coordinates[0, 1])
        assert cells.expression is not None
        assert isinstance(cells.expression.X, sparse.csr_array)
        assert cells.expression.X.data.tolist() == [0.10000000000000002]
        assert cells.cell_ids.dtype == np.dtype(np.uint64)

    def test_empty_required_numeric_field_fails(self, tmp_path: Path) -> None:
        values = {"cell_id": "0", "region": "001", "x": "1", "y": "2", "cyc001_ch001": ""}
        path = tmp_path / "cells.csv"
        path.write_text(",".join(values) + "\n" + ",".join(values.values()) + "\n", encoding="utf-8")
        with pytest.raises(ReaderFormatError, match="malformed CSV"):
            read_cells(_source(path), full=True)

    def test_literal_region_spellings_cannot_collapse(self, tmp_path: Path) -> None:
        path = tmp_path / "cells.csv"
        path.write_text("cell_id,region,x,y,cyc001_ch001\n1,001,0,0,1\n2,1,0,0,1\n", encoding="utf-8")
        with pytest.raises(ReaderFormatError, match="multiple regions"):
            read_cells(_source(path), full=True)

    @pytest.mark.parametrize("failure", ["none", "parse", "finite", "annotation"])
    def test_csv_streams_close_on_all_boundaries(self, tmp_path: Path, mocker: MockerFixture, failure: str) -> None:
        path = tmp_path / "cells.csv"
        value = "bad" if failure == "parse" else "nan" if failure == "finite" else "1"
        note = "bad\x00text" if failure == "annotation" else "NA"
        path.write_text(f"cell_id,region,x,y,cyc001_ch001,note\n0,001,1,2,{value},{note}\n", encoding="utf-8")
        opened = mocker.spy(Path, "open")
        if failure == "none":
            read_cells(_source(path), full=True)
        else:
            with pytest.raises(ValueError, match=r"finite|malformed CSV|NUL"):
                read_cells(_source(path), full=True)
        assert opened.spy_return_list
        assert all(stream.closed for stream in opened.spy_return_list)

    def test_owned_fcs_handle_closes_on_unexpected_parser_failure(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """Close the owned binary stream even after an unexpected FCS decoder failure."""
        path = tmp_path / "cells.fcs"
        write_fcs(path)
        stream = path.open("rb")
        mocker.patch("pathlib.Path.open", return_value=stream)
        mocker.patch(
            "spatialdata_io.readers.codex._counts.readfcs.ReadFCS", side_effect=RuntimeError("injected decoder failure")
        )

        with pytest.raises(RuntimeError, match="injected decoder failure") as caught:
            read_cells(_source(path), full=True)

        assert stream.closed
        assert any("cell table" in note for note in caught.value.__notes__)

    @pytest.mark.parametrize("batch_bytes", [256, 1024 * 1024])
    @pytest.mark.parametrize("all_zero", [False, True])
    def test_single_and_multiple_blocks_preserve_canonical_sparse_values(
        self, tmp_path: Path, mocker: MockerFixture, batch_bytes: int, *, all_zero: bool
    ) -> None:
        """Retain CSR shape, values, dtype and row order even when all signals are zero."""
        frame = cell_frame()
        frame[["cyc002_ch001", "cyc001_ch002"]] = 0 if all_zero else [[0, 2], [-3, 0], [4, 5]]
        write_csv(tmp_path / "cells.csv", frame)
        mocker.patch("spatialdata_io.readers.codex._counts._CSV_BLOCK_BYTES", batch_bytes)

        result = read_cells(_source(tmp_path / "cells.csv"), full=True)

        assert result.expression is not None
        assert isinstance(result.expression.X, sparse.csr_array)
        assert not isinstance(result.expression.X, sparse.spmatrix)
        assert result.expression.X.has_canonical_format
        assert result.expression.X.shape == (3, 2)
        assert result.expression.X.dtype == np.dtype(np.float64)
        np.testing.assert_array_equal(result.expression.X.data, [] if all_zero else [2, -3, 4, 5])
        np.testing.assert_array_equal(result.expression.X.indices, [] if all_zero else [1, 0, 0, 1])
        np.testing.assert_array_equal(result.expression.X.indptr, [0, 0, 0, 0] if all_zero else [0, 1, 2, 4])
        assert result.obs["cell_id"].tolist() == [7, 2, 11]

    @pytest.mark.parametrize("region", ["001", "1.0", "-1", "0"])
    def test_literal_regions_and_fixed_coordinates(self, tmp_path: Path, region: str) -> None:
        path = tmp_path / "cells.csv"
        path.write_text(
            f"cell_id,region,x,y,cyc001_ch001\n7,{region},1,-2,0\n2,{region},2.5,0,-3\n11,{region},-4,3.5,4\n",
            encoding="utf-8",
        )
        cells = read_cells(_source(path), full=True)
        assert cells.region == region
        assert cells.obs["region"].tolist() == [region] * 3
        assert cells.obs["x"].dtype == pd.ArrowDtype(pa.float64())
        assert cells.obs["y"].dtype == pd.ArrowDtype(pa.float64())
        np.testing.assert_array_equal(cells.coordinates, [[1, -2], [2.5, 0], [-4, 3.5]])

    def test_projection_preserves_identity_and_skips_intensities(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = tmp_path / "cells.csv"
        mocker.patch.object(_counts, "_CSV_BLOCK_BYTES", 256)

        def write(last: str) -> None:
            path.write_text(
                "cell_id,region,x,y,cyc001_ch001\n" + "".join(f"{row},001,1,2,-1\n" for row in range(50)) + last + "\n"
            )

        write("50,001,3,4,0")
        source = _source(path)
        full = read_cells(source, full=True)
        projected = read_cells(source, full=False)
        assert projected.expression is None
        np.testing.assert_array_equal(full.coordinates, projected.coordinates)
        np.testing.assert_array_equal(full.cell_ids, projected.cell_ids)
        assert full.region == projected.region == "001"
        for last in ("0,001,3,4,0", "50,001,bad,4,0"):
            write(last)
            for mode in (False, True):
                with pytest.raises(ReaderFormatError):
                    read_cells(source, full=mode)
        write("50,001,3,4,bad")
        with pytest.raises(ReaderFormatError, match="malformed CSV"):
            read_cells(source, full=True)
        assert read_cells(source, full=False).cell_ids[-1] == 50
