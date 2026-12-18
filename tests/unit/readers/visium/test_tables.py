"""Tests for Visium position parsing, sparse alignment, and linkage."""

from __future__ import annotations

import csv
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.visium._schemas import POSITION_COLUMNS
from spatialdata_io.readers.visium._tables import align_positions, read_positions

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture

    from spatialdata_io.readers.visium._schemas import PositionFormat

_CONTEXT = ReaderErrorContext("visium", "tissue positions", "2.1.0")


def _position_rows() -> str:
    return "b,0,1,2,30.5,40.5\na,1,0,3,10,20\nextra,1,2,1,50,60\n"


class TestReadPositions:
    """Validate both vendor CSV schemas and all coordinate columns."""

    @pytest.mark.parametrize(
        ("position_format", "barcode"),
        [("headered", "a,b"), ("headerless", 'a"b'), ("headered", "a\nb"), ("headerless", "007")],
    )
    def test_preserves_quoted_and_literal_barcodes(
        self, tmp_path: Path, position_format: PositionFormat, barcode: str
    ) -> None:
        """Keep source barcode text, escaped quotes, embedded newlines, and literal null-like words."""
        path = ArtifactFile(tmp_path / "positions.csv")
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            if position_format == "headered":
                writer.writerow(POSITION_COLUMNS)
            writer.writerow([barcode, "1", "9007199254740993", "2", "0.10000000000000002", "20"])

        result = read_positions(path, position_format, context=_CONTEXT)

        assert result.index.tolist() == [barcode]
        assert result["array_row"].tolist() == [2**53 + 1]
        assert result["array_col"].tolist() == [2]
        assert result["pxl_row_in_fullres"].tolist() == [float("0.10000000000000002")]

    @pytest.mark.parametrize("newline_offset", [(1 << 20) - 1, 1 << 20], ids=["before-block", "at-block"])
    def test_preserves_multiline_barcode_across_default_arrow_block(self, tmp_path: Path, newline_offset: int) -> None:
        """Preserve identities at boundaries that can otherwise truncate or split quoted records."""
        path = ArtifactFile(tmp_path / "positions.csv")
        header = (",".join((*POSITION_COLUMNS, "extension")) + "\n").encode()
        record = b"spot-00000000,1,00000000,3,4.25,5.125," + b"x" * 96 + b"\n"
        barcode = "m" * 40 + "\n" + "l" * 80
        quote_offset = newline_offset - 41
        count = (quote_offset - len(header)) // len(record) - 1
        barcodes = [f"spot-{index:08d}" for index in range(count)]
        prefix = header + b"".join(
            name.encode() + b",1," + name[-8:].encode() + b",3,4.25,5.125," + b"x" * 96 + b"\n" for name in barcodes
        )
        padding = quote_offset - len(prefix) - len(b"pad,1,2,4,4,5,\n")
        prefix += b"pad,1,2,4,4,5," + b"x" * padding + b"\n"
        assert len(prefix) == quote_offset
        source = prefix + b'"' + barcode.encode() + b'",1,2,5,4.25,5.125,tail\n'
        assert source.find(b"\n", quote_offset) == newline_offset
        path.write_bytes(source)

        result = read_positions(path, "headered", context=_CONTEXT)

        assert result.index.tolist() == [*barcodes, "pad", barcode]
        assert "extension" not in result.columns
        np.testing.assert_array_equal(result.loc[barcode, ["array_row", "array_col"]], [2, 5])

    def test_rejects_inconsistent_record_widths(self, tmp_path: Path) -> None:
        """Require complete source records before projecting supported position fields."""
        path = ArtifactFile(tmp_path / "positions.csv")
        path.write_text(",".join((*POSITION_COLUMNS, "quality")) + "\na,1,0,0,10,20,extra,surplus\n", encoding="utf-8")

        with pytest.raises(ReaderFormatError, match="header's width"):
            read_positions(path, "headered", context=_CONTEXT)

    @pytest.mark.parametrize("position_format", ["headerless", "headered"])
    def test_reads_schema_without_reordering_rows(self, tmp_path: Path, position_format: PositionFormat) -> None:
        """Preserve file order and unsigned grid types for both formats."""
        path = ArtifactFile(tmp_path / "positions.csv")
        header = ",".join(POSITION_COLUMNS) + "\n" if position_format == "headered" else ""
        path.write_text(header + _position_rows(), encoding="utf-8")

        result = read_positions(path, position_format, context=_CONTEXT)

        assert result.index.tolist() == ["b", "a", "extra"]
        assert result["in_tissue"].dtype == pd.ArrowDtype(pa.uint8())
        for column in ("array_row", "array_col"):
            assert result[column].dtype == pd.ArrowDtype(pa.uint64())
        assert result["array_row"].tolist() == [1, 0, 2]
        np.testing.assert_array_equal(result["pxl_col_in_fullres"], np.asarray([40.5, 20.0, 60.0]))

    def test_rejects_malformed_numeric_token(self, tmp_path: Path) -> None:
        """Report a token outside the declared integer type with the artifact context."""
        path = ArtifactFile(tmp_path / "positions.csv")
        path.write_text(",".join(POSITION_COLUMNS) + "\na,1,2.0,3,4,5\n")

        with pytest.raises(ReaderFormatError, match="malformed CSV") as caught:
            read_positions(path, "headered", context=_CONTEXT)

        assert caught.value.context is _CONTEXT
        assert caught.value.path == path

    def test_source_closes_on_success(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = ArtifactFile(tmp_path / "positions.csv")
        path.write_text("a,1,2,3,4,5\n")
        opened = mocker.spy(type(path), "open")

        read_positions(path, "headerless", context=_CONTEXT)

        assert opened.spy_return.closed

    @pytest.mark.parametrize("row", ["a,1,2,3,,5", "a,1,2,3,nan,5", "a\x00b,1,2,3,4,5"])
    def test_source_closes_on_parser_and_validation_failure(
        self, tmp_path: Path, row: str, mocker: MockerFixture
    ) -> None:
        path = ArtifactFile(tmp_path / "positions.csv")
        path.write_text(row + "\n")
        opened = mocker.spy(type(path), "open")

        with pytest.raises(ReaderFormatError):
            read_positions(path, "headerless", context=_CONTEXT)

        assert opened.spy_return.closed

    def test_rejects_missing_required_header_fields(self, tmp_path: Path) -> None:
        """Rejects missing required header fields."""
        path = ArtifactFile(tmp_path / "positions.csv")
        path.write_text("barcode,in_tissue,x\na,1,2\n", encoding="utf-8")

        with pytest.raises(ReaderFormatError, match="required columns"):
            read_positions(path, "headered", context=_CONTEXT)

    def test_source_failure_keeps_its_error_with_context(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "positions.csv")
        path.mkdir()

        with pytest.raises(IsADirectoryError) as caught:
            read_positions(path, "headered", context=_CONTEXT)

        assert any("tissue positions" in note for note in caught.value.__notes__)


class TestAlignPositions:
    """Never interpret a missing index as a valid last row."""

    def test_missing_barcode_precedes_tissue_check(self, tmp_path: Path) -> None:
        """A missing row must be reported even alongside a matched off-tissue spot."""
        path = ArtifactFile(tmp_path / "positions.csv")
        path.write_text(_position_rows())
        positions = read_positions(path, "headerless", context=_CONTEXT)

        with pytest.raises(ReaderFormatError, match=r"absent from tissue positions.*missing") as caught:
            align_positions(
                positions,
                pd.Index(["b", "missing"]),
                role="filtered",
                position_path=path,
                position_context=_CONTEXT,
                barcode_path=ArtifactFile(tmp_path / "barcodes.tsv"),
                count_context=ReaderErrorContext("visium", "count matrix", "2.1.0"),
            )

        assert caught.value.path == path
        assert caught.value.context == _CONTEXT
