"""Physical CSV records parsed by Arrow."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.csv as pacsv
import pytest

from spatialdata_io.readers._utils.csv import records as records_module
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture

_CONTEXT = ReaderErrorContext("test", "transcripts")
_HEADER = ("id", "gene", "x")


class TestPairedQuotes:
    @pytest.mark.parametrize(
        "block",
        [
            b"",
            b"a,b\n",
            b'"a",b\n"c"\n',
            b'"a\nb"\n',
            b'x\n\n"y""z",1\r\n',
            b'"\n"\n',
            b'a"b"c"\nd"',
            b'"x"\n"y',
            b'\n"""\n"\n',
        ],
    )
    @pytest.mark.parametrize("slice_bytes", [1, 2, 3, 5, 1024 * 1024])
    def test_matches_per_line_quote_parity_across_slices(
        self, mocker: MockerFixture, block: bytes, slice_bytes: int
    ) -> None:
        mocker.patch.object(records_module, "_QUOTE_SLICE_BYTES", slice_bytes)

        expected = all(line.count(b'"') % 2 == 0 for line in block.split(b"\n"))

        assert records_module._paired_quotes(block) is expected


class TestCsvDataBuffer:
    def test_borrows_unmodified_record_buffer(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "records")
        payload = bytearray(b'"a",0\r\n"b""c",1\n')
        assert records_module._csv_data_buffer(payload, context=_CONTEXT, path=path) is payload

    def test_preserves_initial_literal_bom_in_decoded_records(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "records")
        payload = bytearray("\ufeffA,42\n".encode())
        records = records_module._csv_data_buffer(payload, context=_CONTEXT, path=path)
        table = pacsv.read_csv(pa.py_buffer(records), read_options=pacsv.ReadOptions(column_names=["target", "id"]))
        assert table["target"].to_pylist() == ["\ufeffA"]
        assert payload.decode() == "\ufeffA,42\n"

    @pytest.mark.parametrize(
        ("payload", "found"),
        [(b'"a"\n"b\nc"\n', "odd number of double quotes"), (b"1\r2\n", "bare carriage return")],
    )
    def test_malformed_encoded_payload_names_the_source(self, tmp_path: Path, payload: bytes, found: str) -> None:
        path = ArtifactFile(tmp_path / "transcripts.csv.gz")
        with pytest.raises(ReaderFormatError, match=found) as caught:
            records_module._csv_data_buffer(bytearray(payload), context=_CONTEXT, path=path)
        assert caught.value.context == _CONTEXT
        assert caught.value.path == path


class TestParserBlockSize:
    @pytest.mark.parametrize("ending", [b"", b"\n", b"\r\n"])
    def test_longest_record_or_default(self, ending: bytes, mocker: MockerFixture) -> None:
        mocker.patch.object(records_module, "_ARROW_BLOCK_BYTES", 8)
        for length in range(25):
            rows = [b"1", b"A" * length, b"", b"B" * (24 - length), b"CC"]
            records = b"\n".join(rows) + ending
            assert records_module._parser_block_size(records) == max(
                8, *(len(row) for row in records.splitlines(keepends=True))
            )


class TestParseCsvRecords:
    @pytest.mark.parametrize("record", [b"1,A,0\n", b"1,A\n", b"1,\xff,0\n"])
    def test_owned_buffer_closes_on_success_and_parse_failure(
        self, tmp_path: Path, mocker: MockerFixture, record: bytes
    ) -> None:
        owner = pa.BufferReader(record)
        mocker.patch.object(records_module.pa, "BufferReader", return_value=owner)
        path = ArtifactFile(tmp_path / "transcripts.csv")
        schema = pa.schema([(name, pa.string()) for name in _HEADER])

        if record == b"1,A,0\n":
            result = records_module.parse_csv_records(
                record, header=_HEADER, schema=schema, context=_CONTEXT, path=path
            )
            assert result["gene"].tolist() == ["A"]
        else:
            with pytest.raises(ReaderFormatError):
                records_module.parse_csv_records(record, header=_HEADER, schema=schema, context=_CONTEXT, path=path)

        assert owner.closed

    def test_unrepresentable_parser_block_has_source_context(self, tmp_path: Path, mocker: MockerFixture) -> None:
        mocker.patch.object(records_module, "_parser_block_size", return_value=2**31)
        path = ArtifactFile(tmp_path / "points.csv")
        with pytest.raises(ReaderFormatError, match="Arrow parser block") as caught:
            records_module.parse_csv_records(
                b"0,A,0", header=_HEADER, schema=pa.schema({"id": pa.string()}), context=_CONTEXT, path=path
            )
        assert caught.value.path == path
