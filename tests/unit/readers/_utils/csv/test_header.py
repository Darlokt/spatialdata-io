"""Arrow header parsing and Arrow CSV errors with reader context."""

from __future__ import annotations

import gzip
import io
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.csv as pacsv
import pytest

from spatialdata_io.readers._utils.csv import header as header_module
from spatialdata_io.readers._utils.csv.header import csv_errors, csv_header
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture

_CONTEXT = ReaderErrorContext("test", "cells")


def _file(tmp_path: Path, payload: bytes) -> ArtifactFile:
    path = ArtifactFile(tmp_path / "cells.csv")
    path.write_bytes(payload)
    return path


class TestCsvHeader:
    def test_opens_selected_gzip_encoding_on_suffixless_path(self, tmp_path: Path) -> None:
        path = tmp_path / "payload"
        path.write_bytes(gzip.compress(b"id,targ") + gzip.compress(b"et\n1,A\n"))
        assert csv_header(path, context=_CONTEXT, compressed=True) == ("id", "target")

    def test_selected_gzip_corruption_has_artifact_context(self, tmp_path: Path) -> None:
        path = _file(tmp_path, b"not-gzip")
        with pytest.raises(ReaderFormatError, match="invalid gzip") as caught:
            csv_header(path, context=_CONTEXT, compressed=True)
        assert caught.value.path == path
        assert caught.value.context == _CONTEXT

    def test_malformed_cr_only_file_has_bounded_header_read(self, tmp_path: Path) -> None:
        with io.BytesIO(b"a,b\r" + b"1,2\r" * 1_000_000) as source:
            with pytest.raises(ReaderFormatError, match="LF or CRLF"):
                csv_header(tmp_path / "table.csv", source=source, context=_CONTEXT)
            assert source.tell() <= 64 * 1024 + 1

    def test_crlf_across_header_read_boundary(self, tmp_path: Path) -> None:
        name = "a" * (64 * 1024 - 1)
        with io.BytesIO(name.encode() + b"\r\nvalue\r\n") as source:
            assert csv_header(tmp_path / "table.csv", source=source, context=_CONTEXT) == (name,)
            assert source.readline() == b"value\r\n"

    @pytest.mark.parametrize("size", [1024 * 1024 - 1, 1024 * 1024, 1024 * 1024 + 1])
    def test_wide_header_and_following_records(self, tmp_path: Path, size: int) -> None:
        name = "a" * (size - 1)
        with io.BytesIO(name.encode() + b"\nvalue\n") as source:
            assert csv_header(tmp_path / "table.csv", source=source, context=_CONTEXT) == (name,)
            assert source.readline() == b"value\n"

    def test_header_exceeding_parser_block_limit_stops_reading(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = tmp_path / "table.csv"
        mocker.patch.object(header_module, "_HEADER_READ_BYTES", 4)
        mocker.patch.object(header_module, "_MAX_ARROW_BLOCK_BYTES", 8)

        with io.BytesIO(b"a" * 32) as source:
            with pytest.raises(ReaderFormatError, match="a header fitting an Arrow parser block") as caught:
                csv_header(path, source=source, context=_CONTEXT)

            assert source.tell() == 12
            assert caught.value.context == _CONTEXT
            assert caught.value.path == path

    @pytest.mark.parametrize(
        ("payload", "expected"),
        [
            (b"a,b,c\n1,2,3\n", ("a", "b", "c")),
            (b"\xef\xbb\xbfa,b\r\n1,2\r\n", ("a", "b")),
            (b'"x,y","q""q",,b\n', ("x,y", 'q"q', "", "b")),
        ],
    )
    def test_reads_names_with_arrow_grammar(self, tmp_path: Path, payload: bytes, expected: tuple[str, ...]) -> None:
        assert csv_header(_file(tmp_path, payload), context=_CONTEXT) == expected

    def test_reads_only_the_first_line_of_a_stream(self, tmp_path: Path) -> None:
        path = tmp_path / "cells.csv.gz"
        path.write_bytes(gzip.compress(b"a,b\n1,2\n"))
        with gzip.open(path, "rb") as source:
            assert csv_header(path, context=_CONTEXT, source=source) == ("a", "b")
            assert source.read() == b"1,2\n"

    def test_named_tsv_header_from_a_borrowed_stream(self, tmp_path: Path) -> None:
        payload = b'"gene\tlabel"\t"q""q"\tcomma,name\nunread record\n'
        with io.BytesIO(payload) as source:
            header = csv_header(tmp_path / "features.tsv", context=_CONTEXT, source=source, delimiter="\t")
            assert header == ("gene\tlabel", 'q"q', "comma,name")
            assert not source.closed
            assert source.read() == b"unread record\n"

    @pytest.mark.parametrize(
        ("payload", "found"),
        [
            (b"a,b,a,c,b\n", r"repeated column names \['a', 'b'\]"),
            (b"", r"malformed CSV \(Empty CSV file\)"),
            (b"a,b", r"malformed CSV \(CSV parse error: Empty CSV file or block"),
            (b'"a\nb",c\n', r"malformed CSV \(CSV parse error: Empty CSV file or block"),
            (b"a,\xff\n", r"malformed CSV \('utf-8' codec can't decode byte 0xff"),
        ],
    )
    def test_rejects_unusable_headers_with_context(self, tmp_path: Path, payload: bytes, found: str) -> None:
        path = _file(tmp_path, payload)
        with pytest.raises(ReaderFormatError, match=found) as raised:
            csv_header(path, context=_CONTEXT)

        assert raised.value.context == _CONTEXT
        assert raised.value.path == path

    def test_names_the_artifact_of_an_unreadable_file(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = _file(tmp_path, b"a\n")
        mocker.patch.object(type(path), "open", side_effect=PermissionError(13, "denied"))
        with pytest.raises(PermissionError) as raised:
            csv_header(path, context=_CONTEXT)

        assert raised.value.__notes__ == [f"While handling {_CONTEXT.describe(path=path)}."]

    def test_stream_failures_keep_context_and_caller_ownership(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = tmp_path / "cells.csv.gz"
        with io.BytesIO() as source:
            mocker.patch.object(source, "readline", side_effect=OSError(5, "read failed"))
            with pytest.raises(OSError, match="read failed") as raised:
                csv_header(path, context=_CONTEXT, source=source)

            assert not source.closed
            assert raised.value.__notes__ == [f"While handling {_CONTEXT.describe(path=path)}."]


class TestCsvErrors:
    @pytest.mark.parametrize(
        ("payload", "found"),
        [
            (b"a,b\n1\n", "Expected 2 columns, got 1"),
            (b"a,b\n1,-1\n", "CSV conversion error to uint64: invalid value '-1'"),
            (b"a,b\n\xff,1\n", "invalid UTF8 data"),
        ],
    )
    def test_reports_arrow_failures_as_reader_errors(self, tmp_path: Path, payload: bytes, found: str) -> None:
        path = _file(tmp_path, payload)
        options = pacsv.ConvertOptions(column_types={"a": pa.string(), "b": pa.uint64()}, null_values=[])
        with pytest.raises(ReaderFormatError, match=found) as raised, csv_errors(context=_CONTEXT, path=path):
            pacsv.read_csv(path, convert_options=options)

        assert raised.value.context == _CONTEXT
        assert raised.value.path == path
        assert isinstance(raised.value.__cause__, pa.ArrowInvalid)

    def test_passes_other_errors_and_results_through(self, tmp_path: Path) -> None:
        path = _file(tmp_path, b"a\n1\n")
        with csv_errors(context=_CONTEXT, path=path):
            table = pacsv.read_csv(io.BytesIO(path.read_bytes()))
        assert table.column("a").to_pylist() == [1]
        unrelated = KeyError("a")
        with pytest.raises(KeyError) as raised, csv_errors(context=_CONTEXT, path=path):
            raise unrelated
        assert raised.value is unrelated
