"""Arrow header parsing from owned files and borrowed streams."""

from __future__ import annotations

import gzip
import io
from typing import TYPE_CHECKING

import pyarrow as pa
import pytest

from spatialdata_io.readers._utils.csv import header as header_module
from spatialdata_io.readers._utils.csv.header import csv_header
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


def _file(tmp_path: Path, payload: bytes) -> ArtifactFile:
    path = ArtifactFile(tmp_path / "cells.csv")
    path.write_bytes(payload)
    return path


class TestCsvHeader:
    def test_limit_counts_decompressed_bom_names_and_line_ending(self, tmp_path: Path) -> None:
        line = '\ufeff"µ,m",n\r\n'.encode()
        path = _file(tmp_path, gzip.compress(line + b"1,2\n"))
        assert csv_header(path, compressed=True, max_bytes=len(line)) == ("µ,m", "n")
        with pytest.raises(ReaderFormatError, match=f"at most {len(line) - 1} bytes"):
            csv_header(path, compressed=True, max_bytes=len(line) - 1)

    @pytest.mark.parametrize("line", [b"\xff" * 100, b"abc\r\n", b"abcd\r\n"])
    def test_limit_stops_after_one_extra_byte(self, line: bytes) -> None:
        with io.BytesIO(line) as source:
            with pytest.raises(ReaderFormatError, match="at most 4 bytes"):
                csv_header(source, max_bytes=4)
            assert source.tell() == 5

    def test_negative_limit_cannot_trigger_unbounded_read(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="max_bytes"):
            csv_header(tmp_path / "missing", max_bytes=-2)

    def test_opens_selected_gzip_encoding_on_suffixless_path(self, tmp_path: Path) -> None:
        path = tmp_path / "payload"
        path.write_bytes(gzip.compress(b"id,targ") + gzip.compress(b"et\n1,A\n"))
        assert csv_header(path, compressed=True) == ("id", "target")

    def test_rejects_corruption_in_selected_gzip_stream(self, tmp_path: Path) -> None:
        path = _file(tmp_path, b"not-gzip")
        with pytest.raises(ReaderFormatError, match="invalid gzip"):
            csv_header(path, compressed=True)

    def test_malformed_cr_only_file_has_bounded_header_read(self) -> None:
        with io.BytesIO(b"a,b\r" + b"1,2\r" * 1_000_000) as source:
            with pytest.raises(ReaderFormatError, match="LF or CRLF"):
                csv_header(source)
            assert source.tell() <= 64 * 1024 + 1

    def test_crlf_across_header_read_boundary(self) -> None:
        name = "a" * (64 * 1024 - 1)
        with io.BytesIO(name.encode() + b"\r\nvalue\r\n") as source:
            assert csv_header(source, max_bytes=len(name) + 2) == (name,)
            assert source.readline() == b"value\r\n"

    @pytest.mark.parametrize("size", [1024 * 1024 - 1, 1024 * 1024, 1024 * 1024 + 1])
    def test_wide_header_and_following_records(self, size: int) -> None:
        name = "a" * (size - 1)
        with io.BytesIO(name.encode() + b"\nvalue\n") as source:
            assert csv_header(source) == (name,)
            assert source.readline() == b"value\n"

    def test_header_exceeding_parser_block_limit_stops_reading(self, mocker: MockerFixture) -> None:
        mocker.patch.object(header_module, "_HEADER_READ_BYTES", 4)
        mocker.patch.object(header_module, "_MAX_ARROW_BLOCK_BYTES", 8)

        with io.BytesIO(b"a" * 32) as source:
            with pytest.raises(ReaderFormatError, match="a header fitting an Arrow parser block"):
                csv_header(source)

            assert source.tell() == 9

    @pytest.mark.parametrize(
        ("payload", "expected"),
        [
            (b"a,b,c\n1,2,3\n", ("a", "b", "c")),
            (b"\xef\xbb\xbfa,b\r\n1,2\r\n", ("a", "b")),
            (b'"x,y","q""q",,b\n', ("x,y", 'q"q', "", "b")),
        ],
    )
    def test_reads_names_with_arrow_grammar(self, tmp_path: Path, payload: bytes, expected: tuple[str, ...]) -> None:
        assert csv_header(_file(tmp_path, payload)) == expected

    def test_reads_only_the_first_line_of_a_stream(self, tmp_path: Path) -> None:
        path = tmp_path / "cells.csv.gz"
        path.write_bytes(gzip.compress(b"a,b\n1,2\n"))
        with gzip.open(path, "rb") as source:
            assert csv_header(source) == ("a", "b")
            assert source.read() == b"1,2\n"

    def test_named_tsv_header_from_a_borrowed_stream(self) -> None:
        payload = b'"gene\tlabel"\t"q""q"\tcomma,name\nunread record\n'
        with io.BytesIO(payload) as source:
            header = csv_header(source, delimiter="\t")
            assert header == ("gene\tlabel", 'q"q', "comma,name")
            assert not source.closed
            assert source.read() == b"unread record\n"

    def test_reports_duplicate_names(self) -> None:
        with pytest.raises(ReaderFormatError) as caught:
            csv_header(io.BytesIO(b"spot_id,area,spot_id,tag,area\n"))
        assert "spot_id" in str(caught.value)
        assert "area" in str(caught.value)

    @pytest.mark.parametrize(
        ("payload", "cause"),
        [
            (b"", pa.ArrowInvalid),
            (b"a,b", pa.ArrowInvalid),
            (b'"a\nb",c\n', pa.ArrowInvalid),
            (b"a,\xff\n", UnicodeDecodeError),
        ],
        ids=["empty", "no-newline", "multiline", "invalid-utf8"],
    )
    def test_preserves_parser_cause(self, payload: bytes, cause: type[Exception]) -> None:
        with pytest.raises(ReaderFormatError) as raised:
            csv_header(io.BytesIO(payload))
        assert isinstance(raised.value.__cause__, cause)

    def test_preserves_open_failure(self, tmp_path: Path) -> None:
        path = tmp_path / "missing.csv"
        with pytest.raises(FileNotFoundError) as caught:
            csv_header(path)
        assert caught.value.filename == str(path)

    def test_leaves_borrowed_stream_open_on_failure(self, mocker: MockerFixture) -> None:
        failure = OSError(5, "read failed")
        with io.BytesIO() as source:
            mocker.patch.object(source, "readline", side_effect=failure)
            with pytest.raises(OSError, check=lambda error: error is failure):
                csv_header(source)

            assert not source.closed
