"""Tests for strict JSON-object metadata reading."""

from __future__ import annotations

import io
import sys
from json import JSONDecodeError
from pathlib import Path
from typing import TYPE_CHECKING, Self, cast, override

import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.metadata import json
from spatialdata_io.readers._utils.metadata.json import parse_json_object, read_json_object
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile, require_file

if TYPE_CHECKING:
    from collections.abc import Buffer
    from types import TracebackType

    from pytest_mock import MockerFixture


def _artifact(tmp_path: Path, payload: bytes) -> ArtifactFile:
    path = tmp_path / "metadata.json"
    path.write_bytes(payload)
    return require_file(path)


class _ManagedStream:
    def __init__(
        self,
        payload: bytes,
        *,
        read_error: OSError | None = None,
        close_error: OSError | None = None,
    ) -> None:
        self.payload = payload
        self.read_error = read_error
        self.close_error = close_error
        self.read_sizes: list[int] = []
        self.close_attempted = False
        self.closed = False

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        self.close_attempted = True
        if self.close_error is not None:
            raise self.close_error
        self.closed = True

    def read(self, size: int = -1) -> bytes:
        self.read_sizes.append(size)
        if self.read_error is not None:
            raise self.read_error
        return self.payload if size < 0 else self.payload[:size]


class _ShortRawStream(io.RawIOBase):
    def __init__(self, payload: bytes, *, chunk_size: int) -> None:
        super().__init__()
        self._payload = payload
        self._chunk_size = chunk_size
        self._position = 0

    @override
    def readable(self) -> bool:
        return True

    @override
    def readinto(self, buffer: Buffer, /) -> int:
        if self._position == len(self._payload):
            return 0
        view = memoryview(buffer)
        count = min(len(view), self._chunk_size, len(self._payload) - self._position)
        view[:count] = self._payload[self._position : self._position + count]
        self._position += count
        return count


class TestReadJsonObject:
    def test_limit_counts_utf8_bytes_and_trailing_whitespace(self, tmp_path: Path) -> None:
        payload = '{"unit":"µm"}\r\n'.encode()
        path = _artifact(tmp_path, payload)
        assert read_json_object(path, max_bytes=len(payload)) == {"unit": "µm"}
        with pytest.raises(ReaderFormatError, match=f"at most {len(payload) - 1} bytes"):
            read_json_object(path, max_bytes=len(payload) - 1)

    def test_oversize_stops_before_decoding_and_closes(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = _artifact(tmp_path, b"")
        stream = _ManagedStream(b"\xff" * 100)
        mocker.patch.object(Path, "open", autospec=True, return_value=stream)
        with pytest.raises(ReaderFormatError, match="oversized"):
            read_json_object(path, max_bytes=8)
        assert stream.read_sizes == [9]
        assert stream.closed

    def test_negative_limit_cannot_trigger_unbounded_read(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="max_bytes"):
            read_json_object(ArtifactFile(tmp_path / "missing"), max_bytes=-2)

    def test_short_raw_reads_are_consumed_and_closed(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = ArtifactFile(tmp_path / "metadata.json")
        raw = _ShortRawStream(b'{"unit":"\xc2\xb5m"}', chunk_size=1)
        buffered = io.BufferedReader(raw, buffer_size=2)
        mocker.patch.object(Path, "open", autospec=True, return_value=buffered)
        assert read_json_object(path, max_bytes=32) == {"unit": "µm"}
        assert raw.closed

    def test_returns_owned_plain_nested_objects(self, tmp_path: Path) -> None:
        path = _artifact(tmp_path, b'{"outer":{"items":[{"value":1}]},"flag":true,"missing":null}')

        first = read_json_object(path)
        second = read_json_object(path)

        assert type(first) is dict
        assert type(first["outer"]) is dict
        assert first == second
        assert first is not second
        first_outer = cast("dict[str, object]", first["outer"])
        second_outer = cast("dict[str, object]", second["outer"])
        assert first_outer is not second_outer
        first_outer["new"] = "owned"
        assert "new" not in second_outer

    def test_uses_one_owned_stream_without_path_revalidation(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = ArtifactFile(tmp_path / "metadata.json")
        stream = _ManagedStream(b"{}")
        open_file = mocker.patch.object(Path, "open", autospec=True, return_value=stream)
        resolve = mocker.patch.object(Path, "resolve", autospec=True)
        stat = mocker.patch.object(Path, "stat", autospec=True)
        is_file = mocker.patch.object(Path, "is_file", autospec=True)

        assert read_json_object(path) == {}

        open_file.assert_called_once_with(path, "rb")
        resolve.assert_not_called()
        stat.assert_not_called()
        is_file.assert_not_called()
        assert stream.read_sizes == [-1]
        assert stream.close_attempted
        assert stream.closed

    def test_malformed_file_reports_location_and_closes(self, tmp_path: Path, mocker: MockerFixture) -> None:
        stream = io.BytesIO(b"{")
        mocker.patch.object(Path, "open", return_value=stream)
        with pytest.raises(ReaderFormatError, match="line 1, column 2") as raised:
            read_json_object(ArtifactFile(tmp_path / "metadata.json"))

        assert isinstance(raised.value.__cause__, JSONDecodeError)
        assert stream.closed

    @pytest.mark.parametrize("stage", ["open", "read", "close"])
    def test_preserves_io_failures(
        self,
        tmp_path: Path,
        mocker: MockerFixture,
        stage: str,
    ) -> None:
        path = ArtifactFile(tmp_path / "metadata.json")
        cause = RuntimeError("underlying cause")
        error = PermissionError(f"{stage} failed")
        error.__cause__ = cause
        stream = _ManagedStream(
            b"{}",
            read_error=error if stage == "read" else None,
            close_error=error if stage == "close" else None,
        )
        if stage == "open":
            mocker.patch.object(Path, "open", autospec=True, side_effect=error)
        else:
            mocker.patch.object(Path, "open", autospec=True, return_value=stream)

        with pytest.raises(PermissionError) as raised:
            read_json_object(path, max_bytes=8)

        assert raised.value is error
        assert raised.value.__cause__ is cause
        assert raised.value.__traceback__ is not None
        if stage != "open":
            assert stream.close_attempted
        if stage == "read":
            assert stream.closed


class TestParseJsonObject:
    """Apply the strict object contract to text and bytes embedded in another container."""

    def test_returns_owned_object(self) -> None:
        assert parse_json_object('{"a": [1, {"b": 2.5}]}') == {"a": [1, {"b": 2.5}]}

    @pytest.mark.parametrize("payload", [b"", b"{} trailing", "{}".encode("utf-8-sig")])
    def test_rejects_empty_malformed_and_bom_documents(self, payload: bytes) -> None:
        with pytest.raises(ReaderFormatError, match="malformed JSON") as raised:
            parse_json_object(payload)

        assert isinstance(raised.value.__cause__, JSONDecodeError)

    @pytest.mark.parametrize("payload", [b'{"value":"\xff"}', "{}".encode("utf-16"), "{}".encode("utf-32")])
    def test_rejects_invalid_utf8_with_decoder_cause(self, payload: bytes) -> None:
        with pytest.raises(ReaderFormatError, match="not valid UTF-8") as raised:
            parse_json_object(payload)

        assert isinstance(raised.value.__cause__, UnicodeDecodeError)

    @pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
    def test_rejects_nonstandard_nonfinite_constants(self, token: str) -> None:
        payload = f'{{"value":{token}}}'.encode()
        with pytest.raises(ReaderFormatError, match="nonstandard non-finite") as raised:
            parse_json_object(payload)

        assert isinstance(raised.value.__cause__, ValueError)

    @pytest.mark.parametrize("token", ["1e400", "-1e400"])
    def test_rejects_finite_token_overflow(self, token: str) -> None:
        payload = f'{{"value":{token}}}'.encode()
        with pytest.raises(ReaderFormatError, match="finite float range") as raised:
            parse_json_object(payload)

        assert isinstance(raised.value.__cause__, ValueError)

    @pytest.mark.parametrize("token", ["1" + "0" * 400, "-1" + "0" * 400])
    def test_rejects_integers_beyond_the_float_range(self, token: str) -> None:
        payload = f'{{"value":{token}}}'.encode()
        with pytest.raises(ReaderFormatError, match="finite float range") as raised:
            parse_json_object(payload)

        assert isinstance(raised.value.__cause__, ValueError)

    def test_keeps_exact_large_integers_within_the_float_range(self) -> None:
        payload = b'{"value":9007199254740993}'
        assert parse_json_object(payload) == {"value": 2**53 + 1}

    @pytest.mark.skipif(not sys.get_int_max_str_digits(), reason="Python's integer conversion limit is disabled")
    def test_translates_integer_conversion_limit(self) -> None:
        digits = "1" * (sys.get_int_max_str_digits() + 1)
        with pytest.raises(ReaderFormatError, match="numeric") as raised:
            parse_json_object('{"value":' + digits + "}")
        assert isinstance(raised.value.__cause__, ValueError)

    def test_translates_nesting_limit(self, mocker: MockerFixture) -> None:
        failure = RecursionError()
        mocker.patch.object(json.json, "loads", side_effect=failure)
        with pytest.raises(ReaderFormatError, match="nesting") as raised:
            parse_json_object("{}")
        assert raised.value.__cause__ is failure

    def test_does_not_hide_memory_error(self, mocker: MockerFixture) -> None:
        failure = MemoryError("allocation failed")
        mocker.patch.object(json.json, "loads", side_effect=failure)
        with pytest.raises(MemoryError) as raised:
            parse_json_object("{}")
        assert raised.value is failure

    @pytest.mark.parametrize(
        "payload",
        [
            b'{"name":1,"name":2}',
            b'{"outer":{"name":1,"name":2}}',
            b'{"items":[{"name":1,"name":2}]}',
            b'{"name":1,"\\u006eame":2}',
        ],
    )
    def test_rejects_duplicate_decoded_names_at_every_nesting_position(self, payload: bytes) -> None:
        with pytest.raises(ReaderFormatError, match="duplicate object name") as raised:
            parse_json_object(payload)

        assert isinstance(raised.value.__cause__, ValueError)

    @pytest.mark.parametrize(
        ("payload", "kind"),
        [
            (b"[]", "array"),
            (b'"value"', "string"),
            (b"1", "number"),
            (b"1.5", "number"),
            (b"true", "boolean"),
            (b"null", "null"),
        ],
    )
    def test_rejects_every_non_object_root_family(self, payload: bytes, kind: str) -> None:
        with pytest.raises(ReaderFormatError, match=f"top-level JSON {kind}") as raised:
            parse_json_object(payload)

        assert raised.value.__cause__ is None
