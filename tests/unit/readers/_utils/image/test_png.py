"""Tests for PNG metadata inspection without pixel or ancillary-payload reads."""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING

import numpy as np
import pytest

from spatialdata_io.readers._utils.errors import RasterFormatError
from spatialdata_io.readers._utils.image import png as _png
from spatialdata_io.readers._utils.image.png import inspect_png_header

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture

    from spatialdata_io.readers._utils.image.raster import SampleColor

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", len(payload)) + kind + payload + b"\x00\x00\x00\x00"


def _write_png_header(
    path: Path,
    *,
    bit_depth: int = 8,
    color_type: int = 2,
    before_idat: bytes = b"",
) -> None:
    ihdr = struct.pack(">IIBBBBB", 5, 3, bit_depth, color_type, 0, 0, 0)
    path.write_bytes(_PNG_SIGNATURE + _png_chunk(b"IHDR", ihdr) + before_idat + _png_chunk(b"IDAT", b""))


class TestInspectPngHeader:
    """Validate exact decoder metadata from bounded pre-IDAT bytes."""

    @pytest.mark.parametrize(
        ("bit_depth", "color_type", "extra", "expected"),
        [
            (1, 0, b"", ((3, 5), None)),
            (16, 4, b"", ((3, 5, 2), None)),
            (8, 2, b"", ((3, 5, 3), "rgb")),
            (16, 6, b"", ((3, 5, 4), "rgba")),
            (8, 3, _png_chunk(b"PLTE", b"\x00\x00\x00"), ((3, 5, 3), "rgb")),
            (
                8,
                3,
                _png_chunk(b"PLTE", b"\x00\x00\x00") + _png_chunk(b"tRNS", b"\x00"),
                ((3, 5, 4), "rgba"),
            ),
        ],
    )
    def test_predicts_decoder_shape_dtype_and_declared_color(
        self,
        tmp_path: Path,
        bit_depth: int,
        color_type: int,
        extra: bytes,
        expected: tuple[tuple[int, ...], SampleColor | None],
    ) -> None:
        shape, color = expected
        path = tmp_path / "image.png"
        _write_png_header(path, bit_depth=bit_depth, color_type=color_type, before_idat=extra)

        metadata = inspect_png_header(path)

        assert metadata.shape == shape
        assert metadata.axes == ("y", "x", "s")[: len(shape)]
        assert metadata.dtype == np.dtype(np.uint16 if bit_depth == 16 else np.uint8)
        assert metadata.color == color

    @pytest.mark.parametrize(
        "payload",
        [
            b"not png",
            _PNG_SIGNATURE,
            _PNG_SIGNATURE + _png_chunk(b"IDAT", b""),
        ],
    )
    def test_rejects_missing_or_truncated_metadata(self, tmp_path: Path, payload: bytes) -> None:
        path = tmp_path / "image.png"
        path.write_bytes(payload)

        with pytest.raises(RasterFormatError):
            inspect_png_header(path)

    def test_rejects_invalid_palette_transparency(self, tmp_path: Path) -> None:
        path = tmp_path / "image.png"
        extra = _png_chunk(b"PLTE", b"\x00\x00\x00") + _png_chunk(b"tRNS", b"\x00\x01")
        _write_png_header(path, color_type=3, before_idat=extra)

        with pytest.raises(RasterFormatError, match="tRNS"):
            inspect_png_header(path)

    @pytest.mark.parametrize(
        ("bit_depth", "color_type", "extra", "match"),
        [
            (4, 2, b"", "unsupported color type"),
            (8, 3, b"", "no PLTE"),
            (8, 2, _png_chunk(b"PLTE", b""), "invalid PLTE"),
            (8, 3, _png_chunk(b"PLTE", bytes(3)) * 2, "invalid PLTE"),
            (8, 3, _png_chunk(b"tRNS", bytes(1)) + _png_chunk(b"PLTE", bytes(3)), "tRNS"),
            (8, 6, _png_chunk(b"tRNS", bytes(6)), "tRNS"),
            (8, 0, _png_chunk(b"PLTE", b"\x00\x00\x00"), "invalid PLTE"),
            (1, 3, _png_chunk(b"PLTE", b"\x00" * 9), "invalid PLTE"),
            (8, 2, _png_chunk(b"IHDR", b"x" * 13), "more than one IHDR"),
            (8, 2, _png_chunk(b"ABCD", b""), "unsupported critical chunk"),
            (8, 2, _png_chunk(b"1abc", b""), "invalid chunk type"),
            (8, 2, _png_chunk(b"abca", b""), "lowercase reserved"),
            (
                8,
                3,
                _png_chunk(b"PLTE", b"\x00\x00\x00") + _png_chunk(b"tRNS", b"\x00") + _png_chunk(b"tRNS", b"\x00"),
                "more than one tRNS",
            ),
        ],
    )
    def test_rejects_unsupported_or_duplicate_chunks(
        self,
        tmp_path: Path,
        bit_depth: int,
        color_type: int,
        extra: bytes,
        match: str,
    ) -> None:
        path = tmp_path / "invalid.png"
        _write_png_header(path, bit_depth=bit_depth, color_type=color_type, before_idat=extra)

        with pytest.raises(RasterFormatError, match=match):
            inspect_png_header(path)

    @pytest.mark.parametrize(
        ("ihdr", "match"),
        [
            (b"short", "IHDR chunk length"),
            (struct.pack(">IIBBBBB", 5, 3, 8, 2, 1, 0, 0), "unsupported IHDR methods"),
        ],
    )
    def test_rejects_invalid_ihdr(self, tmp_path: Path, ihdr: bytes, match: str) -> None:
        path = tmp_path / "invalid-ihdr.png"
        path.write_bytes(_PNG_SIGNATURE + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", b""))

        with pytest.raises(RasterFormatError, match=match):
            inspect_png_header(path)

    def test_rejects_iend_before_image_data(self, tmp_path: Path) -> None:
        path = tmp_path / "ended.png"
        ihdr = struct.pack(">IIBBBBB", 5, 3, 8, 2, 0, 0, 0)
        path.write_bytes(_PNG_SIGNATURE + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IEND", b""))

        with pytest.raises(RasterFormatError, match="ended before"):
            inspect_png_header(path)

    @pytest.mark.parametrize(
        ("color_type", "length", "shape", "color"), [(0, 2, (3, 5, 2), None), (2, 6, (3, 5, 4), "rgba")]
    )
    def test_predicts_alpha_channel_from_valid_transparency(
        self,
        tmp_path: Path,
        color_type: int,
        length: int,
        shape: tuple[int, ...],
        color: SampleColor | None,
    ) -> None:
        path = tmp_path / "transparent.png"
        _write_png_header(
            path,
            color_type=color_type,
            before_idat=_png_chunk(b"tRNS", bytes(length)),
        )

        metadata = inspect_png_header(path)

        assert metadata.shape == shape
        assert metadata.color == color

    def test_skips_ancillary_payloads(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = tmp_path / "metadata.png"
        extra = _png_chunk(b"PLTE", bytes(6)) + _png_chunk(b"tEXt", b"x" * 65536) + _png_chunk(b"tRNS", bytes(1))
        _write_png_header(path, color_type=3, before_idat=extra)
        reads = mocker.spy(_png, "read_exact")
        assert inspect_png_header(path).shape == (3, 5, 4)
        assert max(call.args[1] for call in reads.call_args_list) <= 13
