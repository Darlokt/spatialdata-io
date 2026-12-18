"""Check which failures the shell entry point presents without a traceback."""

from __future__ import annotations

import errno
from typing import TYPE_CHECKING

import pytest

from spatialdata_io import __main__
from spatialdata_io.readers._utils.errors import RasterFormatError, ReaderFormatError

if TYPE_CHECKING:
    from pytest_mock import MockerFixture


def _run_failure(failure: Exception, mocker: MockerFixture, capsys: pytest.CaptureFixture[str]) -> str:
    mocker.patch.object(__main__, "cli", side_effect=failure)

    with pytest.raises(SystemExit) as caught:
        __main__.main()

    assert caught.value.code == 1
    assert caught.value.__cause__ is failure
    output = capsys.readouterr()
    assert not output.out
    assert "Traceback" not in output.err
    return output.err


def test_reader_error_reports_parser_detail_once(mocker: MockerFixture, capsys: pytest.CaptureFixture[str]) -> None:
    cause = ValueError("invalid number in row 3")
    failure = ReaderFormatError(f"Malformed CSV ({cause})")
    failure.__cause__ = cause
    failure.add_note("Reading tissue positions from spots.csv")

    output = _run_failure(failure, mocker, capsys)

    assert str(failure) in output
    assert output.count(str(cause)) == 1
    assert output.count("spots.csv") == 1
    assert failure.__cause__ is cause


def test_raster_error_includes_decoder_detail(mocker: MockerFixture, capsys: pytest.CaptureFixture[str]) -> None:
    failure = RasterFormatError("Invalid image grid")
    failure.add_note("while reading slide.tif")
    cause = ValueError("Missing axis Y")
    cause.add_note("while reading slide.tif")
    failure.__cause__ = cause

    output = _run_failure(failure, mocker, capsys)

    assert str(failure) in output
    assert output.count(str(cause)) == 1
    assert output.count("slide.tif") == 1


def test_missing_file_preserves_distinct_component(mocker: MockerFixture, capsys: pytest.CaptureFixture[str]) -> None:
    failure = FileNotFoundError(errno.ENOENT, "Missing input", "staged.csv")
    failure.__cause__ = FileNotFoundError(errno.ENOENT, "Missing target", "original.csv")

    output = _run_failure(failure, mocker, capsys)

    assert "staged.csv" in output
    assert "original.csv" in output


def test_unexpected_error_retains_its_traceback(mocker: MockerFixture) -> None:
    def fail() -> None:
        message = "unexpected failure"
        raise ValueError(message)

    mocker.patch.object(__main__, "cli", side_effect=fail)
    with pytest.raises(ValueError, match="unexpected failure") as caught:
        __main__.main()
    assert caught.traceback[-1].name == "fail"
