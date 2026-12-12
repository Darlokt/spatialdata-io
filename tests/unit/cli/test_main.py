"""Check which failures the shell entry point presents without a traceback."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from spatialdata_io import __main__
from spatialdata_io.readers._utils.errors import RasterFormatError

if TYPE_CHECKING:
    from pytest_mock import MockerFixture


def test_format_error_keeps_cause_and_artifact_note(mocker: MockerFixture, capsys: pytest.CaptureFixture[str]) -> None:
    failure = RasterFormatError("Invalid image grid")
    failure.add_note("while reading slide.tif")
    cause = ValueError("Missing axis Y")
    cause.add_note("while reading slide.tif")
    failure.__cause__ = cause
    mocker.patch.object(__main__, "cli", side_effect=failure)

    with pytest.raises(SystemExit) as caught:
        __main__.main()

    assert caught.value.code == 1
    assert caught.value.__cause__ is failure
    output = capsys.readouterr()
    assert not output.out
    assert output.err.splitlines() == ["Error: Invalid image grid", "while reading slide.tif", "Missing axis Y"]


def test_unexpected_error_retains_its_traceback(mocker: MockerFixture) -> None:
    def fail() -> None:
        message = "unexpected failure"
        raise ValueError(message)

    mocker.patch.object(__main__, "cli", side_effect=fail)
    with pytest.raises(ValueError, match="unexpected failure") as caught:
        __main__.main()
    assert caught.traceback[-1].name == "fail"
