"""Tests for shared private reader errors."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import FunctionType
from typing import TYPE_CHECKING

import pytest

import spatialdata_io
from spatialdata_io.readers._utils import errors
from spatialdata_io.readers._utils.errors import (
    RasterFormatError,
    ReaderFormatError,
    warn_user,
)

if TYPE_CHECKING:
    from collections.abc import Callable

_PACKAGE_DIRECTORY = Path(spatialdata_io.__file__).parent


def _line(offset: int) -> int:
    """Return the caller's current line number plus ``offset``."""
    return sys._getframe(1).f_lineno + offset


def _emit(message: str) -> None:
    warn_user(message)


def _relay(callback: Callable[[str], None], message: str) -> None:
    callback(message)


def _relocated(function: FunctionType, filename: Path) -> FunctionType:
    """Return ``function`` with its frames reported under ``filename``."""
    return FunctionType(function.__code__.replace(co_filename=str(filename)), function.__globals__)


class TestWarnUser:
    def test_emits_the_message_unchanged_as_a_user_warning_at_the_caller(self) -> None:
        message = "reader: {braces}, %s and 'quotes' are kept."

        line = _line(2)
        with pytest.warns(UserWarning, match="reader") as caught:
            warn_user(message)

        assert [(warning.category, str(warning.message)) for warning in caught] == [(UserWarning, message)]
        assert (caught[0].filename, caught[0].lineno) == (__file__, line)

    def test_nested_package_frames_are_skipped(self) -> None:
        emit = _relocated(_emit, _PACKAGE_DIRECTORY / "readers" / "_emit.py")
        relay = _relocated(_relay, _PACKAGE_DIRECTORY / "readers" / "reader" / "_relay.py")

        line = _line(2)
        with pytest.warns(UserWarning, match="nested") as caught:
            relay(emit, "reader: nested")

        assert (caught[0].filename, caught[0].lineno) == (__file__, line)

    def test_the_first_frame_outside_the_package_is_named(self) -> None:
        emit = _relocated(_emit, _PACKAGE_DIRECTORY / "_emit.py")
        relay = _relocated(_relay, _PACKAGE_DIRECTORY / "_relay.py")

        def callback(message: str) -> None:
            emit(message)

        with pytest.warns(UserWarning, match="callback") as caught:
            relay(callback, "reader: through a callback")

        assert (caught[0].filename, caught[0].lineno) == (__file__, callback.__code__.co_firstlineno + 1)

    def test_a_sibling_directory_sharing_the_package_name_is_outside(self) -> None:
        sibling = Path(f"{_PACKAGE_DIRECTORY}_extension") / "_emit.py"
        emit = _relocated(_emit, sibling)

        with pytest.warns(UserWarning, match="sibling") as caught:
            emit("reader: sibling")

        assert f"{_PACKAGE_DIRECTORY}{os.sep}" == errors._PACKAGE_PREFIX
        assert caught[0].filename == str(sibling)


def test_format_errors_can_be_handled_independently() -> None:
    assert issubclass(ReaderFormatError, ValueError)
    assert issubclass(RasterFormatError, ValueError)
    assert not issubclass(ReaderFormatError, RasterFormatError)
    assert not issubclass(RasterFormatError, ReaderFormatError)


def test_reading_preserves_the_original_failure(tmp_path: Path) -> None:
    original = ValueError("failure")
    original.add_note("upstream detail")

    def fail() -> None:
        raise original

    with (
        pytest.raises(ValueError, match="failure") as caught,
        errors.reading(errors.SourceIdentity("visium", "scale factors", "2.1"), tmp_path),
    ):
        fail()

    assert caught.value is original
    assert caught.traceback[-1].name == "fail"
    assert "upstream detail" in original.__notes__
    assert any("scale factors" in note and "2.1" in note and str(tmp_path) in note for note in original.__notes__)
