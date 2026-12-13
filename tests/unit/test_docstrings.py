"""Guard against passing example tests that never exercise the documented operation."""

from __future__ import annotations

import pytest

from tests.integration._docstrings import check_docstring


def _example() -> bool:
    return True


def test_wrong_function() -> None:
    with pytest.raises(AssertionError, match="test_docstring_image is testing _example"):
        check_docstring("test_docstring_image", _example)


@pytest.mark.parametrize(
    ("docstring", "error"),
    [
        ("No Python here.", "No examples"),
        (">>> from tests.unit.test_docstrings import _example", "No expected output"),
        (">>> from tests.unit.test_docstrings import _example\n>>> 42\n42", "No example calls"),
        (">>> _example()  # doctest: +SKIP\nTrue", "Skipped statement"),
        (">>> _example()\nTrue", "NameError"),
        (">>> from tests.unit.test_docstrings import _example\n>>> _example()\n1", "Expected:"),
    ],
)
def test_invalid_example(monkeypatch: pytest.MonkeyPatch, docstring: str, error: str) -> None:
    monkeypatch.setattr(_example, "__doc__", docstring)
    with pytest.raises(AssertionError, match=error):
        check_docstring("test_docstring__example", _example)
