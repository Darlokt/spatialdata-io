"""Run each API example in its own temporary dataset directory."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests.integration._docstrings import check_docstring

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from anndata import AnnData
    from spatialdata import SpatialData

    from tests.integration._docstrings import RunDocstring


pytest.register_assert_rewrite("tests.integration._coordinates", "tests.integration._elements")


@pytest.fixture
def run_docstring(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[RunDocstring]:
    monkeypatch.chdir(tmp_path)
    called = False

    def run(function: Callable[..., object], **inputs: AnnData | SpatialData) -> None:
        nonlocal called
        called = True
        check_docstring(request.node.name, function, **inputs)

    yield run
    assert called, f"{request.node.name} did not run its docstring"
