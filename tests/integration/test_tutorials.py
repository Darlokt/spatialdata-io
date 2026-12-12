"""Run each getting-started tutorial in an empty working directory."""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

import pytest
from spatialdata import SpatialData
from spatialdata.models import get_table_keys

from tests.integration._guides import run_guide

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


@pytest.mark.generic
def test_first_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.chdir(tmp_path)
    run_guide("user/first-image.md", {})

    assert capsys.readouterr().out.splitlines() == ["('c', 'y', 'x') (2, 3, 4)", "[4, 5, 6, 7]"]


@pytest.mark.xenium
def test_first_conversion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    require_test_dataset: Callable[[str], Path],
) -> None:
    shutil.copytree(require_test_dataset("xenium_prime_mouse_ileum"), tmp_path / "mouse-ileum")
    monkeypatch.chdir(tmp_path)
    namespace: dict[str, object] = {}
    run_guide("user/first-conversion.md", namespace)

    lines = capsys.readouterr().out.splitlines()
    assert lines[:3] == ["(23, 5006)", "['cell_labels']", "('c', 'y', 'x')"]
    assert lines[-2:] == ["(23, 5006)", "['cell_labels', 'nucleus_labels']"]
    restored = namespace["restored"]
    assert isinstance(restored, SpatialData)
    assert get_table_keys(restored.tables["table"]) == ("cell_labels", "region", "label_id")
