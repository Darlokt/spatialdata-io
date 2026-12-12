"""Run each getting-started tutorial in an empty working directory."""

from __future__ import annotations

import shlex
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from scipy import sparse
from spatialdata import SpatialData
from spatialdata.models import get_table_keys

from spatialdata_io import __version__
from spatialdata_io._cli import cli
from tests.integration._guides import run_guide

if TYPE_CHECKING:
    from collections.abc import Callable

    from click.testing import CliRunner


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
    cells = restored.tables["table"]
    assert get_table_keys(cells) == ("cell_labels", "region", "label_id")
    assert cells.obs_names[0] == "akkfpngo-1"
    positions = cells.obsm["spatial"]
    assert isinstance(positions, np.ndarray)
    np.testing.assert_allclose(positions[0], [422.65, 287.56], atol=0.005)

    # Each follow-up starts in a fresh session with only the saved store available.
    (tmp_path / "mouse-ileum").rename(tmp_path / "offline")
    run_guide("user/tables.md", {})
    assert "['A1cf', 'A2m', 'Aatf', 'Abca1']" in capsys.readouterr().out.splitlines()
    run_guide("user/coordinates.md", {})
    assert capsys.readouterr().out.splitlines()[0] == "1353 1988 1 1"
    run_guide("user/rasters.md", {})
    assert capsys.readouterr().out.strip() == "(100, 100)"
    run_guide("user/troubleshooting.md", {})
    assert capsys.readouterr().out.splitlines()[-3:] == ["xenium", __version__, "5.0.0"]


@pytest.mark.cli
@pytest.mark.xenium
def test_reference_conversion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runner: CliRunner,
    require_test_dataset: Callable[[str], Path],
) -> None:
    shutil.copytree(require_test_dataset("xenium_prime_mouse_ileum"), tmp_path / "mouse-ileum")
    monkeypatch.chdir(tmp_path)
    namespace: dict[str, object] = {}
    run_guide("api.md", namespace)
    expected = namespace["sdata"]
    assert isinstance(expected, SpatialData)

    guide = Path(__file__).parents[2] / "docs" / "cli.md"
    command = guide.read_text(encoding="utf-8").split("```bash\n", 1)[1].split("```", 1)[0]
    args = shlex.split(command.replace("\\\n", " "))
    assert args[:3] == ["python", "-m", "spatialdata_io"]
    result = runner.invoke(cli, args[3:])
    assert result.exit_code == 0, result.output

    run_guide("cli.md", namespace)
    stored = namespace["stored"]
    assert isinstance(stored, SpatialData)
    assert set(stored.tables) == set(expected.tables) == {"table"}
    assert set(stored.labels) == set(expected.labels) == {"cell_labels"}
    assert not stored.images
    assert not stored.shapes
    assert not stored.points
    cells = stored.tables["table"]
    assert get_table_keys(cells) == ("cell_labels", "region", "label_id")
    assert cells.obs_names.equals(expected.tables["table"].obs_names)
    assert cells.var_names.equals(expected.tables["table"].var_names)
    actual_counts, expected_counts = cells.X, expected.tables["table"].X
    assert isinstance(actual_counts, sparse.csr_matrix | sparse.csr_array)
    assert isinstance(expected_counts, sparse.csr_array)
    assert (actual_counts - expected_counts).nnz == 0
