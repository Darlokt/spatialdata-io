"""Write an unlinked, feature-projected native Atera count store through the CLI."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from spatialdata import read_zarr

from spatialdata_io._cli import cli
from tests.integration.readers.atera.image_fixture import write_manifest
from tests.integration.readers.atera.matrix_fixture import write_matrices

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import CliRunner


@pytest.mark.cli
def test_cli_writes_selected_table(tmp_path: Path, runner: CliRunner) -> None:
    write_manifest(tmp_path)
    write_matrices(tmp_path)
    output = tmp_path / "selected.zarr"
    result = runner.invoke(
        cli,
        [
            "atera",
            "-i",
            str(tmp_path),
            "-o",
            str(output),
            "--include-table",
            "--table-target",
            "none",
            "--feature-ids",
            "CONTROL_A",
            "--morphology-level",
            "none",
            "--no-include-cell-labels",
        ],
    )
    assert result.exit_code == 0, result.output
    restored = read_zarr(output)
    assert restored.tables["table"].var_names.tolist() == ["CONTROL_A"]
    assert restored.tables["table"].shape == (3, 1)
    assert not restored.labels
