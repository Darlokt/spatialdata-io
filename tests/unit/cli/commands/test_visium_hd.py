"""Test Visium HD CLI conversion, defaults and explicit product selection."""

from __future__ import annotations

from typing import TYPE_CHECKING

from spatialdata_io._cli.commands.visium_hd import visium_hd_command

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import CliRunner
    from pytest_mock import MockerFixture


class TestVisiumHdCommand:
    """Verify typed repeated and paired flag options."""

    def test_help_distinguishes_optional_and_explicit_products(self, runner: CliRunner) -> None:
        help_text = " ".join(runner.invoke(visium_hd_command, ["--help"]).output.split())
        assert "available nucleus boundaries" in help_text
        assert "Use all or explicit names for nucleus counts and CytAssist" in help_text

    def test_default_bin_selection(self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture) -> None:
        reader = mocker.patch("spatialdata_io.readers.visium_hd.visium_hd")
        result = runner.invoke(visium_hd_command, ["-i", str(tmp_path), "-o", str(tmp_path / "out.zarr")])
        assert result.exit_code == 0, result.output
        options = reader.call_args.kwargs
        assert options["bin_sizes"] == "all"
        assert options["bin_geometry"] == "auto"
        assert options["bin_counts"] == options["cell_counts"] == "filtered"

    def test_explicit_selection(self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture) -> None:
        reader = mocker.patch("spatialdata_io.readers.visium_hd.visium_hd")
        result = runner.invoke(
            visium_hd_command,
            [
                "-i",
                str(tmp_path),
                "-o",
                str(tmp_path / "out.zarr"),
                "--elements",
                "nucleus_table",
                "--elements",
                "bins",
                "--bin-sizes",
                "8",
                "--bin-sizes",
                "2",
                "--bin-counts",
                "raw",
                "--cell-counts",
                "raw",
                "--no-make-var-names-unique",
            ],
        )
        assert result.exit_code == 0, result.output
        options = reader.call_args.kwargs
        assert options["elements"] == ("nucleus_table", "bins")
        assert options["bin_sizes"] == (8, 2)
        assert options["cell_counts"] == options["bin_counts"] == "raw"
        assert options["make_var_names_unique"] is False
