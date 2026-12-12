"""Check seqFISH option translation independently of the real conversion."""

from __future__ import annotations

from typing import TYPE_CHECKING

from spatialdata_io._cli.commands.seqfish import seqfish_command

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import CliRunner
    from pytest_mock import MockerFixture


class TestSeqfishCommand:
    def test_order_and_unlinked_target(self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture) -> None:
        reader = mocker.patch("spatialdata_io.readers.seqfish.seqfish")
        args = [
            "-i",
            str(tmp_path),
            "-o",
            str(tmp_path / "out.zarr"),
            "--elements",
            "cell_boundaries",
            "--elements",
            "table",
            "--rois",
            "B",
            "--rois",
            "A",
            "--invalid-geometries",
            "drop",
            "--table-target",
            "none",
            "--path-policy",
            "relaxed",
        ]
        result = runner.invoke(seqfish_command, args)
        assert result.exit_code == 0, result.output
        options = reader.call_args.kwargs
        assert options["elements"] == ("cell_boundaries", "table")
        assert options["rois"] == ("B", "A")
        assert options["table_target"] is None
        assert options["invalid_geometries"] == "drop"
        assert options["path_policy"] == "relaxed"

    def test_removed_inclusion_flag(self, runner: CliRunner) -> None:
        result = runner.invoke(seqfish_command, ["--include-images"])
        assert result.exit_code == 2
        assert "No such option" in result.output
