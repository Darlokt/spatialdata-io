"""Steinbock CLI selection and lexical paths."""

from __future__ import annotations

from typing import TYPE_CHECKING

from spatialdata_io._cli.commands.steinbock import steinbock_command

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import CliRunner
    from pytest_mock import MockerFixture


class TestSteinbockCommand:
    def test_preserves_repetitions_and_literals(self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture) -> None:
        reader = mocker.patch("spatialdata_io.readers.steinbock.steinbock")
        result = runner.invoke(
            steinbock_command,
            [
                "-i",
                str(tmp_path),
                "-o",
                str(tmp_path / "out"),
                "--elements",
                "table",
                "--elements",
                "table",
                "--mask-directory",
                " masks ",
                "--table-file",
                "",
            ],
        )
        assert result.exit_code == 0, result.output
        args = reader.call_args.kwargs
        assert args["elements"] == ("table", "table")
        assert args["mask_directory"] == " masks "
        assert args["table_file"] == ""
