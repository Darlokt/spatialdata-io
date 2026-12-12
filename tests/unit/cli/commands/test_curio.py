"""Test the Curio command boundary."""

from __future__ import annotations

from inspect import Parameter, signature
from typing import TYPE_CHECKING

from spatialdata_io._cli.commands.curio import curio_command
from spatialdata_io.readers.curio import curio

if TYPE_CHECKING:
    from pathlib import Path
    from unittest.mock import MagicMock

    from click.testing import CliRunner
    from pytest_mock import MockerFixture


class TestCurioCommand:
    """Verify typed paths and output writing."""

    def test_defaults_match_the_reader(
        self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture, reader_result: MagicMock
    ) -> None:
        reader = mocker.patch("spatialdata_io.readers.curio.curio", return_value=reader_result)
        output = tmp_path / "output.zarr"

        result = runner.invoke(curio_command, ["--input", str(tmp_path), "--output", str(output)])

        assert result.exit_code == 0, result.output
        defaults = {
            name: p.default for name, p in signature(curio).parameters.items() if p.kind == Parameter.KEYWORD_ONLY
        }
        reader.assert_called_once_with(tmp_path, **defaults)
        reader_result.write.assert_called_once_with(output, shapes_geometry_encoding=None)

    def test_analysis_and_writer_options(self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture) -> None:
        reader = mocker.patch("spatialdata_io.readers.curio.curio")
        output = tmp_path / "output.zarr"
        result = runner.invoke(
            curio_command,
            [
                "-i",
                str(tmp_path),
                "-o",
                str(output),
                "--analysis",
                "--path-policy",
                "relaxed",
                "--shapes-geometry-encoding",
                "geoarrow",
            ],
        )
        assert result.exit_code == 0, result.output
        reader.assert_called_once_with(tmp_path, analysis=True, path_policy="relaxed")
        reader.return_value.write.assert_called_once_with(output, shapes_geometry_encoding="geoarrow")
