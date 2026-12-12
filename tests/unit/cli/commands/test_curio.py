"""Test the Curio command boundary."""

from __future__ import annotations

from typing import TYPE_CHECKING

from spatialdata_io._cli.commands.curio import curio_command

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import CliRunner
    from pytest_mock import MockerFixture


class TestCurioCommand:
    """Verify typed paths and output writing."""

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
