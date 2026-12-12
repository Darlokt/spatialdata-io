"""Test command registration and import boundaries."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import click
from click.testing import CliRunner

from spatialdata_io._cli import cli
from tests._readers import READERS


class TestCliPackage:
    """Test the cheap top-level command surface."""

    def test_registers_every_command(self) -> None:
        assert set(cli.commands) == {name.replace("_", "-") for name in READERS}

    def test_commands_share_typed_input_and_output_paths(self) -> None:
        for name, command in cli.commands.items():
            options = {parameter.name: parameter for parameter in command.params}
            input_type = options["input_path"].type
            output_type = options["output_path"].type
            assert isinstance(input_type, click.Path)
            assert isinstance(output_type, click.Path)
            assert input_type.type is Path
            assert output_type.type is Path
            assert output_type.file_okay is False
            if name == "generic":
                assert input_type.file_okay is True
                assert input_type.dir_okay is False
            else:
                assert input_type.file_okay == (name in {"codex", "phenocycler"})
                assert input_type.dir_okay is True

    def test_vendor_options_have_help_and_visible_defaults(self) -> None:
        for name, command in cli.commands.items():
            visible_defaults = 0
            for parameter in command.params:
                assert isinstance(parameter, click.Option)
                assert parameter.help, f"{name} --{parameter.name} has no help text"
                # Empty repeated options mean the caller supplied no values;
                # the reader resolves that absence instead of receiving a default.
                absent_sequence = parameter.multiple and parameter.default == ()
                if parameter.default is not None and not parameter.required and not absent_sequence:
                    assert parameter.show_default, f"{name} --{parameter.name} hides its default"
                    visible_defaults += 1

            help_result = CliRunner().invoke(command, ["--help"])
            assert help_result.exit_code == 0
            assert help_result.output.count("[default:") == visible_defaults

    def test_help_imports_no_readers_or_heavy_scientific_packages(self, tmp_path: Path) -> None:
        code = """
import json
import sys
from click.testing import CliRunner
from spatialdata_io._cli import cli

for args in (["--help"], *([name, "--help"] for name in cli.commands)):
    result = CliRunner().invoke(cli, args)
    if result.exit_code != 0:
        raise SystemExit(result.output)
prefixes = ("spatialdata_io.readers", "spatialdata_io.experimental")
reader_modules = sorted(name for name in sys.modules if name.startswith(prefixes))
heavy_packages = sorted(
    {
        name.split(".")[0]
        for name in sys.modules
        if name.split(".")[0]
        in {"anndata", "dask", "geopandas", "numpy", "pandas", "scipy", "spatialdata", "tifffile", "xarray"}
    }
)
print(json.dumps({"readers": reader_modules, "heavy": heavy_packages}))
"""

        completed = subprocess.run(  # noqa: S603, RUF100 - executable and script are test-controlled.
            [sys.executable, "-c", code],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        )

        assert json.loads(completed.stdout) == {"readers": [], "heavy": []}
