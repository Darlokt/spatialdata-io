"""Check seqFISH option translation independently of the real conversion."""

from __future__ import annotations

from inspect import Parameter, signature
from typing import TYPE_CHECKING, get_args

from spatialdata_io._cli.commands.seqfish import seqfish_command
from spatialdata_io.readers.seqfish import seqfish
from spatialdata_io.readers.seqfish._layout import Element

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import CliRunner
    from pytest_mock import MockerFixture


class TestSeqfishCommand:
    def test_defaults_match_the_reader(self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture) -> None:
        reader = mocker.patch("spatialdata_io.readers.seqfish.seqfish")
        output = tmp_path / "out.zarr"
        result = runner.invoke(seqfish_command, ["-i", str(tmp_path), "-o", str(output)])
        assert result.exit_code == 0, result.output
        reader.assert_called_once_with(
            tmp_path,
            **{
                name: p.default for name, p in signature(seqfish).parameters.items() if p.kind == Parameter.KEYWORD_ONLY
            },
        )
        reader.return_value.write.assert_called_once_with(output, raster_compressor=None, shapes_geometry_encoding=None)
        option = next(param for param in seqfish_command.params if param.name == "elements")
        assert tuple(getattr(option.type, "choices", ())) == get_args(Element)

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
