"""Translate Click choices into exact Codex reader and writer arguments."""

from __future__ import annotations

from inspect import Parameter, signature
from pathlib import Path
from typing import TYPE_CHECKING, get_args

import click
import numpy as np
import pytest

from spatialdata_io._cli.commands.codex import codex_command
from spatialdata_io.readers.codex import codex
from spatialdata_io.readers.codex._layout import Element

if TYPE_CHECKING:
    from unittest.mock import MagicMock

    from click.testing import CliRunner
    from pytest_mock import MockerFixture


class TestCodexCommand:
    def test_defaults_match_the_reader(
        self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture, reader_result: MagicMock
    ) -> None:
        reader = mocker.patch("spatialdata_io.readers.codex.codex", return_value=reader_result)
        output = tmp_path / "out.zarr"
        result = runner.invoke(codex_command, ["-i", str(tmp_path), "-o", str(output)])
        assert result.exit_code == 0, result.output
        defaults = {
            key: p.default for key, p in signature(codex).parameters.items() if p.kind == Parameter.KEYWORD_ONLY
        }
        reader.assert_called_once_with(tmp_path, **defaults)
        reader_result.write.assert_called_once_with(output, raster_compressor=None, shapes_geometry_encoding=None)
        params = {param.name: param for param in codex_command.params if param.name in defaults}
        assert list(params) == list(defaults)
        option = params["elements"]
        assert option.multiple
        assert isinstance(option.type, click.Choice)
        assert tuple(option.type.choices) == get_args(Element)
        assert "cell_circles" in runner.invoke(codex_command, ["--help"]).output

    def test_typed_associations(
        self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture, reader_result: MagicMock
    ) -> None:
        reader = mocker.patch("spatialdata_io.readers.codex.codex", return_value=reader_result)
        output = tmp_path / "out.zarr"
        result = runner.invoke(
            codex_command,
            [
                "-i",
                str(tmp_path),
                "-o",
                str(output),
                "--elements",
                "cell_labels",
                "--elements",
                "fullres_image",
                "--regions",
                "B",
                "--regions",
                "Scan A",
                "--label-files",
                "Scan A",
                "rel.tif",
                "--label-files",
                "B",
                "other.tif",
                "--labels-to-image",
                "B",
                "-2",
                "0",
                "48",
                "0",
                "-2",
                "32",
                "--cell-table-file",
                "cells.csv",
                "--experiment-file",
                "exp.json",
                "--fullres-image-file",
                "slide.tif",
                "--image-to-table",
                "1",
                "0",
                "-3",
                "0",
                "1",
                "4",
                "--table-target",
                "cell_labels",
                "--scale-factors",
                "none",
                "--chunks",
                "64",
                "--path-policy",
                "relaxed",
                "--raster-compressor",
                "zstd",
                "4",
            ],
        )
        assert result.exit_code == 0, result.output
        kwargs = reader.call_args.kwargs
        assert kwargs["elements"] == ("cell_labels", "fullres_image")
        assert kwargs["regions"] == ("B", "Scan A")
        assert kwargs["label_files"] == {"Scan A": Path("rel.tif"), "B": Path("other.tif")}
        assert kwargs["cell_table_file"] == Path("cells.csv")
        assert kwargs["experiment_file"] == Path("exp.json")
        assert kwargs["fullres_image_file"] == Path("slide.tif")
        assert kwargs["table_target"] == "cell_labels"
        np.testing.assert_array_equal(kwargs["image_to_table"].matrix, [[1, 0, -3], [0, 1, 4], [0, 0, 1]])
        assert kwargs["scale_factors"] == ()
        assert kwargs["chunks"] == 64
        assert kwargs["path_policy"] == "relaxed"
        assert "raster_compressor" not in kwargs
        np.testing.assert_array_equal(kwargs["labels_to_image"]["B"].matrix, [[-2, 0, 48], [0, -2, 32], [0, 0, 1]])
        reader_result.write.assert_called_once_with(
            output, raster_compressor={"zstd": 4}, shapes_geometry_encoding=None
        )

    @pytest.mark.parametrize(
        "args",
        [
            ["--label-files", "A", "first", "--label-files", "A", "second"],
            ["--labels-to-image", "A", "1", "0", "0", "0", "1", "0"] * 2,
            ["--labels-to-image", "A", "1", "0"],
            ["--elements", "labels"],
            ["--image-to-table", "1", "0"],
            ["--read-tables"],
            ["--image-file", "f.tif"],
            ["--labels", "mask.tif"],
        ],
    )
    def test_invalid_syntax(self, tmp_path: Path, runner: CliRunner, args: list[str]) -> None:
        result = runner.invoke(codex_command, ["-i", str(tmp_path), "-o", str(tmp_path / "out.zarr"), *args])
        assert result.exit_code == 2
        assert args[0] in result.output
