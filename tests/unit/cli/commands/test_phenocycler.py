"""Translate Click choices into exact PhenoCycler reader and writer arguments."""

from __future__ import annotations

from inspect import Parameter, signature
from pathlib import Path
from typing import TYPE_CHECKING, get_args

import click
import numpy as np
import pytest

from spatialdata_io._cli.commands.phenocycler import phenocycler_command
from spatialdata_io.readers.phenocycler import phenocycler
from spatialdata_io.readers.phenocycler._layout import Element

if TYPE_CHECKING:
    from unittest.mock import MagicMock

    from click.testing import CliRunner
    from pytest_mock import MockerFixture


class TestPhenoCyclerCommand:
    def test_defaults_match_the_reader(
        self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture, reader_result: MagicMock
    ) -> None:
        reader = mocker.patch("spatialdata_io.readers.phenocycler.phenocycler", return_value=reader_result)
        output = tmp_path / "out.zarr"
        result = runner.invoke(phenocycler_command, ["-i", str(tmp_path), "-o", str(output)])
        assert result.exit_code == 0, result.output
        defaults = {
            key: p.default for key, p in signature(phenocycler).parameters.items() if p.kind == Parameter.KEYWORD_ONLY
        }
        reader.assert_called_once_with(tmp_path, **defaults)
        reader_result.write.assert_called_once_with(output, raster_compressor=None)
        params = {param.name: param for param in phenocycler_command.params if param.name in defaults}
        assert list(params) == list(defaults)
        option = params["elements"]
        assert option.multiple
        assert isinstance(option.type, click.Choice)
        assert tuple(option.type.choices) == get_args(Element)
        assert "default fullres_image" in runner.invoke(phenocycler_command, ["--help"]).output

    def test_typed_associations(
        self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture, reader_result: MagicMock
    ) -> None:
        reader = mocker.patch("spatialdata_io.readers.phenocycler.phenocycler", return_value=reader_result)
        output = tmp_path / "out.zarr"
        result = runner.invoke(
            phenocycler_command,
            [
                "-i",
                str(tmp_path),
                "-o",
                str(output),
                "--elements",
                "instance_labels",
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
                "--channel-names",
                "T cells",
                "--channel-names",
                "DNA",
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
        assert kwargs["elements"] == ("instance_labels", "fullres_image")
        assert kwargs["regions"] == ("B", "Scan A")
        assert kwargs["label_files"] == {"Scan A": Path("rel.tif"), "B": Path("other.tif")}
        assert kwargs["channel_names"] == ("T cells", "DNA")
        assert kwargs["scale_factors"] == ()
        assert kwargs["chunks"] == 64
        assert kwargs["path_policy"] == "relaxed"
        assert "raster_compressor" not in kwargs
        np.testing.assert_array_equal(kwargs["labels_to_image"]["B"].matrix, [[-2, 0, 48], [0, -2, 32], [0, 0, 1]])
        reader_result.write.assert_called_once_with(output, raster_compressor={"zstd": 4})

    @pytest.mark.parametrize(
        "args",
        [
            ["--label-files", "A", "first", "--label-files", "A", "second"],
            ["--labels-to-image", "A", "1", "0", "0", "0", "1", "0"] * 2,
            ["--labels-to-image", "A", "1", "0"],
            ["--elements", "labels"],
        ],
    )
    def test_invalid_syntax(self, tmp_path: Path, runner: CliRunner, args: list[str]) -> None:
        result = runner.invoke(phenocycler_command, ["-i", str(tmp_path), "-o", str(tmp_path / "out.zarr"), *args])
        assert result.exit_code == 2
        assert args[0] in result.output
