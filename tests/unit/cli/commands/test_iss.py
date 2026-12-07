"""Test the normalized ISS command boundary."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from spatialdata_io._cli.commands.iss import iss_command
from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS
from spatialdata_io.experimental.iss import iss

if TYPE_CHECKING:
    from unittest.mock import MagicMock

    from click.testing import CliRunner
    from pytest_mock import MockerFixture


@pytest.mark.iss
class TestIssCommand:
    """Verify paths, optional sequences, cardinality and output writing."""

    def test_defaults_resolve_artifacts_in_reader(
        self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture, reader_result: MagicMock
    ) -> None:
        reader = mocker.patch("spatialdata_io.experimental.iss.iss", return_value=reader_result)
        output = tmp_path / "out.zarr"

        result = runner.invoke(
            iss_command,
            [
                "-i",
                str(tmp_path),
                "-o",
                str(output),
                "--raw-image-file",
                "raw.tiff",
                "--labels-file",
                "labels.tiff",
                "--table-file",
                "cells.h5ad",
            ],
        )

        assert result.exit_code == 0, result.output
        reader.assert_called_once_with(
            tmp_path,
            raw_image_file=Path("raw.tiff"),
            labels_file=Path("labels.tiff"),
            table_file=Path("cells.h5ad"),
            instance_key=None,
            dataset_id="region",
            scale_factors=DEFAULT_SCALE_FACTORS,
            data_axes=None,
            chunks=DEFAULT_CHUNKS,
            path_policy="strict",
        )
        reader_result.write.assert_called_once_with(output, raster_compressor=None)

    @pytest.mark.parametrize("chunk_args", [["12"], ["1", "8", "16"]])
    def test_explicit_options(
        self,
        tmp_path: Path,
        runner: CliRunner,
        mocker: MockerFixture,
        reader_result: MagicMock,
        chunk_args: list[str],
    ) -> None:
        reader = mocker.patch("spatialdata_io.experimental.iss.iss", return_value=reader_result)
        expected = 12 if len(chunk_args) == 1 else (1, 8, 16)
        args = [
            "-i",
            str(tmp_path),
            "-o",
            str(tmp_path / "out.zarr"),
            "--raw-image-file",
            "raw.tiff",
            "--labels-file",
            "labels.tiff",
            "--table-file",
            "cells.h5ad",
            "--instance-key",
            "cell_id",
            "--dataset-id",
            "sample",
            "--data-axes",
            "CYX",
            "--scale-factors",
            "2",
            "--scale-factors",
            "3",
        ]
        for value in chunk_args:
            args.extend(["--chunks", value])

        result = runner.invoke(iss_command, args)

        assert result.exit_code == 0, result.output
        reader.assert_called_once_with(
            tmp_path,
            raw_image_file=Path("raw.tiff"),
            labels_file=Path("labels.tiff"),
            table_file=Path("cells.h5ad"),
            instance_key="cell_id",
            dataset_id="sample",
            scale_factors=(2, 3),
            data_axes="CYX",
            chunks=expected,
            path_policy="strict",
        )

    def test_options_follow_the_reader_signature(self) -> None:
        options = [parameter.name for parameter in iss_command.params]
        reader_parameters = list(inspect.signature(iss).parameters)

        assert options == ["input_path", "output_path", *reader_parameters[1:-1], "raster_compressor", "path_policy"]
        assert reader_parameters == [
            "path",
            "raw_image_file",
            "labels_file",
            "table_file",
            "instance_key",
            "dataset_id",
            "data_axes",
            "scale_factors",
            "chunks",
            "path_policy",
        ]

    @pytest.mark.parametrize("omitted", ["--raw-image-file", "--labels-file", "--table-file"])
    def test_required_artifacts(self, tmp_path: Path, runner: CliRunner, omitted: str) -> None:
        args = ["-i", str(tmp_path), "-o", str(tmp_path / "out.zarr")]
        for option, value in (
            ("--raw-image-file", "raw.tiff"),
            ("--labels-file", "labels.tiff"),
            ("--table-file", "cells.h5ad"),
        ):
            if option != omitted:
                args.extend([option, value])

        result = runner.invoke(iss_command, args)

        assert result.exit_code == 2
        assert omitted in result.output

    @pytest.mark.parametrize(
        "extra",
        [
            ["--chunks", "1", "--chunks", "2"],
            ["--chunks", "0"],
            ["--scale-factors", "1"],
            ["--image-scale-factors", "2"],
            ["--imread-kwargs", "{}"],
        ],
    )
    def test_invalid_options(self, tmp_path: Path, runner: CliRunner, extra: list[str]) -> None:
        result = runner.invoke(
            iss_command,
            [
                "-i",
                str(tmp_path),
                "-o",
                str(tmp_path / "out.zarr"),
                "--raw-image-file",
                "raw.tiff",
                "--labels-file",
                "labels.tiff",
                "--table-file",
                "cells.h5ad",
                *extra,
            ],
        )

        assert result.exit_code == 2
