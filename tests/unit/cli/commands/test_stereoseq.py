"""Exact Stereo-seq CLI selections, cardinality and output ownership."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import TYPE_CHECKING, get_args

import click
import pytest

from spatialdata_io._cli.commands.stereoseq import stereoseq_command
from spatialdata_io.readers.stereoseq import stereoseq
from spatialdata_io.readers.stereoseq._layout import Element

if TYPE_CHECKING:
    from unittest.mock import MagicMock

    from click.testing import CliRunner
    from pytest_mock import MockerFixture


class TestStereoseqCommand:
    """Keep explicit product selection aligned with the reader signature."""

    def test_forwards_options_and_writes_output(
        self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture, reader_result: MagicMock
    ) -> None:
        reader = mocker.patch("spatialdata_io.readers.stereoseq.stereoseq", return_value=reader_result)
        output = tmp_path / "output.zarr"
        result = runner.invoke(
            stereoseq_command,
            [
                "-i",
                str(tmp_path),
                "-o",
                str(output),
                "--dataset-id",
                "sample.1",
                "--bin-sizes",
                "50",
                "--bin-sizes",
                "1",
                "--elements",
                "cells",
                "--elements",
                "bins",
                "--elements",
                "adjusted_cells",
                "--elements",
                "analyses",
                "--elements",
                "registered_images",
                "--cell-geometry",
                "polygon",
                "--square-counts-file",
                "sample.1.tissue.gef",
                "--cell-counts-file",
                "sample.1.cellbin.gef",
                "--adjusted-cell-counts-file",
                "sample.1.adjusted.cellbin.gef",
                "--analysis-files",
                "sample.1.cellbin_0.5.h5ad",
                "--analysis-files",
                "sample.1.cellbin_1.h5ad",
                "--scale-factors",
                "2",
                "--chunks",
                "1",
                "--chunks",
                "64",
                "--chunks",
                "32",
            ],
        )
        assert result.exit_code == 0, result.output
        reader.assert_called_once_with(
            tmp_path,
            dataset_id="sample.1",
            bin_sizes=(50, 1),
            elements=("cells", "bins", "adjusted_cells", "analyses", "registered_images"),
            cell_geometry="polygon",
            invalid_geometries="keep",
            square_counts_file=Path("sample.1.tissue.gef"),
            cell_counts_file=Path("sample.1.cellbin.gef"),
            adjusted_cell_counts_file=Path("sample.1.adjusted.cellbin.gef"),
            analysis_files=(Path("sample.1.cellbin_0.5.h5ad"), Path("sample.1.cellbin_1.h5ad")),
            scale_factors=(2,),
            chunks=(1, 64, 32),
            path_policy="strict",
        )
        reader_result.write.assert_called_once_with(output, raster_compressor=None, shapes_geometry_encoding=None)

    def test_defaults(self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture, reader_result: MagicMock) -> None:
        reader = mocker.patch("spatialdata_io.readers.stereoseq.stereoseq", return_value=reader_result)
        result = runner.invoke(stereoseq_command, ["-i", str(tmp_path), "-o", str(tmp_path / "out")])
        assert result.exit_code == 0, result.output
        defaults = {n: p.default for n, p in inspect.signature(stereoseq).parameters.items() if n != "path"}
        reader.assert_called_once_with(tmp_path, **defaults)

    @pytest.mark.parametrize("sizes", [("all", "1"), ("1.5",), ("\uff11",)])
    def test_invalid_size_syntax(self, tmp_path: Path, runner: CliRunner, sizes: tuple[str, ...]) -> None:
        args = [item for size in sizes for item in ("--bin-sizes", size)]
        result = runner.invoke(
            stereoseq_command, ["-i", str(tmp_path), "-o", str(tmp_path / "out"), "--elements", "bins", *args]
        )
        assert result.exit_code == 2
        assert "--bin-sizes" in result.output

    def test_option_order_matches_the_reader_signature(self) -> None:
        reader = list(inspect.signature(stereoseq).parameters)
        command = [parameter.name for parameter in stereoseq_command.params]

        assert command == [
            "input_path",
            "output_path",
            *reader[1:-1],
            "raster_compressor",
            "shapes_geometry_encoding",
            "path_policy",
        ]

    def test_element_choices(self) -> None:
        option = next(p for p in stereoseq_command.params if p.name == "elements")
        assert isinstance(option.type, click.Choice)
        assert tuple(option.type.choices) == get_args(Element)
