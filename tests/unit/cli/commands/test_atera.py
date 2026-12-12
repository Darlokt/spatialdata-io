"""Atera CLI defaults and translation of named selections into reader arguments."""

from __future__ import annotations

from inspect import Parameter, signature
from typing import TYPE_CHECKING, get_args

import pytest

from spatialdata_io._cli.commands.atera import atera_command
from spatialdata_io.readers.atera import atera
from spatialdata_io.readers.atera._layout import Element

if TYPE_CHECKING:
    from pathlib import Path
    from unittest.mock import MagicMock

    from click.testing import CliRunner
    from pytest_mock import MockerFixture


class TestAteraCommand:
    """Keep explicit product selection aligned with the reader signature."""

    def test_defaults_match_the_reader(
        self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture, reader_result: MagicMock
    ) -> None:
        reader = mocker.patch("spatialdata_io.readers.atera.atera", return_value=reader_result)
        output = tmp_path / "output.zarr"

        result = runner.invoke(atera_command, ["-i", str(tmp_path), "-o", str(output)])

        assert result.exit_code == 0, result.output
        defaults = {
            name: param.default
            for name, param in signature(atera).parameters.items()
            if param.kind == Parameter.KEYWORD_ONLY
        }
        reader.assert_called_once_with(tmp_path, **defaults)
        reader_result.write.assert_called_once_with(output, raster_compressor=None, shapes_geometry_encoding=None)

    def test_repeated_values_and_explicit_unlinked_table(
        self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture, reader_result: MagicMock
    ) -> None:
        reader = mocker.patch("spatialdata_io.readers.atera.atera", return_value=reader_result)
        arguments = [
            "-i",
            str(tmp_path),
            "-o",
            str(tmp_path / "output.zarr"),
            "--feature-types",
            "Protein Expression",
            "--feature-types",
            "Gene Expression",
            "--table-target",
            "none",
            "--elements",
            "cell_boundaries",
            "--elements",
            "table",
            "--table-cell-ids",
            "9007199254740993",
            "--table-cell-ids",
            "5",
            "--cell-boundary-level",
            "0",
            "--cell-boundary-bbox",
            "0.5",
            "2",
            "3",
            "4",
            "--elements",
            "morphology_3d",
            "--morphology-3d-level",
            "2",
            "--elements",
            "transcripts",
            "--transcript-feature-names",
            "G1",
            "--invalid-geometries",
            "drop",
        ]

        result = runner.invoke(atera_command, arguments)

        assert result.exit_code == 0, result.output
        options = reader.call_args.kwargs
        assert options["elements"] == ("cell_boundaries", "table", "morphology_3d", "transcripts")
        assert options["table_cell_ids"] == (2**53 + 1, 5)
        assert options["cell_boundary_bbox"] == (0.5, 2.0, 3.0, 4.0)
        assert options["cell_boundary_level"] == 0
        assert options["morphology_3d_level"] == 2
        assert options["transcript_feature_names"] == ("G1",)
        assert options["feature_types"] == ("Protein Expression", "Gene Expression")
        assert options["table_target"] is None
        assert options["invalid_geometries"] == "drop"

    @pytest.mark.parametrize(
        ("value", "expected"),
        [("all", "all"), ("Custom type", ("Custom type",))],
    )
    def test_feature_selection(
        self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture, value: str, expected: str | tuple[str]
    ) -> None:
        reader = mocker.patch("spatialdata_io.readers.atera.atera")
        arguments = ["-i", str(tmp_path), "-o", str(tmp_path / "out.zarr"), "--feature-types", value]
        result = runner.invoke(atera_command, arguments)
        assert result.exit_code == 0, result.output
        assert reader.call_args.kwargs["feature_types"] == expected

    def test_all_excludes_other_feature_types(self, tmp_path: Path, runner: CliRunner) -> None:
        arguments = ["-i", str(tmp_path), "-o", str(tmp_path / "out.zarr")]
        result = runner.invoke(
            atera_command, [*arguments, "--feature-types", "all", "--feature-types", "Gene Expression"]
        )
        assert result.exit_code == 2
        assert "--feature-types all alone" in result.output

    def test_element_choices_match_the_reader(self) -> None:
        options = {parameter.name: parameter for parameter in atera_command.params}
        assert set(get_args(Element)) == set(getattr(options["elements"].type, "choices", ()))
