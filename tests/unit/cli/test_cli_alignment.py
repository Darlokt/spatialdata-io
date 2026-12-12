"""Verify reader and extracted Click command alignment."""

from __future__ import annotations

import importlib
import inspect
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import click
import pytest
from click.testing import CliRunner

from spatialdata_io._cli import cli
from spatialdata_io._cli.commands.generic import generic_command
from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS

if TYPE_CHECKING:
    from pytest_mock import MockerFixture


@dataclass(frozen=True, slots=True)
class _ReaderCase:
    module: str
    reader: str
    command: str


_READER_CASES = tuple(
    pytest.param(case, marks=getattr(pytest.mark, case.reader), id=case.reader)
    for case in (
        _ReaderCase("spatialdata_io.readers.atera", "atera", "atera"),
        _ReaderCase("spatialdata_io.readers.codex", "codex", "codex"),
        _ReaderCase("spatialdata_io.readers.cosmx", "cosmx", "cosmx"),
        _ReaderCase("spatialdata_io.readers.curio", "curio", "curio"),
        _ReaderCase("spatialdata_io.readers.dbit", "dbit", "dbit"),
        _ReaderCase("spatialdata_io.experimental.iss", "iss", "iss"),
        _ReaderCase("spatialdata_io.readers.macsima", "macsima", "macsima"),
        _ReaderCase("spatialdata_io.readers.mcmicro", "mcmicro", "mcmicro"),
        _ReaderCase("spatialdata_io.readers.merscope", "merscope", "merscope"),
        _ReaderCase("spatialdata_io.readers.phenocycler", "phenocycler", "phenocycler"),
        _ReaderCase("spatialdata_io.experimental.pyxa", "pyxa", "pyxa"),
        _ReaderCase("spatialdata_io.readers.seqfish", "seqfish", "seqfish"),
        _ReaderCase("spatialdata_io.readers.steinbock", "steinbock", "steinbock"),
        _ReaderCase("spatialdata_io.readers.stereoseq", "stereoseq", "stereoseq"),
        _ReaderCase("spatialdata_io.readers.visium", "visium", "visium"),
        _ReaderCase("spatialdata_io.readers.visium_hd", "visium_hd", "visium-hd"),
        _ReaderCase("spatialdata_io.readers.xenium", "xenium", "xenium"),
    )
)
# Options that a command requires besides the dataset root and output store.
_REQUIRED_ARGUMENTS = {
    "iss": ("--raw-image-file", "raw.tif", "--labels-file", "labels.tif", "--table-file", "table.h5ad"),
}
_WRITER_OPTIONS = {"raster_compressor", "shapes_geometry_encoding"}
_SHAPES_COMMANDS = {
    "atera",
    "codex",
    "curio",
    "dbit",
    "merscope",
    "pyxa",
    "seqfish",
    "stereoseq",
    "visium",
    "visium-hd",
    "xenium",
}


def _reader_parameters(case: _ReaderCase) -> set[str]:
    module = importlib.import_module(case.module)
    reader = getattr(module, case.reader)
    return {
        name
        for name, parameter in inspect.signature(reader).parameters.items()
        if name != "path" and parameter.kind not in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
    }


def _command_parameters(case: _ReaderCase) -> set[str]:
    command = cli.commands[case.command]
    return {parameter.name for parameter in command.params} - {"input_path", "output_path"}


class TestCliAlignment:
    """Check stable external command registration and current option coverage."""

    @pytest.mark.parametrize(
        ("reader", "command_test", "workflow_test"),
        [
            pytest.param(
                "atera",
                "test_defaults_match_the_reader",
                "test_reader.py::test_cli_staged_linked_selection",
                marks=pytest.mark.atera,
            ),
            pytest.param(
                "cosmx",
                "test_default_options",
                "test_reader.py::TestCosmx::test_staged_selection_matches_python",
                marks=pytest.mark.cosmx,
            ),
            pytest.param(
                "curio",
                "test_defaults_match_the_reader",
                "test_reader.py::test_staged_cli_matches_python",
                marks=pytest.mark.curio,
            ),
            pytest.param(
                "macsima",
                "test_defaults_match_the_reader",
                "test_reader.py::test_staged_selection_matches_python",
                marks=pytest.mark.macsima,
            ),
            pytest.param(
                "mcmicro",
                "test_defaults_match_the_reader",
                "test_reader.py::test_cli_staged_selection",
                marks=pytest.mark.mcmicro,
            ),
            pytest.param(
                "merscope",
                "test_default_options",
                "test_cli.py::test_staged_selection_matches_python",
                marks=pytest.mark.merscope,
            ),
            pytest.param(
                "codex",
                "test_defaults_match_the_reader",
                "test_reader.py::TestCodex::test_staged_cli_matches_python",
                marks=pytest.mark.codex,
            ),
            pytest.param(
                "phenocycler",
                "test_defaults_match_the_reader",
                "test_reader.py::TestPhenocycler::test_cli_pair_and_mask",
                marks=pytest.mark.phenocycler,
            ),
            pytest.param(
                "stereoseq",
                "test_defaults",
                "test_cli.py::TestStereoseqCommand::test_cells_to_zarr",
                marks=pytest.mark.stereoseq,
            ),
            pytest.param(
                "visium_hd",
                "test_defaults",
                "test_cli.py::TestVisiumHDCommand::test_staged_bins_to_zarr",
                marks=pytest.mark.visium_hd,
            ),
            pytest.param(
                "xenium",
                "test_defaults_match_the_reader",
                "test_reader.py::TestXenium::test_zarr_round_trip_through_the_cli",
                marks=pytest.mark.xenium,
            ),
        ],
    )
    def test_selects_offline_cli_cases(self, reader: str, command_test: str, workflow_test: str) -> None:
        command = f"tests/unit/cli/commands/test_{reader}.py"
        integration = f"tests/integration/readers/{reader}"
        completed = subprocess.run(  # noqa: S603 - Reader names come from fixed test cases.
            [
                sys.executable,
                "-m",
                "pytest",
                "--collect-only",
                "--no-cov",
                "-q",
                "-m",
                f"{reader} and cli and not data",
                command,
                "tests/unit/cli/test_cli_alignment.py",
                integration,
            ],
            cwd=Path(__file__).parents[3],
            check=True,
            capture_output=True,
            text=True,
        )

        assert any(
            line.startswith(f"{command}::") and line.endswith(f"::{command_test}")
            for line in completed.stdout.splitlines()
        )
        assert f"TestCliAlignment::test_vendor_command_and_reader_parameter_names_agree[{reader}]" in completed.stdout
        assert f"{integration}/{workflow_test}" in completed.stdout
        assert f"{integration}/test_data.py::" not in completed.stdout

    @pytest.mark.parametrize("case", _READER_CASES)
    def test_vendor_command_and_reader_parameter_names_agree(self, case: _ReaderCase) -> None:
        assert _reader_parameters(case) == _command_parameters(case) - _WRITER_OPTIONS

    @pytest.mark.parametrize("case", _READER_CASES)
    def test_writer_options_match_products_and_reach_the_writer(
        self, case: _ReaderCase, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        reader = mocker.patch(f"{case.module}.{case.reader}")
        output = tmp_path / "output.zarr"
        arguments = ["--input", str(tmp_path), "--output", str(output), *_REQUIRED_ARGUMENTS.get(case.reader, ())]
        expected: dict[str, object] = {}
        if case.command != "curio":
            arguments.extend(("--raster-compressor", "zstd", "3"))
            expected["raster_compressor"] = {"zstd": 3}
        if case.command in _SHAPES_COMMANDS:
            arguments.extend(("--shapes-geometry-encoding", "geoarrow"))
            expected["shapes_geometry_encoding"] = "geoarrow"

        assert _command_parameters(case) & _WRITER_OPTIONS == expected.keys()
        result = CliRunner().invoke(cli.commands[case.command], arguments)

        assert result.exit_code == 0, result.output
        reader.assert_called_once()
        assert _WRITER_OPTIONS.isdisjoint(reader.call_args.kwargs)
        reader.return_value.write.assert_called_once_with(output, **expected)

    @pytest.mark.parametrize("case", _READER_CASES)
    def test_raster_options_use_the_central_defaults(self, case: _ReaderCase) -> None:
        reader = getattr(importlib.import_module(case.module), case.reader)
        parameters = inspect.signature(reader).parameters
        command = {parameter.name: parameter for parameter in cli.commands[case.command].params}

        if case.reader == "curio":
            assert {"scale_factors", "chunks"}.isdisjoint(parameters)
            assert {"scale_factors", "chunks"}.isdisjoint(command)
        else:
            assert parameters["scale_factors"].default == DEFAULT_SCALE_FACTORS
            assert command["scale_factors"].default == (DEFAULT_SCALE_FACTORS,)
            expected_chunks = None if case.reader in ("atera", "pyxa") else DEFAULT_CHUNKS
            assert parameters["chunks"].default == command["chunks"].default == expected_chunks


class TestPathPolicyAlignment:
    """Every dataset command exposes the reader's symlink policy with the same default."""

    @pytest.mark.parametrize("case", _READER_CASES)
    def test_reader_and_command_default_to_strict(self, case: _ReaderCase) -> None:
        reader = getattr(importlib.import_module(case.module), case.reader)
        parameter = inspect.signature(reader).parameters["path_policy"]
        option = {parameter.name: parameter for parameter in cli.commands[case.command].params}["path_policy"]

        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert parameter.default == "strict"
        assert option.default == "strict"
        assert isinstance(option.type, click.Choice)
        assert list(option.type.choices) == ["strict", "relaxed"]

    @pytest.mark.parametrize("case", _READER_CASES)
    def test_path_policy_is_the_last_reader_parameter_and_command_option(self, case: _ReaderCase) -> None:
        reader = getattr(importlib.import_module(case.module), case.reader)
        command = cli.commands[case.command]

        assert list(inspect.signature(reader).parameters)[-1] == "path_policy"
        assert command.params[-1].name == "path_policy"
        assert [parameter.name for parameter in command.params[:2]] == ["input_path", "output_path"]

    @pytest.mark.parametrize("case", _READER_CASES)
    def test_relaxed_flag_reaches_the_reader(self, case: _ReaderCase, tmp_path: Path, mocker: MockerFixture) -> None:
        reader = mocker.patch(f"{case.module}.{case.reader}")
        arguments = [
            "--input",
            str(tmp_path),
            "--output",
            str(tmp_path / "output.zarr"),
            "--path-policy",
            "relaxed",
            *_REQUIRED_ARGUMENTS.get(case.reader, ()),
        ]

        result = CliRunner().invoke(cli.commands[case.command], arguments)

        assert result.exit_code == 0, result.output
        reader.assert_called_once()
        assert reader.call_args.kwargs["path_policy"] == "relaxed"


@pytest.mark.dbit
class TestDbitCommandContract:
    """Keep DBiT CLI selection inclusive of command, alignment and persistence."""

    def test_reader_cli_conjunction_collects_command_alignment_and_workflow_tests(self) -> None:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "--collect-only",
                "--no-cov",
                "-q",
                "-m",
                "dbit and cli",
                "tests/unit/cli/commands/test_dbit.py",
                "tests/unit/cli/test_cli_alignment.py",
                "tests/integration/readers/dbit",
            ],
            cwd=Path(__file__).parents[3],
            check=True,
            capture_output=True,
            text=True,
        )

        assert "TestDbitCommand::test_defaults_and_output_writing" in completed.stdout
        assert "TestCliAlignment::test_vendor_command_and_reader_parameter_names_agree[dbit]" in completed.stdout
        assert "TestCliAlignment::test_raster_options_use_the_central_defaults[dbit]" in completed.stdout
        assert "TestDbitCommandWorkflow::test_writes_linked_spatialdata_zarr" in completed.stdout
        assert "TestDbit::" not in completed.stdout
        assert "test_reader.py::" not in completed.stdout
        assert "test_grid.py::" not in completed.stdout


@pytest.mark.iss
class TestIssCommandContract:
    """Keep the ISS CLI selector inclusive of its complete public workflow."""

    def test_reader_cli_conjunction_collects_command_alignment_and_workflow_tests(self) -> None:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "--collect-only",
                "--no-cov",
                "-q",
                "-m",
                "iss and cli",
                "tests/unit/cli/commands/test_iss.py",
                "tests/unit/cli/test_cli_alignment.py",
                "tests/integration/experimental/iss",
            ],
            cwd=Path(__file__).parents[3],
            check=True,
            capture_output=True,
            text=True,
        )

        assert "TestIssCommand::test_defaults_resolve_artifacts_in_reader" in completed.stdout
        assert "TestCliAlignment::test_vendor_command_and_reader_parameter_names_agree[iss]" in completed.stdout
        assert "TestCliAlignment::test_raster_options_use_the_central_defaults[iss]" in completed.stdout
        assert "TestIssCommandWorkflow::test_writes_linked_spatialdata_zarr" in completed.stdout
        assert "TestIss::" not in completed.stdout


@pytest.mark.steinbock
class TestSteinbockCommandContract:
    """Keep the Steinbock CLI selector inclusive of its complete public workflow."""

    def test_reader_cli_conjunction_collects_command_alignment_and_workflow_tests(self) -> None:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "--collect-only",
                "--no-cov",
                "-q",
                "-m",
                "steinbock and cli",
                "tests/unit/cli/commands/test_steinbock.py",
                "tests/unit/cli/test_cli_alignment.py",
                "tests/integration/readers/steinbock",
            ],
            cwd=Path(__file__).parents[3],
            check=True,
            capture_output=True,
            text=True,
        )

        assert "TestSteinbockCommand::test_defaults_and_output_writing" in completed.stdout
        assert "TestCliAlignment::test_vendor_command_and_reader_parameter_names_agree[steinbock]" in completed.stdout
        assert "TestCliAlignment::test_raster_options_use_the_central_defaults[steinbock]" in completed.stdout
        assert "TestSteinbockCommandWorkflow::test_writes_linked_spatialdata_zarr" in completed.stdout
        assert "TestSteinbock::" not in completed.stdout
        assert "test_reader.py::" not in completed.stdout
        assert "test_positions.py::" not in completed.stdout


@pytest.mark.seqfish
class TestSeqfishCommandContract:
    """Keep seqFISH CLI selection inclusive of command, alignment and persistence."""

    def test_reader_cli_conjunction_collects_command_alignment_and_workflow_tests(self) -> None:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "--collect-only",
                "--no-cov",
                "-q",
                "-m",
                "seqfish and cli",
                "tests/unit/cli/commands/test_seqfish.py",
                "tests/unit/cli/test_cli_alignment.py",
                "tests/integration/readers/seqfish",
            ],
            cwd=Path(__file__).parents[3],
            check=True,
            capture_output=True,
            text=True,
        )
        assert "TestSeqfishCommand::test_defaults_forward_and_write" in completed.stdout
        assert "TestCliAlignment::test_vendor_command_and_reader_parameter_names_agree[seqfish]" in completed.stdout
        assert "TestCliAlignment::test_raster_options_use_the_central_defaults[seqfish]" in completed.stdout
        assert "test_cli.py::TestSeqfishCommand::test_complete_conversion" in completed.stdout
        assert "test_cli.py::TestSeqfishCommand::test_table_only_conversion" in completed.stdout
        assert "test_reader.py::" not in completed.stdout
        assert "test_characterization.py::" not in completed.stdout


@pytest.mark.generic
class TestGenericCommandContract:
    """Check the fully migrated Generic command boundary."""

    def test_reader_cli_conjunction_collects_command_and_workflow_tests(self) -> None:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "--collect-only",
                "--no-cov",
                "-q",
                "-m",
                "generic and cli",
                "tests/unit/cli/commands/test_generic.py",
                "tests/integration/readers/generic",
            ],
            cwd=Path(__file__).parents[3],
            check=True,
            capture_output=True,
            text=True,
        )

        assert "TestGenericCommand::test_forwards_options_and_reports_new_output" in completed.stdout
        assert "TestReadGenericWrapper::test_writes_selected_tiff_series" in completed.stdout
        assert "TestImage::" not in completed.stdout

    def test_uses_typed_paths_and_exact_chunk_cardinality(self) -> None:
        options = {parameter.name: parameter for parameter in generic_command.params}

        assert isinstance(options["input_path"].type, click.Path)
        assert options["input_path"].type.type is Path
        assert options["input_path"].required
        assert isinstance(options["output_path"].type, click.Path)
        assert options["output_path"].type.type is Path
        assert options["output_path"].required
        assert options["chunks"].multiple
        assert options["chunks"].default == ()
        assert options["scale_factors"].multiple
        assert options["scale_factors"].default == (DEFAULT_SCALE_FACTORS,)
        assert options["tiff_series"].default is None
        assert options["tiff_level"].default == 0
