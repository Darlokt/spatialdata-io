"""Verify reader and extracted Click command alignment."""

from __future__ import annotations

import importlib
import inspect
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, get_args

import click
import pytest
from click.testing import CliRunner

from spatialdata_io._cli import cli
from spatialdata_io._cli.commands.generic import generic_command
from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS
from tests._readers import EXPERIMENTAL, READERS

if TYPE_CHECKING:
    from pytest_mock import MockerFixture


@dataclass(frozen=True, slots=True)
class _ReaderCase:
    module: str
    reader: str
    command: str


_READER_CASES = [
    pytest.param(
        _ReaderCase(
            f"spatialdata_io.{'experimental' if name in EXPERIMENTAL else 'readers'}.{name}",
            name,
            name.replace("_", "-"),
        ),
        marks=getattr(pytest.mark, name),
        id=name,
    )
    for name in READERS
    if name != "generic"
]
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


@pytest.mark.parametrize("case", _READER_CASES)
class TestDatasetCommands:
    """Compare every dataset command with its public reader and writer."""

    def test_options_follow_the_reader(self, case: _ReaderCase) -> None:
        reader = getattr(importlib.import_module(case.module), case.reader)
        parameters = list(inspect.signature(reader).parameters)
        command = cli.commands[case.command]
        writers = []
        if case.command != "curio":
            writers.append("raster_compressor")
        if case.command in _SHAPES_COMMANDS:
            writers.append("shapes_geometry_encoding")
        assert parameters[-1] == "path_policy"
        assert [p.name for p in command.params] == [
            "input_path",
            "output_path",
            *parameters[1:-1],
            *writers,
            "path_policy",
        ]
        for option in command.params[2:]:
            assert option.name is not None
            assert option.opts == ["--" + option.name.replace("_", "-")]

        if "elements" in parameters:
            elements = command.params[2]
            assert elements.name == "elements"
            assert elements.multiple
            assert elements.default == ()
            assert isinstance(elements.type, click.Choice)
            assert tuple(elements.type.choices) == (
                *get_args(importlib.import_module(f"{case.module}._layout").Element),
                "all",
            )

    def test_available_elements(self, case: _ReaderCase, tmp_path: Path, mocker: MockerFixture) -> None:
        command = cli.commands[case.command]
        if case.reader == "curio":
            assert "elements" not in {option.name for option in command.params}
            return

        reader = mocker.patch(f"{case.module}.{case.reader}")
        args = ["-i", str(tmp_path), "-o", str(tmp_path / "out.zarr"), "--elements", "all"]

        for name in ("all", get_args(importlib.import_module(f"{case.module}._layout").Element)[0]):
            invalid = CliRunner().invoke(command, [*args, "--elements", name])
            assert invalid.exit_code == 2
            assert "on its own" in invalid.output
            reader.assert_not_called()

        result = CliRunner().invoke(command, args)
        assert result.exit_code == 0, result.output
        assert reader.call_args.kwargs["elements"] == "all"

    def test_omitted_options_match_python(self, case: _ReaderCase, tmp_path: Path, mocker: MockerFixture) -> None:
        function = getattr(importlib.import_module(case.module), case.reader)
        parameters = inspect.signature(function).parameters
        defaults = {name: p.default for name, p in parameters.items() if name != "path"}
        reader = mocker.patch(f"{case.module}.{case.reader}")
        command = cli.commands[case.command]
        output = tmp_path / "out.zarr"
        result = CliRunner().invoke(command, ["-i", str(tmp_path), "-o", str(output)])

        assert result.exit_code == 0, result.output
        reader.assert_called_once_with(tmp_path, **defaults)
        writer_defaults = {p.name: None for p in command.params if p.name in _WRITER_OPTIONS}
        reader.return_value.write.assert_called_once_with(output, **writer_defaults)

    def test_writer_options_match_products_and_reach_the_writer(
        self, case: _ReaderCase, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        reader = mocker.patch(f"{case.module}.{case.reader}")
        output = tmp_path / "output.zarr"
        arguments = ["--input", str(tmp_path), "--output", str(output)]
        expected: dict[str, object] = {}
        if case.command != "curio":
            arguments.extend(("--raster-compressor", "zstd", "3"))
            expected["raster_compressor"] = {"zstd": 3}
        if case.command in _SHAPES_COMMANDS:
            arguments.extend(("--shapes-geometry-encoding", "geoarrow"))
            expected["shapes_geometry_encoding"] = "geoarrow"

        arguments.extend(("--path-policy", "relaxed"))
        result = CliRunner().invoke(cli.commands[case.command], arguments)

        assert result.exit_code == 0, result.output
        reader.assert_called_once()
        assert reader.call_args.kwargs["path_policy"] == "relaxed"
        assert _WRITER_OPTIONS.isdisjoint(reader.call_args.kwargs)
        reader.return_value.write.assert_called_once_with(output, **expected)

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

    def test_reader_and_command_default_to_strict(self, case: _ReaderCase) -> None:
        reader = getattr(importlib.import_module(case.module), case.reader)
        parameter = inspect.signature(reader).parameters["path_policy"]
        option = {parameter.name: parameter for parameter in cli.commands[case.command].params}["path_policy"]

        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert parameter.default == "strict"
        assert option.default == "strict"
        assert isinstance(option.type, click.Choice)
        assert list(option.type.choices) == ["strict", "relaxed"]


@pytest.mark.generic
class TestGenericCommandContract:
    """Compare the Generic command with its single-file reader and converter."""

    def test_converter_and_reader_agree_with_command(self) -> None:
        converter = inspect.signature(importlib.import_module("spatialdata_io").generic_to_zarr)
        reader = inspect.signature(importlib.import_module("spatialdata_io").generic)
        mapping = {"input_path": "path", "output_path": "output"}
        options = {mapping.get(p.name, p.name): p for p in generic_command.params}
        assert list(options) == list(converter.parameters)
        assert [
            p for k, p in converter.parameters.items() if k not in _WRITER_OPTIONS | {"output", "name", "append"}
        ] == list(reader.parameters.values())
        for key, p in converter.parameters.items():
            option = options[key]
            assert option.required == (p.default is inspect.Parameter.empty)
            if not option.required:
                assert option.default == ((p.default,) if key == "scale_factors" else p.default)
        for key in ("path", "output"):
            path_type = options[key].type
            assert isinstance(path_type, click.Path)
            assert path_type.type is Path
        assert options["data_axes"].type is click.STRING
        assert options["chunks"].multiple
        assert options["scale_factors"].multiple
        assert isinstance(options["append"].type, click.types.BoolParamType)
        assert isinstance(options["use_feature_ids"].type, click.types.BoolParamType)


def test_overrides_do_not_probe_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "dataset"
    root.mkdir()
    collision = tmp_path / "relative file"
    collision.touch()
    spellings = (collision.name, Path(collision.name), collision, str(collision))

    # Checking readability alone would miss a stat of an unrelated file in the task directory.
    stat = mocker.spy(os, "stat")
    access = mocker.spy(os, "access")
    for name, command in cli.commands.items():
        overrides: list[str] = []
        for option in command.params:
            if isinstance(option.type, click.Choice):
                # A source selector such as transcripts_source takes a literal, never a path.
                continue
            if option.name and option.name.endswith(("_file", "_files", "_directory", "_source")):
                overrides.append(option.opts[0])
                if option.name == "label_files":
                    overrides.append("A")
                overrides.append(collision.name)
        if not overrides:
            continue

        with command.make_context(name, ["-i", str(root), "-o", "out.zarr", *overrides]):
            for probe in (stat, access):
                assert all(call.args[0] not in spellings for call in probe.call_args_list), name
