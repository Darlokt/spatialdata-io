"""Test the MACSima command boundary."""

from __future__ import annotations

from inspect import Parameter, signature
from typing import TYPE_CHECKING, get_args

from spatialdata_io._cli.commands.macsima import macsima_command
from spatialdata_io.readers.macsima import macsima
from spatialdata_io.readers.macsima._layout import Element

if TYPE_CHECKING:
    from pathlib import Path
    from unittest.mock import MagicMock

    from click.testing import CliRunner
    from pytest_mock import MockerFixture


class TestMacsimaCommand:
    """Verify repeated options, typed values and the normalized reader call."""

    def test_forwards_options_and_writes_output(
        self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture, reader_result: MagicMock
    ) -> None:
        reader = mocker.patch("spatialdata_io.readers.macsima.macsima", return_value=reader_result)
        output = tmp_path / "output.zarr"

        result = runner.invoke(
            macsima_command,
            [
                *("--input", str(tmp_path), "--output", str(output)),
                *("--elements", "nuclei_image", "--elements", "channel_table"),
                *("--layout", "multiple_regions"),
                *("--regions", "B", "--regions", "A"),
                *("--cycles", "3", "--cycles", "1"),
                *("--nuclei-marker", "Hoechst", "--channel-names", "cycle_marker"),
                *("--scale-factors", "2", "--scale-factors", "4"),
                *("--chunks", "1", "--chunks", "256", "--chunks", "512"),
            ],
        )

        assert result.exit_code == 0, result.output
        reader.assert_called_once_with(
            tmp_path,
            elements=("nuclei_image", "channel_table"),
            layout="multiple_regions",
            regions=("B", "A"),
            cycles=(3, 1),
            nuclei_marker="Hoechst",
            channel_names="cycle_marker",
            scale_factors=(2, 4),
            chunks=(1, 256, 512),
            path_policy="strict",
        )
        reader_result.write.assert_called_once_with(output, raster_compressor=None)

    def test_defaults_match_the_reader(self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture) -> None:
        reader = mocker.patch("spatialdata_io.readers.macsima.macsima")
        result = runner.invoke(macsima_command, ["-i", str(tmp_path), "-o", str(tmp_path / "out.zarr")])
        assert result.exit_code == 0, result.output
        assert reader.call_args.kwargs == {
            key: value.default
            for key, value in signature(macsima).parameters.items()
            if value.kind == Parameter.KEYWORD_ONLY
        }
        option = next(param for param in macsima_command.params if param.name == "elements")
        assert option.multiple
        assert tuple(getattr(option.type, "choices", ())) == get_args(Element)

    def test_unknown_product(self, tmp_path: Path, runner: CliRunner) -> None:
        result = runner.invoke(
            macsima_command, ["-i", str(tmp_path), "-o", str(tmp_path / "out.zarr"), "--elements", "unknown"]
        )
        assert result.exit_code == 2
        assert "--elements" in result.output
