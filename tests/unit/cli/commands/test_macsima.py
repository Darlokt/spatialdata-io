"""Test the MACSima command boundary."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from spatialdata_io._cli.commands.macsima import macsima_command

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import CliRunner
    from pytest_mock import MockerFixture


class TestMacsimaCommand:
    """Verify repeated options, typed values and the normalized reader call."""

    def test_forwards_options_and_writes_output(self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture) -> None:
        reader = mocker.patch("spatialdata_io.readers.macsima.macsima")
        output = tmp_path / "output.zarr"

        result = runner.invoke(
            macsima_command,
            [
                *("--input", str(tmp_path), "--output", str(output)),
                *("--elements", "nuclei_image", "--elements", "fullres_image"),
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
            elements=("nuclei_image", "fullres_image"),
            layout="multiple_regions",
            regions=("B", "A"),
            cycles=(3, 1),
            nuclei_marker="Hoechst",
            channel_names="cycle_marker",
            scale_factors=(2, 4),
            chunks=(1, 256, 512),
            path_policy="strict",
        )
        reader.return_value.write.assert_called_once_with(output, raster_compressor=None)

    @pytest.mark.parametrize("product", ["channel_table", "nuclei_channel_table"])
    def test_unknown_product(self, tmp_path: Path, runner: CliRunner, product: str) -> None:
        result = runner.invoke(
            macsima_command, ["-i", str(tmp_path), "-o", str(tmp_path / "out.zarr"), "--elements", product]
        )
        assert result.exit_code == 2
        assert "--elements" in result.output
