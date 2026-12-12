"""Translate repeatable MCMICRO selectors and writer options."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from spatialdata_io._cli.commands.mcmicro import mcmicro_command

if TYPE_CHECKING:
    from click.testing import CliRunner
    from pytest_mock import MockerFixture


def test_typed_repeats_reach_the_reader(tmp_path: Path, runner: CliRunner, mocker: MockerFixture) -> None:
    reader = mocker.patch("spatialdata_io.readers.mcmicro.mcmicro")
    dest = tmp_path / "out.zarr"
    result = runner.invoke(
        mcmicro_command,
        [
            "-i",
            str(tmp_path),
            "-o",
            str(dest),
            "--elements",
            "table",
            "--elements",
            "segmentations",
            "--dataset-id",
            "S1",
            "--core-ids",
            "10",
            "--core-ids",
            "2",
            "--segmentation-methods",
            "m",
            "--segmentation-methods",
            "m",
            "--pipeline",
            "nf_core",
            "--markers-file",
            "panel.csv",
            "--scale-factors",
            "2",
            "--chunks",
            "64",
            "--path-policy",
            "relaxed",
        ],
    )
    assert result.exit_code == 0, result.output
    reader.assert_called_once_with(
        tmp_path,
        elements=("table", "segmentations"),
        dataset_id="S1",
        core_ids=(10, 2),
        segmentation_methods=("m", "m"),
        pipeline="nf_core",
        markers_file=Path("panel.csv"),
        scale_factors=(2,),
        chunks=64,
        path_policy="relaxed",
    )
