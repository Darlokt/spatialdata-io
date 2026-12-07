"""Convert processed MACSima exports to a SpatialData store."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import click

from spatialdata_io._cli._common import (
    chunks_option,
    dataset_io_options,
    path_policy_option,
    raster_compressor_option,
    scale_factors_option,
)

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Literal, Unpack

    from spatialdata_io._cli._common import RasterWriteOptions

    class _MacsimaOptions(RasterWriteOptions):
        """Describe the values normalized by Click."""

        parsing_style: Literal["processed_single_folder", "processed_multiple_folders"]
        exclude_folder_names: tuple[str, ...]
        exclude_cycles: tuple[int, ...]
        include_cycle_in_channel_names: bool
        nuclei_channel_name: str
        split_threshold_nuclei_channel: int | None
        scale_factors: tuple[int, ...] | Literal["auto"]
        chunks: int | tuple[int, int, int]
        path_policy: Literal["strict", "relaxed"]


def _split_threshold(_context: click.Context, _parameter: click.Parameter, value: str) -> int | None:
    """Parse a non-negative nuclei-channel count, or ``none`` to never split."""
    text = value.strip()
    if text.lower() == "none":
        return None
    if not text.isdecimal():
        message = f"{value!r} is neither a non-negative integer nor 'none'."
        raise click.BadParameter(message)
    return int(text)


@click.command(name="macsima")
@dataset_io_options
@click.option(
    "--parsing-style",
    type=click.Choice(["processed_single_folder", "processed_multiple_folders"]),
    default="processed_single_folder",
    show_default=True,
    help="One stack for the folder, or one stack per immediate subfolder.",
)
@click.option(
    "--exclude-folder-names", type=str, multiple=True, default=(), help="Repeat exact subfolder names to omit."
)
@click.option(
    "--exclude-cycles", type=click.IntRange(min=0), multiple=True, default=(), help="Repeat acquisition cycles to omit."
)
@click.option(
    "--include-cycle-in-channel-names/--no-include-cycle-in-channel-names",
    default=False,
    show_default=True,
    help="Prefix channel names with their cycle.",
)
@click.option(
    "--nuclei-channel-name", type=str, default="DAPI", show_default=True, help="Exact marker name of the nuclear stain."
)
@click.option(
    "--split-threshold-nuclei-channel",
    type=str,
    default="2",
    metavar="COUNT|none",
    callback=_split_threshold,
    show_default=True,
    help="Split nuclei channels into their own stack above this count; 'none' never splits.",
)
@scale_factors_option
@chunks_option
@raster_compressor_option
@path_policy_option
def macsima_command(input_path: Path, output_path: Path, **options: Unpack[_MacsimaOptions]) -> None:
    """Read processed MACSima exports, then write the SpatialData store."""
    from spatialdata_io.readers.macsima import macsima  # noqa: PLC0415, RUF100 - Keep CLI help lightweight.

    result = macsima(
        input_path,
        parsing_style=options["parsing_style"],
        exclude_folder_names=options["exclude_folder_names"],
        exclude_cycles=options["exclude_cycles"],
        include_cycle_in_channel_names=options["include_cycle_in_channel_names"],
        nuclei_channel_name=options["nuclei_channel_name"],
        split_threshold_nuclei_channel=options["split_threshold_nuclei_channel"],
        scale_factors=options["scale_factors"],
        chunks=options["chunks"],
        path_policy=options["path_policy"],
    )
    result.write(output_path, raster_compressor=options["raster_compressor"])
