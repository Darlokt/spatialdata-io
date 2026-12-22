"""Convert processed MACSima exports to a SpatialData store."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import click

from spatialdata_io._cli._common import (
    chunks_option,
    dataset_io_options,
    elements_option,
    path_policy_option,
    raster_compressor_option,
    scale_factors_option,
)

if TYPE_CHECKING:
    from pathlib import Path
    from typing import TypedDict, Unpack

    from spatialdata_io.readers.macsima._layout import Element

    class _MacsimaOptions(TypedDict, closed=True):
        """Describe the values normalized by Click."""

        elements: tuple[Element, ...] | Literal["all"] | None
        layout: Literal["single_region", "multiple_regions"]
        nuclei_marker: str | None
        channel_names: Literal["marker", "cycle_marker"]
        scale_factors: tuple[int, ...] | Literal["auto"]
        chunks: int | tuple[int, int, int]
        path_policy: Literal["strict", "relaxed"]


@click.command(name="macsima")
@dataset_io_options
@elements_option(
    ("fullres_image", "channel_table", "nuclei_image", "nuclei_channel_table"),
    help_text="Repeat for each required product. Defaults to fullres_image and channel_table.",
)
@click.option(
    "--layout",
    type=click.Choice(["single_region", "multiple_regions"]),
    default="single_region",
    show_default=True,
    help="Read one region recursively or one per immediate directory.",
)
@click.option(
    "--regions",
    type=str,
    multiple=True,
    default=(),
    help="Repeat exact directory names in multiple_regions mode. Defaults to all regions.",
)
@click.option(
    "--cycles",
    type=int,
    multiple=True,
    default=(),
    help="Repeat acquisition cycles required in every region. Defaults to all cycles.",
)
@click.option(
    "--nuclei-marker",
    type=str,
    default=None,
    help="Exact stain marker after cycle selection. Use DAPI (default) even for a channel labelled 'R1 DAPI'.",
)
@click.option(
    "--channel-names",
    type=click.Choice(["marker", "cycle_marker"]),
    default="marker",
    show_default=True,
    help="Label channels by marker or prefix the cycle number.",
)
@scale_factors_option
@chunks_option
@raster_compressor_option
@path_policy_option
def macsima_command(
    input_path: Path,
    output_path: Path,
    *,
    regions: tuple[str, ...],
    cycles: tuple[int, ...],
    raster_compressor: dict[Literal["lz4", "zstd"], int] | None,
    **options: Unpack[_MacsimaOptions],
) -> None:
    """Read processed MACSima regions."""
    from spatialdata_io.readers.macsima import macsima  # noqa: PLC0415, RUF100 - Keep CLI help lightweight.

    result = macsima(input_path, regions=regions or None, cycles=cycles or None, **options)
    result.write(output_path, raster_compressor=raster_compressor)
