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
    from typing import Unpack

    from spatialdata_io._cli._common import RasterWriteOptions
    from spatialdata_io.readers.macsima._layout import Element

    class _MacsimaOptions(RasterWriteOptions):
        """Describe the values normalized by Click."""

        elements: tuple[Element, ...]
        layout: Literal["single_region", "multiple_regions"]
        regions: tuple[str, ...]
        cycles: tuple[int, ...]
        nuclei_marker: str | None
        channel_names: Literal["marker", "cycle_marker"]
        scale_factors: tuple[int, ...] | Literal["auto"]
        chunks: int | tuple[int, int, int]
        path_policy: Literal["strict", "relaxed"]


@click.command(name="macsima")
@dataset_io_options
@click.option(
    "--elements",
    type=click.Choice(["fullres_image", "channel_table", "nuclei_image", "nuclei_channel_table"]),
    multiple=True,
    default=(),
    help="Repeat for each required product. Defaults to fullres_image and channel_table.",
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
    help="Exact stain marker for nuclear products. Defaults to DAPI when requested.",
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
def macsima_command(input_path: Path, output_path: Path, **options: Unpack[_MacsimaOptions]) -> None:
    """Read processed MACSima exports, then write the SpatialData store."""
    from spatialdata_io.readers.macsima import macsima  # noqa: PLC0415, RUF100 - Keep CLI help lightweight.

    result = macsima(
        input_path,
        elements=options["elements"] or None,
        layout=options["layout"],
        regions=options["regions"] or None,
        cycles=options["cycles"] or None,
        nuclei_marker=options["nuclei_marker"],
        channel_names=options["channel_names"],
        scale_factors=options["scale_factors"],
        chunks=options["chunks"],
        path_policy=options["path_policy"],
    )
    result.write(output_path, raster_compressor=options["raster_compressor"])
