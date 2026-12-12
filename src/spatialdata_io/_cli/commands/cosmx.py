"""Convert one CosMx flat-file export to a SpatialData store."""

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
    from spatialdata_io.readers.cosmx._layout import Element

    class _CosmxOptions(RasterWriteOptions):
        """Describe the values normalized by Click."""

        elements: tuple[Element, ...]
        file_prefix: str | None
        pixel_size_um: float | None
        scale_factors: tuple[int, ...] | Literal["auto"]
        chunks: int | tuple[int, int, int]
        path_policy: Literal["strict", "relaxed"]


@click.command(name="cosmx")
@dataset_io_options
@click.option(
    "--elements",
    multiple=True,
    default=(),
    type=click.Choice(("table", "transcripts", "composite_images", "cell_labels")),
    help="Repeat to replace the default selection of table, transcripts and available composites and cell labels.",
)
@click.option(
    "--file-prefix",
    type=str,
    default=None,
    help="Literal flat-file prefix. Defaults to the only cell metadata prefix.",
)
@click.option(
    "--pixel-size-um",
    type=float,
    default=None,
    help="Micrometres per global pixel; places elements in 'global'. Defaults to uncalibrated pixels.",
)
@scale_factors_option
@chunks_option
@raster_compressor_option
@path_policy_option
def cosmx_command(input_path: Path, output_path: Path, **options: Unpack[_CosmxOptions]) -> None:
    """Read a CosMx export, then write the SpatialData store."""
    from spatialdata_io.readers.cosmx import cosmx  # noqa: PLC0415, RUF100 - Keep CLI help lightweight.

    result = cosmx(
        input_path,
        elements=options["elements"] or None,
        file_prefix=options["file_prefix"],
        pixel_size_um=options["pixel_size_um"],
        scale_factors=options["scale_factors"],
        chunks=options["chunks"],
        path_policy=options["path_policy"],
    )
    result.write(output_path, raster_compressor=options["raster_compressor"])
