"""Explicit Steinbock source and raster options for the command line."""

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
    from spatialdata_io.readers.steinbock._layout import Element

    class _SteinbockOptions(RasterWriteOptions):
        """Describe Click-converted source choices and image/label options."""

        elements: tuple[Element, ...]
        mask_directory: str | None
        table_file: str | None
        scale_factors: tuple[int, ...] | Literal["auto"]
        chunks: int | tuple[int, int, int]
        path_policy: Literal["strict", "relaxed"]


@click.command(name="steinbock")
@dataset_io_options
@click.option(
    "--elements",
    type=click.Choice(["fullres_image", "cell_labels", "table"]),
    multiple=True,
    default=(),
    help="Repeat to replace the default of all three products. Table includes its masks. "
    "Calibration uses images.csv and selected sources only.",
)
@click.option(
    "--mask-directory",
    type=str,
    default=None,
    help="Mask directory (default masks/). With a table supply both overrides or neither.",
)
@click.option(
    "--table-file",
    type=str,
    default=None,
    help="Measured H5AD (default cells.h5ad). You assert the pairing. Mask pixels are never checked for membership.",
)
@scale_factors_option
@chunks_option
@raster_compressor_option
@path_policy_option
def steinbock_command(input_path: Path, output_path: Path, **options: Unpack[_SteinbockOptions]) -> None:
    """Write selected Steinbock products. Relative paths resolve under the input root."""
    from spatialdata_io.readers.steinbock import steinbock  # noqa: PLC0415, RUF100 - Keep CLI help lightweight.

    result = steinbock(
        input_path,
        elements=options["elements"] or None,
        mask_directory=options["mask_directory"],
        table_file=options["table_file"],
        scale_factors=options["scale_factors"],
        chunks=options["chunks"],
        path_policy=options["path_policy"],
    )
    result.write(output_path, raster_compressor=options["raster_compressor"])
