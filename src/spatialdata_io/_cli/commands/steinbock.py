"""Explicit Steinbock source and raster options for the command line."""

from __future__ import annotations

from pathlib import Path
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
    from typing import Literal, Unpack

    from spatialdata_io._cli._common import RasterWriteOptions

    class _SteinbockOptions(RasterWriteOptions):
        """Describe Click-converted source choices and image/label options."""

        masks_dir: str
        table_file: Path
        scale_factors: tuple[int, ...] | Literal["auto"]
        chunks: int | tuple[int, int, int]
        path_policy: Literal["strict", "relaxed"]


@click.command(name="steinbock")
@dataset_io_options
@click.option(
    "--masks-dir",
    type=str,
    default="masks",
    show_default=True,
    help="Mask directory inside the dataset root, for example masks_deepcell.",
)
@click.option(
    "--table-file",
    type=click.Path(path_type=Path, file_okay=True, dir_okay=False),
    default="cells.h5ad",
    show_default=True,
    help="AnnData table. Relative paths resolve within the dataset root.",
)
@scale_factors_option
@chunks_option
@raster_compressor_option
@path_policy_option
def steinbock_command(input_path: Path, output_path: Path, **options: Unpack[_SteinbockOptions]) -> None:
    """Read matched Steinbock samples and write their linked SpatialData store."""
    from spatialdata_io.readers.steinbock import steinbock  # noqa: PLC0415, RUF100 - Keep CLI help lightweight.

    result = steinbock(
        input_path,
        masks_dir=options["masks_dir"],
        table_file=options["table_file"],
        scale_factors=options["scale_factors"],
        chunks=options["chunks"],
        path_policy=options["path_policy"],
    )
    result.write(output_path, raster_compressor=options["raster_compressor"])
