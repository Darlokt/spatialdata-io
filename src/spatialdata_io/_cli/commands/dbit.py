"""Explicit DBiT source, grid, and raster options for the command line."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import click

from spatialdata_io._cli._common import (
    chunks_option,
    dataset_io_options,
    path_policy_option,
    raster_compressor_option,
    scale_factors_option,
    shapes_geometry_encoding_option,
)

if TYPE_CHECKING:
    from typing import Literal, Unpack

    from spatialdata_io._cli._common import RasterWriteOptions, ShapesWriteOptions
    from spatialdata_io.readers.dbit._layout import Element

    class _DbitOptions(RasterWriteOptions, ShapesWriteOptions):
        """Describe Click-converted source, grid, and image options."""

        elements: tuple[Element, ...]
        dataset_id: str | None
        table_file: Path | None
        barcode_positions_file: Path | None
        tissue_image_file: Path | None
        image_alignment: Literal["unregistered", "grid_extent"]
        spot_inset: float
        data_axes: str | None
        tiff_series: int | None
        tiff_level: int
        scale_factors: tuple[int, ...] | Literal["auto"]
        chunks: int | tuple[int, int, int]
        path_policy: Literal["strict", "relaxed"]


@click.command(name="dbit")
@dataset_io_options
@click.option(
    "--elements",
    type=click.Choice(["spots", "tissue_image"]),
    multiple=True,
    default=(),
    help="Repeat to require selected products. Defaults to linked spots and tissue_image when present.",
)
@click.option(
    "--dataset-id", type=str, default=None, help="Frame identifier. Defaults to the sanitized dataset directory name."
)
@click.option("--table-file", type=Path, default=None, help="H5AD override. Defaults to the only top-level .h5ad.")
@click.option(
    "--barcode-positions-file", type=Path, default=None, help="Axis map override. Defaults to barcode_list.txt."
)
@click.option(
    "--tissue-image-file",
    type=Path,
    default=None,
    help="TIFF/BTF, PNG or JPEG override. Defaults to tissue_lowres_image.png.",
)
@click.option(
    "--image-alignment",
    type=click.Choice(["unregistered", "grid_extent"]),
    default="unregistered",
    show_default=True,
    help="Use grid_extent only if the oriented image fills the entire grid edge to edge.",
)
@click.option(
    "--spot-inset", type=float, default=0.125, show_default=True, help="Inset per edge in grid cells, in [0, 0.5)."
)
@click.option(
    "--data-axes",
    type=str,
    default=None,
    help="TIFF source axes as one string, for example CYX or YXS; defaults to the axes the file declares.",
)
@click.option(
    "--tiff-series",
    type=click.IntRange(min=0),
    default=None,
    help="Zero-based TIFF series to read. Required when the TIFF has several series.",
)
@click.option(
    "--tiff-level",
    type=click.IntRange(min=0),
    default=0,
    show_default=True,
    help="Zero-based pyramid level within the selected TIFF series.",
)
@scale_factors_option
@chunks_option
@raster_compressor_option
@shapes_geometry_encoding_option
@path_policy_option
def dbit_command(input_path: Path, output_path: Path, **options: Unpack[_DbitOptions]) -> None:
    """Read prepared DBiT data. Relative overrides resolve under the input directory."""
    from spatialdata_io.readers.dbit import dbit  # noqa: PLC0415, RUF100 - Keep CLI help lightweight.

    result = dbit(
        input_path,
        elements=options["elements"] or None,
        dataset_id=options["dataset_id"],
        table_file=options["table_file"],
        barcode_positions_file=options["barcode_positions_file"],
        tissue_image_file=options["tissue_image_file"],
        image_alignment=options["image_alignment"],
        spot_inset=options["spot_inset"],
        data_axes=options["data_axes"],
        tiff_series=options["tiff_series"],
        tiff_level=options["tiff_level"],
        scale_factors=options["scale_factors"],
        chunks=options["chunks"],
        path_policy=options["path_policy"],
    )

    result.write(
        output_path,
        raster_compressor=options["raster_compressor"],
        shapes_geometry_encoding=options["shapes_geometry_encoding"],
    )
