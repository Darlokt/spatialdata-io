"""Explicit DBiT source, grid, and raster options for the command line."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Literal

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

    class _DbitOptions(RasterWriteOptions, ShapesWriteOptions):
        """Describe Click-converted source, grid, and image options."""

        table_file: Path | None
        barcode_positions_file: Path | None
        image_file: Path | None
        dataset_id: str | None
        include_border: bool
        border_scale: float
        invalid_geometries: Literal["keep", "drop", "raise"]
        data_axes: str | None
        tiff_series: int | None
        tiff_level: int
        scale_factors: tuple[int, ...] | Literal["auto"]
        chunks: int | tuple[int, int, int]
        path_policy: Literal["strict", "relaxed"]


@click.command(name="dbit")
@dataset_io_options
@click.option(
    "--table-file",
    type=click.Path(path_type=Path, readable=False),
    default=None,
    help="H5AD override. Relative paths resolve below the dataset root.",
)
@click.option(
    "--barcode-positions-file",
    type=click.Path(path_type=Path, readable=False),
    default=None,
    help="Two-column barcode-map override. Relative paths resolve below the dataset root.",
)
@click.option(
    "--image-file",
    type=click.Path(path_type=Path, readable=False),
    default=None,
    help="TIFF/BTF, PNG, or JPEG override. Relative paths resolve below the dataset root.",
)
@click.option("--dataset-id", type=str, default=None, help="Shapes element name; defaults to the H5AD filename stem.")
@click.option(
    "--include-border/--no-include-border",
    default=True,
    show_default=True,
    help="Inset each spot square to leave a border.",
)
@click.option(
    "--border-scale",
    type=click.FloatRange(min=0, max=4, max_open=True),
    default=1.0,
    show_default=True,
    help="Finite border multiplier in [0, 4). Validated even when borders are disabled.",
)
@click.option(
    "--invalid-geometries",
    type=click.Choice(["keep", "drop", "raise"]),
    default="keep",
    show_default=True,
    help="Polygon policy; supported generated squares are valid in every mode.",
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
    """Read one DBiT dataset and write its linked SpatialData store."""
    # Click's range comparison accepts NaN, so check finiteness explicitly.
    if not math.isfinite(options["border_scale"]):
        message = "--border-scale must be finite and in [0, 4)."
        raise click.BadParameter(message, param_hint="--border-scale")

    from spatialdata_io.readers.dbit import dbit  # noqa: PLC0415, RUF100 - Keep CLI help lightweight.

    result = dbit(
        input_path,
        table_file=options["table_file"],
        barcode_positions_file=options["barcode_positions_file"],
        image_file=options["image_file"],
        dataset_id=options["dataset_id"],
        include_border=options["include_border"],
        border_scale=options["border_scale"],
        invalid_geometries=options["invalid_geometries"],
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
