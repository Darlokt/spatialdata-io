"""Generic raster and GeoJSON command."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import click

from spatialdata_io._cli._common import (
    chunks_option,
    raster_compressor_option,
    scale_factors_option,
    shapes_geometry_encoding_option,
)

if TYPE_CHECKING:
    from typing import Literal, Unpack

    from spatialdata_io._cli._common import RasterWriteOptions, ShapesWriteOptions

    class _GenericOptions(RasterWriteOptions, ShapesWriteOptions):
        name: str | None
        append: bool
        coordinate_system: str
        use_feature_ids: bool
        invalid_geometries: Literal["keep", "drop", "raise"]
        data_axes: str | None
        tiff_series: int | None
        tiff_level: int
        scale_factors: tuple[int, ...] | Literal["auto"]
        chunks: int | tuple[int, int, int] | tuple[int, int, int, int] | None


@click.command(name="generic")
@click.option(
    "--input",
    "input_path",
    "-i",
    type=click.Path(path_type=Path, exists=True, file_okay=True, dir_okay=False),
    required=True,
    help="Path to a TIFF/BTF, PNG, JPEG, or GeoJSON file.",
)
@click.option(
    "--output",
    "output_path",
    "-o",
    type=click.Path(path_type=Path, file_okay=False),
    required=True,
    help="Path to the output SpatialData Zarr store.",
)
@click.option("--name", default=None, type=str, help="Unused element key. Defaults to image or shapes.")
@click.option(
    "--append", is_flag=True, default=False, show_default="create only", help="Add one element to an existing store."
)
@click.option(
    "--coordinate-system", type=str, required=True, help="Literal coordinate frame. No registration is inferred."
)
@click.option(
    "--use-feature-ids",
    is_flag=True,
    default=False,
    show_default="positional IDs",
    help="Use unique GeoJSON Feature IDs.",
)
@click.option(
    "--invalid-geometries",
    type=click.Choice(["keep", "drop", "raise"]),
    default="keep",
    show_default=True,
    help="GeoJSON topology policy.",
)
@click.option(
    "--data-axes",
    default=None,
    type=str,
    help="Required for images. Permute yx, cyx, zyx or czyx in decoded storage order.",
)
@click.option(
    "--tiff-series",
    type=click.IntRange(min=0),
    default=None,
    help="Zero-based TIFF series; required when the TIFF has several. Only valid for TIFF-family inputs.",
)
@click.option(
    "--tiff-level",
    type=click.IntRange(min=0),
    default=0,
    show_default=True,
    help="Zero-based TIFF pyramid level. Only valid for TIFF-family inputs.",
)
@scale_factors_option
@partial(chunks_option, allow_volume=True)
@raster_compressor_option
@shapes_geometry_encoding_option
def generic_command(input_path: Path, output_path: Path, **options: Unpack[_GenericOptions]) -> None:
    """Create a SpatialData store from one image or GeoJSON file, or append one element."""
    from spatialdata_io.converters.generic_to_zarr import generic_to_zarr  # noqa: PLC0415, RUF100

    try:
        generic_to_zarr(
            path=input_path,
            output=output_path,
            name=options["name"],
            append=options["append"],
            coordinate_system=options["coordinate_system"],
            use_feature_ids=options["use_feature_ids"],
            invalid_geometries=options["invalid_geometries"],
            data_axes=options["data_axes"],
            tiff_series=options["tiff_series"],
            tiff_level=options["tiff_level"],
            scale_factors=options["scale_factors"],
            chunks=options["chunks"],
            raster_compressor=options["raster_compressor"],
            shapes_geometry_encoding=options["shapes_geometry_encoding"],
        )
    except (ValueError, IndexError, OSError) as error:
        message = f"{input_path} to {output_path}: {error}"
        raise click.ClickException(message) from error
    action = "Appended to" if options["append"] else "Created"
    click.echo(f"{action} {output_path}")
