"""Generic raster and GeoJSON command."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

import click

from spatialdata_io._cli._common import raster_compressor_option, scale_factors_option, shapes_geometry_encoding_option
from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_VOLUME_CHUNKS

if TYPE_CHECKING:
    from typing import Literal, Unpack

    from spatialdata_io._cli._common import RasterWriteOptions, ShapesWriteOptions

    class _GenericOptions(RasterWriteOptions, ShapesWriteOptions):
        element_name: str | None
        data_axes: str | None
        coordinate_system: str | None
        tiff_series: int | None
        tiff_level: int
        scale_factors: tuple[int, ...] | Literal["auto"]
        chunks: tuple[int, ...]
        use_feature_ids: bool
        invalid_geometries: Literal["keep", "drop", "raise"]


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
@click.option("--name", "element_name", "-n", type=str, help="Name of the element to store.")
@click.option(
    "--data-axes",
    type=str,
    help="Image axes as one string: a permutation of yx, cyx, zyx, or czyx, in any letter case.",
)
@click.option(
    "--coordinate-system",
    "-c",
    type=str,
    help="Frame name containing a non-whitespace character; required when appending. No registration is inferred.",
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
@click.option(
    "--chunks",
    type=click.IntRange(min=1),
    multiple=True,
    default=(),
    help=(
        "Image chunks: pass once for every axis, or once per axis in canonical CYX/CZYX order. "
        f"Omitted: {DEFAULT_CHUNKS} for CYX and {DEFAULT_VOLUME_CHUNKS} for CZYX."
    ),
)
@click.option(
    "--use-feature-ids",
    is_flag=True,
    default=False,
    help="GeoJSON: index shapes by unique Feature IDs, all nonempty strings or all signed 64-bit integers.",
)
@click.option(
    "--invalid-geometries",
    type=click.Choice(["keep", "drop", "raise"]),
    default="keep",
    show_default=True,
    help="GeoJSON: keep invalid topology, drop invalid features, or fail.",
)
@raster_compressor_option
@shapes_geometry_encoding_option
def generic_command(
    input_path: Path,
    output_path: Path,
    **options: Unpack[_GenericOptions],
) -> None:
    """Read one generic element and write it to a SpatialData store."""
    # Keep top-level CLI help independent of SpatialData and raster imports.
    from spatialdata_io.converters.generic_to_zarr import generic_to_zarr  # noqa: PLC0415, RUF100

    output_existed = output_path.exists()
    chunks = options["chunks"]
    normalized_chunks: int | tuple[int, ...] | None
    if not chunks:
        normalized_chunks = None
    elif len(chunks) == 1:
        normalized_chunks = chunks[0]
    else:
        normalized_chunks = chunks

    generic_to_zarr(
        path=input_path,
        output=output_path,
        name=options["element_name"],
        data_axes=options["data_axes"],
        coordinate_system=options["coordinate_system"],
        tiff_series=options["tiff_series"],
        tiff_level=options["tiff_level"],
        scale_factors=options["scale_factors"],
        chunks=normalized_chunks,
        use_feature_ids=options["use_feature_ids"],
        invalid_geometries=options["invalid_geometries"],
        raster_compressor=options["raster_compressor"],
        shapes_geometry_encoding=options["shapes_geometry_encoding"],
    )

    element_name = options["element_name"]
    stored_name = input_path.stem if element_name is None else element_name
    if output_existed:
        click.echo(f"Element {stored_name} written to {output_path}")
    else:
        click.echo(f"Data written to {output_path}")
