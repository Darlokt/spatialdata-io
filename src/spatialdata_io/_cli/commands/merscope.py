"""Convert selected MERSCOPE products to a SpatialData store."""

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
    shapes_geometry_encoding_option,
)

if TYPE_CHECKING:
    from typing import Literal, Unpack

    from spatialdata_io._cli._common import RasterWriteOptions, ShapesWriteOptions

    class _MerscopeOptions(RasterWriteOptions, ShapesWriteOptions):
        """Describe the values normalized by Click."""

        vpt_directory: Path | None
        z_layers: tuple[int, ...]
        polygon_z_layers: tuple[int, ...]
        stains: tuple[str, ...]
        region_name: str | None
        slide_name: str | None
        include_transcripts: bool
        include_cell_boundaries: bool
        include_table: bool
        include_images: bool
        invalid_geometries: Literal["keep", "drop", "raise"]
        scale_factors: tuple[int, ...] | Literal["auto"]
        chunks: int | tuple[int, int, int]
        path_policy: Literal["strict", "relaxed"]


@click.command(name="merscope")
@dataset_io_options
@click.option(
    "--vpt-directory",
    type=click.Path(path_type=Path, file_okay=False),
    default=None,
    help="VPT analysis directory; relative paths resolve against the input dataset.",
)
@click.option(
    "--z-layers",
    type=click.IntRange(min=0),
    multiple=True,
    default=(),
    help="Repeat z indices in desired order; omitted selects all discovered layers.",
)
@click.option(
    "--polygon-z-layer",
    "polygon_z_layers",
    type=click.IntRange(min=0),
    multiple=True,
    default=(),
    help="Repeat to return source polygons at selected z indices, independently of mosaic layers.",
)
@click.option(
    "--stains", multiple=True, default=(), help="Repeat to select mosaic stains by name. Defaults to all stains."
)
@click.option(
    "--region-name", type=str, default=None, help="Region part of the element names; default: the input directory name."
)
@click.option(
    "--slide-name", type=str, default=None, help="Slide part of the element names; default: the input parent name."
)
@click.option(
    "--include-transcripts/--no-include-transcripts", default=True, show_default=True, help="Return lazy transcripts."
)
@click.option(
    "--include-cell-boundaries/--no-include-cell-boundaries",
    default=True,
    show_default=True,
    help="Return cell footprints, preserving invalid source components under keep.",
)
@click.option(
    "--include-table/--no-include-table", default=True, show_default=True, help="Return sparse counts and controls."
)
@click.option("--include-images/--no-include-images", default=True, show_default=True, help="Return mosaic images.")
@click.option(
    "--invalid-geometries",
    type=click.Choice(["keep", "drop", "raise"]),
    default="keep",
    show_default=True,
    help="Keep marked invalid source components, drop affected cells, or fail.",
)
@scale_factors_option
@chunks_option
@raster_compressor_option
@shapes_geometry_encoding_option
@path_policy_option
def merscope_command(input_path: Path, output_path: Path, **options: Unpack[_MerscopeOptions]) -> None:
    """Read MERSCOPE, then write the requested SpatialData store."""
    from spatialdata_io.readers.merscope import merscope  # noqa: PLC0415, RUF100 - Keep CLI help lightweight.

    result = merscope(
        input_path,
        vpt_directory=options["vpt_directory"],
        z_layers=options["z_layers"] or None,
        polygon_z_layers=options["polygon_z_layers"],
        stains=options["stains"] or None,
        region_name=options["region_name"],
        slide_name=options["slide_name"],
        include_transcripts=options["include_transcripts"],
        include_cell_boundaries=options["include_cell_boundaries"],
        include_table=options["include_table"],
        include_images=options["include_images"],
        invalid_geometries=options["invalid_geometries"],
        scale_factors=options["scale_factors"],
        chunks=options["chunks"],
        path_policy=options["path_policy"],
    )
    result.write(
        output_path,
        raster_compressor=options["raster_compressor"],
        shapes_geometry_encoding=options["shapes_geometry_encoding"],
    )
