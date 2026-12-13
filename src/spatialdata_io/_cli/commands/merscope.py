"""Convert selected MERSCOPE products to a SpatialData store."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

import click

from spatialdata_io._cli._common import (
    chunks_option,
    dataset_io_options,
    elements_option,
    path_policy_option,
    raster_compressor_option,
    scale_factors_option,
    shapes_geometry_encoding_option,
)

if TYPE_CHECKING:
    from typing import Unpack

    from spatialdata_io._cli._common import RasterWriteOptions, ShapesWriteOptions
    from spatialdata_io.readers.merscope._layout import Element

    class _MerscopeOptions(RasterWriteOptions, ShapesWriteOptions):
        """Describe the values normalized by Click."""

        elements: tuple[Element, ...] | Literal["all"] | None
        slide_id: str | None
        region_id: str | None
        vpt_directory: Path | None
        boundary_z_layers: tuple[int, ...]
        invalid_geometries: Literal["keep", "drop", "raise"]
        mosaic_z_layers: tuple[int, ...]
        stains: tuple[str, ...]
        scale_factors: tuple[int, ...] | Literal["auto"]
        chunks: int | tuple[int, int, int]
        path_policy: Literal["strict", "relaxed"]


@click.command(name="merscope")
@dataset_io_options
@elements_option(
    ("table", "cell_boundaries", "cell_boundary_slices", "transcripts", "mosaics"),
    help_text=(
        "Repeat to replace the required defaults (table, cell_boundaries, transcripts, mosaics). Use "
        "cell_boundary_slices with --boundary-z-layers."
    ),
)
@click.option("--slide-id", type=str, default=None, help="Slide metadata. Defaults to the input parent name.")
@click.option("--region-id", type=str, default=None, help="Region metadata. Defaults to the input directory name.")
@click.option(
    "--vpt-directory",
    type=Path,
    default=None,
    help="VPT analysis directory relative to the input or absolute. Defaults to instrument output.",
)
@click.option(
    "--boundary-z-layers",
    type=click.IntRange(min=0),
    multiple=True,
    default=(),
    help="Repeat in output order for cell_boundary_slices."
    " With --elements all, defaults to all occupied indexed planes.",
)
@click.option(
    "--invalid-geometries",
    type=click.Choice(["keep", "drop", "raise"]),
    default="keep",
    show_default=True,
    help="Keep marked invalid source components, drop affected cells, or fail.",
)
@click.option(
    "--mosaic-z-layers",
    type=click.IntRange(min=0),
    multiple=True,
    default=(),
    help="Repeat in output order. Defaults to all mosaic planes in numeric order.",
)
@click.option(
    "--stains",
    type=str,
    multiple=True,
    default=(),
    help="Repeat exact stain names, e.g. DAPI for mosaic_DAPI_z0.tif. Defaults to all stains. "
    "Channels always appear in lexical order.",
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
        elements=options["elements"],
        slide_id=options["slide_id"],
        region_id=options["region_id"],
        vpt_directory=options["vpt_directory"],
        boundary_z_layers=options["boundary_z_layers"] or None,
        invalid_geometries=options["invalid_geometries"],
        mosaic_z_layers=options["mosaic_z_layers"] or None,
        stains=options["stains"] or None,
        scale_factors=options["scale_factors"],
        chunks=options["chunks"],
        path_policy=options["path_policy"],
    )
    result.write(
        output_path,
        raster_compressor=options["raster_compressor"],
        shapes_geometry_encoding=options["shapes_geometry_encoding"],
    )
