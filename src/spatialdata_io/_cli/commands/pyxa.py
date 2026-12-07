"""Convert a Stellaromics Pyxa region to a SpatialData store."""

from __future__ import annotations

from functools import partial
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
    from typing import Unpack

    from spatialdata_io._cli._common import RasterWriteOptions, ShapesWriteOptions

    class _PyxaOptions(RasterWriteOptions, ShapesWriteOptions):
        """Values normalized by the Pyxa command options."""

        include_transcripts: bool
        include_studio: bool
        boundaries: Literal["none", "planes", "footprints", "both"]
        image_level: int | None
        label_level: int | None
        scale_factors: tuple[int, ...] | Literal["auto"]
        chunks: int | tuple[int, int, int] | tuple[int, int, int, int] | None
        mosaic_path: Path | None
        invalid_geometries: Literal["keep", "drop", "raise"]
        path_policy: Literal["strict", "relaxed"]


@click.command(name="pyxa")
@dataset_io_options
@click.option(
    "--include-transcripts/--no-include-transcripts",
    default=False,
    show_default=True,
    help="Include the assigned and unassigned transcript cloud.",
)
@click.option(
    "--include-studio/--no-include-studio",
    default=False,
    show_default=True,
    help="Include Studio clusters and UMAP coordinates.",
)
@click.option(
    "--boundaries",
    type=click.Choice(["none", "planes", "footprints", "both"]),
    default="none",
    show_default=True,
    help="Read native plane boundaries, cell footprints, or both.",
)
@click.option(
    "--image-level", type=click.IntRange(min=0), default=None, help="Include this native mosaic level, finest first."
)
@click.option(
    "--label-level",
    type=click.IntRange(min=0),
    default=None,
    help="Write 3D cell labels on this native mosaic level, finest first. The highest label ID wins overlaps.",
)
@scale_factors_option
@partial(chunks_option, allow_volume=True)
@click.option(
    "--mosaic-path", type=click.Path(path_type=Path), default=None, help="Override the mosaic directory or ZIP."
)
@click.option(
    "--invalid-geometries",
    type=click.Choice(["keep", "drop", "raise"]),
    default="keep",
    show_default=True,
    help="Keep invalid outlines, drop affected cells from segmentation, or raise. Labels require valid outlines.",
)
@raster_compressor_option
@shapes_geometry_encoding_option
@path_policy_option
def pyxa_command(input_path: Path, output_path: Path, **options: Unpack[_PyxaOptions]) -> None:
    """Read one Stellaromics Pyxa export and write a centroid-linked SpatialData store."""
    from spatialdata_io.experimental.pyxa import pyxa  # noqa: PLC0415

    pyxa(
        input_path,
        include_transcripts=options["include_transcripts"],
        include_studio=options["include_studio"],
        boundaries=options["boundaries"],
        image_level=options["image_level"],
        label_level=options["label_level"],
        scale_factors=options["scale_factors"],
        chunks=options["chunks"],
        mosaic_path=options["mosaic_path"],
        invalid_geometries=options["invalid_geometries"],
        path_policy=options["path_policy"],
    ).write(
        output_path,
        raster_compressor=options["raster_compressor"],
        shapes_geometry_encoding=options["shapes_geometry_encoding"],
    )
