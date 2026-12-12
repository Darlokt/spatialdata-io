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
    from spatialdata_io.experimental.pyxa._layout import Element

    class _PyxaOptions(RasterWriteOptions, ShapesWriteOptions):
        """Values normalized by the Pyxa command options."""

        elements: tuple[Element, ...]
        mosaic_source: Path | None
        analysis: bool
        invalid_geometries: Literal["keep", "drop", "raise"]
        image_level: int | None
        label_level: int | None
        scale_factors: tuple[int, ...] | Literal["auto"]
        chunks: int | tuple[int, int, int] | tuple[int, int, int, int] | None
        path_policy: Literal["strict", "relaxed"]


@click.command(name="pyxa")
@dataset_io_options
@click.option(
    "--elements",
    type=click.Choice(["cells", "transcripts", "cell_boundaries", "cell_footprints", "mosaic_image", "cell_labels"]),
    multiple=True,
    default=(),
    help="Repeat to replace the default cells pair (table and cell_centroids). Every selected product is required.",
)
@click.option(
    "--mosaic-source",
    type=click.Path(path_type=Path),
    default=None,
    help="Override the mosaic directory or ZIP relative to the input root or by absolute path.",
)
@click.option(
    "--analysis",
    is_flag=True,
    default=False,
    show_default="off",
    help="Add Studio clusters and UMAP to cells.",
)
@click.option(
    "--invalid-geometries",
    type=click.Choice(["keep", "drop", "raise"]),
    default="keep",
    show_default=True,
    help="Keep invalid outlines, drop affected cells from segmentation, or raise. Labels require valid outlines.",
)
@click.option(
    "--image-level", type=click.IntRange(min=0), default=None, help="Stored mosaic_image level (default 0, finest)."
)
@click.option(
    "--label-level",
    type=click.IntRange(min=0),
    default=None,
    help="Native cell_labels grid (default 0, finest). The highest label ID wins overlaps.",
)
@scale_factors_option
@partial(chunks_option, allow_volume=True)
@raster_compressor_option
@shapes_geometry_encoding_option
@path_policy_option
def pyxa_command(input_path: Path, output_path: Path, **options: Unpack[_PyxaOptions]) -> None:
    """Read one Stellaromics Pyxa export and write selected products to a SpatialData store."""
    from spatialdata_io.experimental.pyxa import pyxa  # noqa: PLC0415

    pyxa(
        input_path,
        elements=options["elements"] or None,
        mosaic_source=options["mosaic_source"],
        analysis=options["analysis"],
        invalid_geometries=options["invalid_geometries"],
        image_level=options["image_level"],
        label_level=options["label_level"],
        scale_factors=options["scale_factors"],
        chunks=options["chunks"],
        path_policy=options["path_policy"],
    ).write(
        output_path,
        raster_compressor=options["raster_compressor"],
        shapes_geometry_encoding=options["shapes_geometry_encoding"],
    )
