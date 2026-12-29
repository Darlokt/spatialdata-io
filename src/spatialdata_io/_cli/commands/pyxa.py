"""Convert a Stellaromics Pyxa region to a SpatialData store."""

from __future__ import annotations

from functools import partial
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
    from typing import TypedDict, Unpack

    from spatialdata_io._cli._common import RasterCompressor, ShapesGeometryEncoding
    from spatialdata_io.experimental.pyxa._layout import Element

    class _PyxaOptions(TypedDict, closed=True):
        """Values normalized by the Pyxa command options."""

        elements: tuple[Element, ...] | Literal["all"] | None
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
@elements_option(
    ("cells", "transcripts", "cell_boundaries", "cell_footprints", "mosaic_image", "cell_labels"),
    help_text=(
        "Repeat to replace the default cells pair (table and cell_centroids). Every selected product is required."
    ),
)
@click.option(
    "--mosaic-source",
    type=Path,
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
def pyxa_command(
    input_path: Path,
    output_path: Path,
    *,
    raster_compressor: RasterCompressor | None,
    shapes_geometry_encoding: ShapesGeometryEncoding | None,
    **options: Unpack[_PyxaOptions],
) -> None:
    """Read an experimental Stellaromics Pyxa region."""
    from spatialdata_io.experimental.pyxa import pyxa  # noqa: PLC0415

    result = pyxa(input_path, **options)
    result.write(output_path, raster_compressor=raster_compressor, shapes_geometry_encoding=shapes_geometry_encoding)
