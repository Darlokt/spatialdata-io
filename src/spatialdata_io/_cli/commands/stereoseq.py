"""Convert one Stereo-seq chip to SpatialData.

Repeat options to select products, stored bins and native analyses. Keep
filenames lexical so staged jobs resolve them against the input directory.
Load the scientific reader only once Click has parsed the command.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

import click

from spatialdata_io._cli._common import (
    bin_sizes_callback,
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
    from spatialdata_io.readers.stereoseq._layout import Element

    class _StereoseqOptions(TypedDict, closed=True):
        """Values produced by the command's explicit option parsers."""

        elements: tuple[Element, ...] | Literal["all"] | None
        dataset_id: str | None
        square_counts_file: Path | None
        cell_counts_file: Path | None
        adjusted_cell_counts_file: Path | None
        cell_geometry: Literal["centroid", "polygon"]
        invalid_geometries: Literal["keep", "drop", "raise"]
        scale_factors: tuple[int, ...] | Literal["auto"]
        chunks: int | tuple[int, int, int]
        path_policy: Literal["strict", "relaxed"]


@click.command(name="stereoseq")
@dataset_io_options
@elements_option(
    (
        "bins",
        "cells",
        "adjusted_cells",
        "analyses",
        "registered_images",
        "cell_masks",
        "tissue_masks",
        "distance_masks",
        "expression_image",
        "expression_tissue_mask",
    ),
    help_text=("Repeat to select required products. Defaults to cells with centroids and their linked table."),
)
@click.option("--dataset-id", default=None, help="Exact chip serial, inferred when unique.")
@click.option(
    "--bin-sizes",
    multiple=True,
    default=(),
    callback=bin_sizes_callback,
    metavar="INTEGER|all",
    help="Repeat stored sizes to read, or pass all alone. Required for explicit bins."
    " With --elements all, defaults to all stored sizes.",
)
@click.option(
    "--square-counts-file",
    type=Path,
    default=None,
    help="Square GEF override for bins.",
)
@click.option(
    "--cell-counts-file",
    type=Path,
    default=None,
    help="Unadjusted cell GEF source override.",
)
@click.option(
    "--adjusted-cell-counts-file",
    type=Path,
    default=None,
    help="Adjusted cell GEF source override.",
)
@click.option(
    "--analysis-files",
    type=Path,
    multiple=True,
    default=(),
    help="Repeat exact native H5AD paths, relative to the input root or absolute.",
)
@click.option(
    "--cell-geometry",
    type=click.Choice(["centroid", "polygon"]),
    default="centroid",
    show_default=True,
    help="Choose stored centers or original contours.",
)
@click.option(
    "--invalid-geometries",
    type=click.Choice(["keep", "drop", "raise"]),
    default="keep",
    show_default=True,
    help="Keep invalid contours, drop affected raw cells, or fail.",
)
@scale_factors_option
@chunks_option
@raster_compressor_option
@shapes_geometry_encoding_option
@path_policy_option
def stereoseq_command(  # noqa: PLR0913 - Separate repeated options and writer settings from reader arguments.
    input_path: Path,
    output_path: Path,
    *,
    bin_sizes: tuple[int, ...] | Literal["all"],
    analysis_files: tuple[Path, ...],
    raster_compressor: RasterCompressor | None,
    shapes_geometry_encoding: ShapesGeometryEncoding | None,
    **options: Unpack[_StereoseqOptions],
) -> None:
    """Read one Stereo-seq chip and write a SpatialData Zarr store."""
    from spatialdata_io.readers.stereoseq import stereoseq  # noqa: PLC0415, RUF100 - Keep command help lightweight.

    result = stereoseq(input_path, bin_sizes=bin_sizes or None, analysis_files=analysis_files or None, **options)
    result.write(output_path, raster_compressor=raster_compressor, shapes_geometry_encoding=shapes_geometry_encoding)
