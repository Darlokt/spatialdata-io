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
    from spatialdata_io.readers.stereoseq._layout import Element

    class _StereoseqOptions(RasterWriteOptions, ShapesWriteOptions):
        """Values produced by the command's explicit option parsers."""

        elements: tuple[Element, ...]
        dataset_id: str | None
        bin_sizes: tuple[int, ...] | Literal["all"]
        square_counts_file: Path | None
        cell_counts_file: Path | None
        adjusted_cell_counts_file: Path | None
        analysis_files: tuple[Path, ...]
        cell_geometry: Literal["centroid", "polygon"]
        invalid_geometries: Literal["keep", "drop", "raise"]
        scale_factors: tuple[int, ...] | Literal["auto"]
        chunks: int | tuple[int, int, int]
        path_policy: Literal["strict", "relaxed"]


def _bin_sizes(
    _context: click.Context, _parameter: click.Parameter, values: tuple[str, ...]
) -> tuple[int, ...] | Literal["all"]:
    """Preserve order and duplicates for the reader to validate."""
    if values == ("all",):
        return "all"
    if any(not value.isascii() or not value.isdecimal() for value in values):
        message = "Pass positive integer sizes or all on its own."
        raise click.BadParameter(message)
    return tuple(int(value) for value in values)


@click.command(name="stereoseq")
@dataset_io_options
@click.option(
    "--elements",
    multiple=True,
    default=(),
    type=click.Choice(
        [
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
        ]
    ),
    help="Repeat to select required products. Defaults to cells with centroids and their linked table.",
)
@click.option("--dataset-id", default=None, help="Exact chip serial, inferred when unique.")
@click.option(
    "--bin-sizes",
    multiple=True,
    default=(),
    callback=_bin_sizes,
    help="Repeat stored sizes to read, or pass all alone. Required for bins.",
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
def stereoseq_command(input_path: Path, output_path: Path, **options: Unpack[_StereoseqOptions]) -> None:
    """Read one Stereo-seq chip and write a SpatialData Zarr store."""
    from spatialdata_io.readers.stereoseq import stereoseq  # noqa: PLC0415, RUF100 - Keep command help lightweight.

    result = stereoseq(
        input_path,
        elements=options["elements"] or None,
        dataset_id=options["dataset_id"],
        bin_sizes=options["bin_sizes"] or None,
        square_counts_file=options["square_counts_file"],
        cell_counts_file=options["cell_counts_file"],
        adjusted_cell_counts_file=options["adjusted_cell_counts_file"],
        analysis_files=options["analysis_files"] or None,
        cell_geometry=options["cell_geometry"],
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
