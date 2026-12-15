"""Convert one Space Ranger HD output directory to a SpatialData Zarr store.

Repeated ``--elements`` and ``--bin-sizes`` options preserve each supplied
value for reader validation. The command normalizes CLI syntax and loads
the scientific reader only after Click has parsed the request.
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
    from typing import Unpack

    from spatialdata_io._cli._common import RasterWriteOptions, ShapesWriteOptions
    from spatialdata_io.readers.visium_hd._layout import Element

    class _VisiumHDOptions(RasterWriteOptions, ShapesWriteOptions):
        """Values validated by Click and the reader's option boundary."""

        elements: tuple[Element, ...] | Literal["all"] | None
        bin_sizes: tuple[int, ...] | Literal["all"]
        bin_geometry: Literal["auto", "labels", "squares", "source_points"]
        bin_counts: Literal["filtered", "raw", "raw_probe"]
        cell_counts: Literal["filtered", "raw"]
        make_var_names_unique: bool
        invalid_geometries: Literal["keep", "drop", "raise"]
        fullres_image_file: Path | None
        data_axes: str | None
        tiff_series: int | None
        scale_factors: tuple[int, ...] | Literal["auto"]
        chunks: int | tuple[int, int, int]
        path_policy: Literal["strict", "relaxed"]


@click.command(name="visium-hd")
@dataset_io_options
@elements_option(
    (
        "bins",
        "cell_table",
        "nucleus_boundaries",
        "nucleus_table",
        "fullres_image",
        "hires_image",
        "lowres_image",
        "cytassist_image",
    ),
    help_text=(
        "Repeat to replace the defaults. Read bins, available cell tables with their boundaries, available "
        "nucleus boundaries, PNG previews when present and a supplied original. Use all or explicit names for "
        "nucleus counts and CytAssist."
    ),
)
@click.option(
    "--bin-sizes",
    multiple=True,
    default=("all",),
    show_default=True,
    callback=bin_sizes_callback,
    metavar="INTEGER|all",
    help=(
        "Repeat positive even sizes in micrometres, or use all on its own. "
        "Selected grids and any calibration grid must agree on microns_per_pixel."
    ),
)
@click.option(
    "--fullres-image-file",
    type=Path,
    default=None,
    help="Original image, relative to the input directory or absolute. Required for fullres_image.",
)
@click.option(
    "--bin-geometry",
    type=click.Choice(["auto", "labels", "squares", "source_points"]),
    default="auto",
    show_default=True,
    help="Auto uses labels on a calibrated grid and source_points when a reduced grid has too few sites to fit.",
)
@click.option(
    "--bin-counts",
    type=click.Choice(["filtered", "raw", "raw_probe"]),
    default="filtered",
    show_default=True,
    help="Select bin feature counts or raw_probe counts with --bin-sizes 2.",
)
@click.option(
    "--cell-counts",
    type=click.Choice(["filtered", "raw"]),
    default="filtered",
    show_default=True,
    help="Select the cell matrix population. Raw requires a cell or nucleus table.",
)
@click.option(
    "--make-var-names-unique/--no-make-var-names-unique",
    default=True,
    show_default=True,
    help="Add numeric suffixes to duplicate feature names. Gene IDs and raw probe IDs stay unchanged.",
)
@click.option(
    "--invalid-geometries",
    type=click.Choice(["keep", "drop", "raise"]),
    default="keep",
    show_default=True,
    help="Policy for invalid source polygons.",
)
@click.option(
    "--data-axes",
    type=str,
    default=None,
    help="Source axes of the full-resolution TIFF as one string, for example CYX. Defaults to the file's axes.",
)
@click.option(
    "--tiff-series",
    type=click.IntRange(min=0),
    default=None,
    help="Zero-based full-resolution TIFF series. Required when the TIFF contains multiple series.",
)
@scale_factors_option
@chunks_option
@raster_compressor_option
@shapes_geometry_encoding_option
@path_policy_option
def visium_hd_command(input_path: Path, output_path: Path, **options: Unpack[_VisiumHDOptions]) -> None:
    """Read Visium HD outputs from Space Ranger."""
    from spatialdata_io.readers.visium_hd import visium_hd  # noqa: PLC0415, RUF100 - Keep command help lightweight.

    result = visium_hd(
        input_path,
        elements=options["elements"],
        bin_sizes=options["bin_sizes"],
        bin_geometry=options["bin_geometry"],
        bin_counts=options["bin_counts"],
        cell_counts=options["cell_counts"],
        make_var_names_unique=options["make_var_names_unique"],
        invalid_geometries=options["invalid_geometries"],
        fullres_image_file=options["fullres_image_file"],
        data_axes=options["data_axes"],
        tiff_series=options["tiff_series"],
        scale_factors=options["scale_factors"],
        chunks=options["chunks"],
        path_policy=options["path_policy"],
    )
    result.write(
        output_path,
        raster_compressor=options["raster_compressor"],
        shapes_geometry_encoding=options["shapes_geometry_encoding"],
    )
