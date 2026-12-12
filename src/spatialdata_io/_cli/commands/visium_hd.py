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
    from spatialdata_io.readers.visium_hd._layout import Element

    class _VisiumHDOptions(RasterWriteOptions, ShapesWriteOptions):
        """Values validated by Click and the reader's option boundary."""

        elements: tuple[Element, ...]
        bin_sizes: tuple[int, ...] | Literal["all"]
        bin_geometry: Literal["squares", "labels"]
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


def _bin_sizes(
    _context: click.Context, _parameter: click.Parameter, values: tuple[str, ...]
) -> tuple[int, ...] | Literal["all"]:
    """Normalize CLI syntax and preserve the caller's order and duplicates."""
    if values == ("all",):
        return "all"
    if any(not value.isascii() or not value.isdecimal() for value in values):
        message = "Pass positive even sizes or all on its own."
        raise click.BadParameter(message)
    return tuple(int(value) for value in values)


@click.command(name="visium-hd")
@dataset_io_options
@click.option(
    "--elements",
    multiple=True,
    default=(),
    type=click.Choice(
        [
            "bins",
            "cell_table",
            "nucleus_boundaries",
            "nucleus_table",
            "fullres_image",
            "hires_image",
            "lowres_image",
            "cytassist_image",
        ]
    ),
    help="Repeat for each required product. Defaults to bins, available cell tables and "
    "boundaries, previews and a supplied original.",
)
@click.option(
    "--bin-sizes",
    multiple=True,
    default=("all",),
    show_default=True,
    callback=_bin_sizes,
    help="Repeat positive even sizes in micrometres, or use all on its own.",
)
@click.option(
    "--fullres-image-file",
    type=Path,
    default=None,
    help="Original image, relative to the input directory or absolute. Required for fullres_image.",
)
@click.option(
    "--bin-geometry",
    type=click.Choice(["squares", "labels"]),
    default="labels",
    show_default=True,
    help="Represent nominal bins as exact squares or a grid of labels.",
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
    help="Select the cell matrix population.",
)
@click.option(
    "--make-var-names-unique/--no-make-var-names-unique",
    default=True,
    show_default=True,
    help="Make duplicate names unique in feature count tables.",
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
    """Read Space Ranger HD outputs and write a SpatialData Zarr store."""
    from spatialdata_io.readers.visium_hd import visium_hd  # noqa: PLC0415, RUF100 - Keep command help lightweight.

    result = visium_hd(
        input_path,
        elements=options["elements"] or None,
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
