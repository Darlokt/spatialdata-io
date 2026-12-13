"""Convert a classic Visium selection to Zarr.

Repeat ``--elements`` to require individual images or the linked spot pair.
Keep artifact paths lexical until the reader resolves them under the input
directory, including in staged workflow tasks.
"""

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
    from spatialdata_io.readers.visium._layout import Element

    class _VisiumOptions(RasterWriteOptions, ShapesWriteOptions):
        """Selected Visium sources, raster settings and writer options."""

        elements: tuple[Element, ...] | Literal["all"] | None
        dataset_id: str | None
        counts_source: Path | None
        fullres_image_file: Path | None
        make_var_names_unique: bool
        data_axes: str | None
        tiff_series: int | None
        scale_factors: tuple[int, ...] | Literal["auto"]
        chunks: int | tuple[int, int, int]
        path_policy: Literal["strict", "relaxed"]


@click.command(name="visium")
@dataset_io_options
@elements_option(
    ("spots", "fullres_image", "hires_image", "lowres_image"),
    help_text=(
        "Repeat for each required product. Spots include table and spot_circles. Defaults to spots, available "
        "previews and any supplied original."
    ),
)
@click.option(
    "--dataset-id",
    type=str,
    default=None,
    help="Library key and pixel frame prefix. Spots default to the HDF5 ID or filename prefix. "
    "Image-only reads default to local pixel frames.",
)
@click.option(
    "--counts-source",
    type=Path,
    default=None,
    help="Optional HDF5 file or MEX directory. Relative paths resolve below the dataset root.",
)
@click.option(
    "--fullres-image-file",
    type=Path,
    default=None,
    help="Optional full-resolution TIFF/BigTIFF/BTF, PNG or JPEG. Relative paths resolve below the dataset root.",
)
@click.option(
    "--make-var-names-unique/--no-make-var-names-unique",
    default=True,
    show_default=True,
    help="Add numeric suffixes to duplicate feature names. Preserve all columns and their original IDs.",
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
def visium_command(
    input_path: Path,
    output_path: Path,
    **options: Unpack[_VisiumOptions],
) -> None:
    """Read one Visium dataset and write it to a SpatialData store."""
    # Keep top-level CLI help independent of scientific reader imports.
    from spatialdata_io.readers.visium import visium  # noqa: PLC0415, RUF100

    result = visium(
        input_path,
        elements=options["elements"],
        dataset_id=options["dataset_id"],
        counts_source=options["counts_source"],
        fullres_image_file=options["fullres_image_file"],
        make_var_names_unique=options["make_var_names_unique"],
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
