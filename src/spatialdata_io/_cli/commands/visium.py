"""Convert a classic Visium selection to Zarr.

Repeat ``--elements`` to require individual images or the linked spot pair.
Keep artifact paths lexical until the reader resolves them under the input
directory, including in staged workflow tasks. Bind compression and geometry
encoding separately so only reader options reach ``visium()``.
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
    from typing import TypedDict, Unpack

    from spatialdata_io._cli._common import RasterCompressor, ShapesGeometryEncoding
    from spatialdata_io.readers.visium._layout import Element

    # Keep this closed type under TYPE_CHECKING. The reader accepts only
    # these keywords, and Python before 3.15 lacks closed=True at runtime.
    class _VisiumOptions(TypedDict, closed=True):
        """Reader arguments after Click has normalized repeated options and paths."""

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
    *,
    raster_compressor: RasterCompressor | None,
    shapes_geometry_encoding: ShapesGeometryEncoding | None,
    **options: Unpack[_VisiumOptions],
) -> None:
    """Read one Visium dataset and write it to a SpatialData store."""
    # Keep top-level CLI help independent of scientific reader imports.
    from spatialdata_io.readers.visium import visium  # noqa: PLC0415, RUF100

    result = visium(input_path, **options)
    result.write(output_path, raster_compressor=raster_compressor, shapes_geometry_encoding=shapes_geometry_encoding)
