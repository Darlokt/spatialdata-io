"""Write selected CODEX regions to a SpatialData Zarr store.

Translate repeated selectors, mask files and XY affines for the Python
reader. It owns Processor associations and QPTIFF eligibility. Pass
compression and shape encoding directly to the Zarr writer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import click

from spatialdata_io._cli._common import (
    chunks_option,
    elements_option,
    path_policy_option,
    raster_compressor_option,
    region_affines,
    region_files,
    scale_factors_option,
    scan_io_options,
    shapes_geometry_encoding_option,
    xy_affine,
)

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Unpack

    from spatialdata_io._cli._common import RasterWriteOptions, ShapesWriteOptions
    from spatialdata_io.readers.codex._layout import Element

    class _CodexOptions(RasterWriteOptions, ShapesWriteOptions):
        """Describe the values normalized by Click."""

        regions: tuple[str, ...]
        elements: tuple[Element, ...] | Literal["all"] | None
        table_target: Literal["cell_circles", "cell_labels"]
        compensation: Literal["compensated", "uncompensated"] | None
        cell_table_file: str | None
        fullres_image_file: str | None
        experiment_file: str | None
        table_pixel_size_um: float | None
        image_to_table: tuple[float, float, float, float, float, float] | None
        data_axes: str | None
        tiff_series: int | None
        scale_factors: tuple[int, ...] | Literal["auto"]
        chunks: int | tuple[int, int, int]
        label_files: tuple[tuple[str, str], ...]
        labels_to_image: tuple[tuple[str, float, float, float, float, float, float], ...]
        path_policy: Literal["strict", "relaxed"]


@click.command(name="codex")
@scan_io_options
@elements_option(
    ("table", "cell_circles", "cell_labels", "fullres_image"),
    help_text=("Repeat to replace the default available images and tables with circles. Include the table target."),
)
@click.option(
    "--regions",
    multiple=True,
    default=(),
    help="Use flat for anonymous files, reg001 for region 1, or the full unnumbered scan stem. Repeat in output "
    "order. Defaults to all regions, or mapped regions for labels alone.",
)
@click.option(
    "--cell-table-file", type=str, metavar="PATH", default=None, help="CSV or FCS relative to input. Default: discover."
)
@click.option(
    "--fullres-image-file",
    type=str,
    metavar="PATH",
    default=None,
    help="Stitched TIFF, CIM or Fusion QPTIFF relative to input. Fusion requires this option and cells. "
    "Default: discover TIFF or regional CIM references.",
)
@click.option(
    "--label-files",
    multiple=True,
    default=(),
    type=(str, str),
    metavar="REGION FILE",
    help="Repeat to associate a mask relative to input. Default: none.",
)
@click.option(
    "--experiment-file",
    type=str,
    metavar="PATH",
    default=None,
    help="Acquisition JSON relative to input. Default: none.",
)
@click.option(
    "--compensation",
    default=None,
    type=click.Choice(["compensated", "uncompensated"]),
    help="Require this signal. Default: either unambiguous variant.",
)
@click.option(
    "--table-pixel-size-um",
    default=None,
    type=float,
    help="Micrometres per native table pixel. Default: experiment calibration when supplied, otherwise pixels.",
)
@click.option(
    "--image-to-table",
    default=None,
    type=(float,) * 6,
    metavar="A B C D E F",
    help="Reference to cell XY affine rows. Default: independent frames.",
)
@click.option(
    "--labels-to-image",
    multiple=True,
    default=(),
    type=(str,) + (float,) * 6,
    metavar="REGION A B C D E F",
    help="Mask to image XY affine rows. Default: equal grids.",
)
@click.option(
    "--table-target",
    type=click.Choice(["cell_circles", "cell_labels"]),
    default="cell_circles",
    show_default=True,
    help="Element annotated by each table.",
)
@click.option("--data-axes", type=str, default=None, help="Source TIFF axes, for example CYX for an unlabeled stack.")
@click.option("--tiff-series", type=click.IntRange(min=0), default=None, help="Zero-based TIFF series selection.")
@scale_factors_option
@chunks_option
@raster_compressor_option
@shapes_geometry_encoding_option
@path_policy_option
def codex_command(input_path: Path, output_path: Path, **options: Unpack[_CodexOptions]) -> None:
    """Read CODEX Processor tables and regional images.

    Use akoya-qptiff for standalone scans or paired encodings. A CIM
    reference requires cells or a matching Processor region.
    """
    from spatialdata_io.readers.codex import codex  # noqa: PLC0415, RUF100 - Keep CLI help lightweight.

    transform = options["image_to_table"]
    result = codex(
        input_path,
        elements=options["elements"],
        regions=options["regions"] or None,
        cell_table_file=options["cell_table_file"],
        fullres_image_file=options["fullres_image_file"],
        label_files=region_files(options["label_files"]),
        experiment_file=options["experiment_file"],
        compensation=options["compensation"],
        table_pixel_size_um=options["table_pixel_size_um"],
        image_to_table=None if transform is None else xy_affine(transform),
        labels_to_image=region_affines(options["labels_to_image"]),
        table_target=options["table_target"],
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
