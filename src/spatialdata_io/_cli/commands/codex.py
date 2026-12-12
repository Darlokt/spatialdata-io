"""Write selected CODEX regions to a SpatialData Zarr store.

The command accepts a processed dataset or a CIM scan. An explicit XY affine
maps image pixels into a selected table's native coordinates. Region order
and raster options pass through to the public CODEX reader.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

import click

from spatialdata_io._cli._common import (
    chunks_option,
    path_policy_option,
    raster_compressor_option,
    scale_factors_option,
    scan_io_options,
    shapes_geometry_encoding_option,
)

if TYPE_CHECKING:
    from typing import Unpack

    from spatialdata_io._cli._common import RasterWriteOptions, ShapesWriteOptions
    from spatialdata_io.readers.codex._layout import Element

    class _CodexOptions(RasterWriteOptions, ShapesWriteOptions):
        """Describe the values normalized by Click."""

        regions: tuple[str, ...]
        elements: tuple[Element, ...]
        table_target: Literal["cell_circles", "cell_labels"]
        compensation: Literal["compensated", "uncompensated"] | None
        cell_table_file: Path | None
        fullres_image_file: Path | None
        experiment_file: Path | None
        pixel_size_um: float | None
        image_to_table: tuple[float, float, float, float, float, float] | None
        data_axes: str | None
        tiff_series: int | None
        scale_factors: tuple[int, ...] | Literal["auto"]
        chunks: int | tuple[int, int, int]
        label_files: tuple[tuple[str, Path], ...]
        labels_to_image: tuple[tuple[str, float, float, float, float, float, float], ...]
        path_policy: Literal["strict", "relaxed"]


@click.command(name="codex")
@scan_io_options
@click.option(
    "--elements",
    multiple=True,
    default=(),
    type=click.Choice(("table", "cell_circles", "cell_labels", "fullres_image")),
    help="Repeat to replace the default available images and tables with circles. Include the table target.",
)
@click.option(
    "--regions",
    multiple=True,
    default=(),
    help="Repeat selectors in output order. Default: all, or mapped regions for labels alone.",
)
@click.option("--cell-table-file", type=Path, default=None, help="CSV or FCS relative to input. Default: discover.")
@click.option(
    "--fullres-image-file", type=Path, default=None, help="TIFF or CIM QPTIFF relative to input. Default: discover."
)
@click.option(
    "--label-files",
    multiple=True,
    default=(),
    type=(str, Path),
    metavar="REGION FILE",
    help="Repeat to associate a mask relative to input. Default: none.",
)
@click.option("--experiment-file", type=Path, default=None, help="Acquisition JSON relative to input. Default: none.")
@click.option(
    "--compensation",
    default=None,
    type=click.Choice(["compensated", "uncompensated"]),
    help="Require this signal. Default: either unambiguous variant.",
)
@click.option(
    "--pixel-size-um",
    default=None,
    type=float,
    help="Micrometres per cell pixel. Default: uncalibrated unless experiment supplied.",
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
    """Read CODEX regional tables, stitched images or Instrument Manager scans."""
    import numpy as np  # noqa: PLC0415 - Keep help lightweight.
    from spatialdata.transformations import Affine  # noqa: PLC0415 - Construct only on invocation.

    from spatialdata_io.readers.codex import codex  # noqa: PLC0415, RUF100 - Keep CLI help lightweight.

    def affine(values: tuple[float, float, float, float, float, float]) -> Affine:
        a, b, c, d, e, f = values
        return Affine(np.array([[a, b, c], [d, e, f], [0.0, 0.0, 1.0]]), input_axes=("x", "y"), output_axes=("x", "y"))

    files: dict[str, Path] = {}
    for name, file in options["label_files"]:
        if name in files:
            msg = f"Repeated region {name!r}"
            raise click.BadParameter(msg, param_hint="--label-files")
        files[name] = file
    registrations: dict[str, Affine] = {}
    for name, a, b, c, d, e, f in options["labels_to_image"]:
        if name in registrations:
            msg = f"Repeated region {name!r}"
            raise click.BadParameter(msg, param_hint="--labels-to-image")
        registrations[name] = affine((a, b, c, d, e, f))
    transform = options["image_to_table"]
    result = codex(
        input_path,
        elements=options["elements"] or None,
        regions=options["regions"] or None,
        cell_table_file=options["cell_table_file"],
        fullres_image_file=options["fullres_image_file"],
        label_files=files or None,
        experiment_file=options["experiment_file"],
        compensation=options["compensation"],
        pixel_size_um=options["pixel_size_um"],
        image_to_table=None if transform is None else affine(transform),
        labels_to_image=registrations or None,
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
