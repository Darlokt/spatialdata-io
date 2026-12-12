"""ISS command."""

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
)

if TYPE_CHECKING:
    from typing import Unpack

    from spatialdata_io._cli._common import RasterWriteOptions
    from spatialdata_io.experimental.iss._layout import Element

    class _IssOptions(RasterWriteOptions):
        """Describe the typed values produced by the ISS Click options."""

        elements: tuple[Element, ...]
        fullres_image_file: Path | None
        cell_labels_file: Path | None
        table_file: Path | None
        make_var_names_unique: bool
        label_id_column: str | None
        data_axes: str | None
        scale_factors: tuple[int, ...] | Literal["auto"]
        chunks: int | tuple[int, int, int]
        path_policy: Literal["strict", "relaxed"]


@click.command(name="iss")
@dataset_io_options
@click.option(
    "--elements",
    type=click.Choice(("fullres_image", "cell_labels", "table")),
    multiple=True,
    default=(),
    help="Repeat to require selected products. Defaults to all three. Table requires cell_labels.",
)
@click.option(
    "--fullres-image-file",
    type=Path,
    default=None,
    help="Intensity TIFF under the input root or absolute. Defaults to raw.ome.tif.",
)
@click.option(
    "--cell-labels-file", type=Path, default=None, help="Integer segmentation TIFF. Defaults to label.ome.tif."
)
@click.option("--table-file", type=Path, default=None, help="Linked expression and annotations. Defaults to iss.h5ad.")
@click.option(
    "--make-var-names-unique/--no-make-var-names-unique",
    default=True,
    show_default=True,
    help="Suffix duplicate feature names.",
)
@click.option(
    "--label-id-column",
    type=str,
    default=None,
    help="Exact integer obs field. Defaults to ASCII decimal observation names.",
)
@click.option("--data-axes", type=str, default=None, help="Image axes such as CYX. Defaults to the declared axes.")
@scale_factors_option
@chunks_option
@raster_compressor_option
@path_policy_option
def iss_command(input_path: Path, output_path: Path, **options: Unpack[_IssOptions]) -> None:
    """Convert selected products of an experimental ISS field to a SpatialData store."""
    from spatialdata_io.experimental.iss import iss  # noqa: PLC0415, RUF100 - Keep CLI help lightweight.

    result = iss(
        input_path,
        elements=options["elements"] or None,
        fullres_image_file=options["fullres_image_file"],
        cell_labels_file=options["cell_labels_file"],
        table_file=options["table_file"],
        make_var_names_unique=options["make_var_names_unique"],
        label_id_column=options["label_id_column"],
        data_axes=options["data_axes"],
        scale_factors=options["scale_factors"],
        chunks=options["chunks"],
        path_policy=options["path_policy"],
    )
    result.write(output_path, raster_compressor=options["raster_compressor"])
