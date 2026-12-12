"""Convert selected seqFISH ROI products to a SpatialData store."""

from __future__ import annotations

from typing import TYPE_CHECKING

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
    from pathlib import Path
    from typing import Literal, Unpack

    from spatialdata_io._cli._common import RasterWriteOptions, ShapesWriteOptions
    from spatialdata_io.readers.seqfish._layout import Element

    class _SeqfishOptions(RasterWriteOptions, ShapesWriteOptions):
        """Describe the values normalized by the Click command."""

        elements: tuple[Element, ...]
        rois: tuple[str, ...]
        table_target: Literal["cell_labels", "cell_boundaries", "cell_circles", "none"]
        invalid_geometries: Literal["keep", "drop", "raise"]
        scale_factors: tuple[int, ...] | Literal["auto"]
        chunks: int | tuple[int, int, int]
        path_policy: Literal["strict", "relaxed"]


@click.command(name="seqfish")
@dataset_io_options
@click.option(
    "--elements",
    type=click.Choice(["table", "dapi_image", "cell_labels", "transcripts", "cell_boundaries", "cell_circles"]),
    multiple=True,
    default=(),
    help="Repeat to replace the default selection of table, dapi_image, cell_labels, transcripts and cell_boundaries.",
)
@click.option(
    "--rois",
    type=str,
    multiple=True,
    default=(),
    help="Repeat exact ROI prefixes in reading order. Defaults to all matching prefixes.",
)
@click.option(
    "--table-target",
    type=click.Choice(["cell_labels", "cell_boundaries", "cell_circles", "none"]),
    default="cell_labels",
    show_default=True,
    help="When selecting a table, include its target in --elements or use --table-target none for an unlinked table.",
)
@click.option(
    "--invalid-geometries",
    type=click.Choice(["keep", "drop", "raise"]),
    default="keep",
    show_default=True,
    help="How to handle invalid boundary topology.",
)
@scale_factors_option
@chunks_option
@raster_compressor_option
@shapes_geometry_encoding_option
@path_policy_option
def seqfish_command(input_path: Path, output_path: Path, **options: Unpack[_SeqfishOptions]) -> None:
    """Read seqFISH, then write the requested SpatialData store."""
    from spatialdata_io.readers.seqfish import seqfish  # noqa: PLC0415, RUF100 - Keep CLI help lightweight.

    result = seqfish(
        input_path,
        elements=options["elements"] or None,
        rois=options["rois"] or None,
        table_target=None if options["table_target"] == "none" else options["table_target"],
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
