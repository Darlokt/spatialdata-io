"""Convert one MCMICRO sample to a SpatialData store.

Forward repeatable product, core and method options in command-line order.
Leave absent selections and relative marker paths for the reader to resolve
against the run directory. Only the writer receives the raster compressor.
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
)

if TYPE_CHECKING:
    from typing import Unpack

    from spatialdata_io._cli._common import RasterWriteOptions
    from spatialdata_io.readers.mcmicro._layout import Element

    class _McmicroOptions(RasterWriteOptions):
        """Describe the values normalized by Click."""

        elements: tuple[Element, ...] | Literal["all"] | None
        dataset_id: str | None
        core_ids: tuple[int, ...]
        segmentation_methods: tuple[str, ...]
        pipeline: Literal["labsyspharm", "nf_core"] | None
        markers_file: Path | None
        scale_factors: tuple[int, ...] | Literal["auto"]
        chunks: int | tuple[int, int, int]
        path_policy: Literal["strict", "relaxed"]


@click.command(name="mcmicro")
@dataset_io_options
@elements_option(
    ("registered_image", "background_subtracted_image", "core_images", "tissue_masks", "segmentations", "table"),
    help_text=(
        "Repeat for required products. Defaults to registration, declared correction, TMA cores and masks, "
        "and available segmentations and measurements. Table includes its target labels."
    ),
)
@click.option("--dataset-id", type=str, default=None, help="Exact sample ID. Inferred for a single registration.")
@click.option(
    "--core-ids",
    multiple=True,
    default=(),
    type=click.IntRange(min=1),
    help="Repeat to select numbered TMA cores. Defaults to all cores.",
)
@click.option(
    "--segmentation-methods",
    multiple=True,
    default=(),
    type=str,
    help="Repeat method IDs. Use mesmer for nf-core's deepcell_mesmer or the text before the first hyphen "
    "in a labsyspharm segmentation folder. Defaults to all methods.",
)
@click.option(
    "--pipeline",
    default=None,
    type=click.Choice(["labsyspharm", "nf_core"]),
    help="Producer layout. Defaults to automatic detection.",
)
@click.option(
    "--markers-file",
    default=None,
    type=Path,
    help="Original marker CSV relative to the input root or absolute. Defaults to the pipeline panel.",
)
@scale_factors_option
@chunks_option
@raster_compressor_option
@path_policy_option
def mcmicro_command(input_path: Path, output_path: Path, **options: Unpack[_McmicroOptions]) -> None:
    """Read MCMICRO outputs, then write the SpatialData store."""
    from spatialdata_io.readers.mcmicro import mcmicro  # noqa: PLC0415, RUF100 - Keep CLI help lightweight.

    result = mcmicro(
        input_path,
        elements=options["elements"],
        dataset_id=options["dataset_id"],
        core_ids=options["core_ids"] or None,
        segmentation_methods=options["segmentation_methods"] or None,
        pipeline=options["pipeline"],
        markers_file=options["markers_file"],
        scale_factors=options["scale_factors"],
        chunks=options["chunks"],
        path_policy=options["path_policy"],
    )
    result.write(output_path, raster_compressor=options["raster_compressor"])
