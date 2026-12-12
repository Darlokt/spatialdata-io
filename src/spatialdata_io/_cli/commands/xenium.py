"""Convert selected Xenium elements to a SpatialData store."""

from __future__ import annotations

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
    from pathlib import Path
    from typing import Unpack

    from spatialdata_io._cli._common import RasterWriteOptions, ShapesWriteOptions
    from spatialdata_io.readers.xenium._layout import Element, TableTarget

    class _XeniumOptions(RasterWriteOptions, ShapesWriteOptions):
        """Values normalized by Click."""

        elements: tuple[Element, ...]
        feature_types: tuple[str, ...] | Literal["all"] | None
        table_target: TableTarget | Literal["none"]
        invalid_geometries: Literal["keep", "drop", "raise"]
        he_alignment: Literal["auto", "similarity", "affine"]
        analysis: bool
        scale_factors: tuple[int, ...] | Literal["auto"]
        chunks: int | tuple[int, int, int]
        path_policy: Literal["strict", "relaxed"]


def _feature_types(
    _context: click.Context, _parameter: click.Parameter, values: tuple[str, ...]
) -> tuple[str, ...] | Literal["all"] | None:
    """Accept exact matrix types or the sole all-types selector."""
    if values == ("all",):
        return "all"
    if "all" in values:
        message = "Pass exact feature types, or --feature-types all alone."
        raise click.BadParameter(message)
    return values or None


@click.command(name="xenium")
@dataset_io_options
@click.option(
    "--elements",
    type=click.Choice(
        [
            "table",
            "cell_labels",
            "nucleus_labels",
            "cell_boundaries",
            "nucleus_boundaries",
            "cell_circles",
            "transcripts",
            "morphology_focus",
            "morphology_mip",
            "he_image",
            "if_image",
        ]
    ),
    multiple=True,
    default=(),
    help="Repeat for each required element. By default read the table, masks, polygons, transcripts, "
    "focus and any H&E and IF images.",
)
@click.option(
    "--feature-types",
    multiple=True,
    default=(),
    callback=_feature_types,
    help="Repeat exact feature types for X, or pass 'all' alone. Defaults to gene and protein expression.",
)
@click.option(
    "--table-target",
    type=click.Choice(["cell_labels", "cell_boundaries", "cell_circles", "none"]),
    default="cell_labels",
    show_default=True,
    help="Selected element annotated by the table, or 'none' for an unlinked table.",
)
@click.option(
    "--invalid-geometries",
    type=click.Choice(["keep", "drop", "raise"]),
    default="keep",
    show_default=True,
    help="Keep invalid source polygons, drop their entities, or fail.",
)
@click.option(
    "--he-alignment",
    type=click.Choice(["auto", "similarity", "affine"]),
    default="auto",
    show_default=True,
    help="Use the H&E matrix or fall back to affine in auto mode. Explicit fits require H&E keypoints.",
)
@click.option(
    "--analysis", is_flag=True, show_default="off", help="Add 10x clusterings and projections to the selected table."
)
@scale_factors_option
@chunks_option
@raster_compressor_option
@shapes_geometry_encoding_option
@path_policy_option
def xenium_command(input_path: Path, output_path: Path, **options: Unpack[_XeniumOptions]) -> None:
    """Read Xenium, then write the requested SpatialData store."""
    from spatialdata_io.readers.xenium import xenium  # noqa: PLC0415, RUF100 - Keep CLI help lightweight.

    target = options["table_target"]
    result = xenium(
        input_path,
        elements=options["elements"] or None,
        feature_types=options["feature_types"],
        table_target=None if target == "none" else target,
        invalid_geometries=options["invalid_geometries"],
        he_alignment=options["he_alignment"],
        analysis=options["analysis"],
        scale_factors=options["scale_factors"],
        chunks=options["chunks"],
        path_policy=options["path_policy"],
    )
    result.write(
        output_path,
        raster_compressor=options["raster_compressor"],
        shapes_geometry_encoding=options["shapes_geometry_encoding"],
    )
