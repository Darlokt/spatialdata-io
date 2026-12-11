"""Write selected native Atera ROI products to a SpatialData Zarr store."""

from __future__ import annotations

from functools import partial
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

    class _AteraOptions(RasterWriteOptions, ShapesWriteOptions):
        include_table: bool
        include_cell_labels: bool
        include_nucleus_labels: bool
        include_cell_boundaries: bool
        include_nucleus_boundaries: bool
        include_transcripts: bool
        include_aligned_images: bool
        he_alignment: Literal["auto", "similarity", "affine"]
        invalid_geometries: Literal["keep", "drop", "raise"]
        path_policy: Literal["strict", "relaxed"]


def _level(_ctx: click.Context, param: click.Parameter, value: str) -> int | None:
    if value == "none":
        return None
    try:
        index = int(value)
    except ValueError as error:
        message = "use a nonnegative integer or 'none'"
        raise click.BadParameter(message, ctx=_ctx, param=param) from error
    return click.IntRange(min=0).convert(index, param, _ctx)


@click.command(name="atera")
@dataset_io_options
@click.option(
    "--include-table/--no-include-table", default=False, show_default=True, help="Materialize sparse cell counts."
)
@click.option(
    "--table-target",
    type=click.Choice(["cell_labels", "cell_boundaries", "none"]),
    default="cell_labels",
    show_default=True,
    help="Target of table rows, or none for an unlinked table.",
)
@click.option(
    "--feature-types", multiple=True, default=(), help="Feature type to include. Repeat for more types, or pass all."
)
@click.option(
    "--feature-ids", multiple=True, default=(), help="Stable matrix feature ID to include. Repeat for more IDs."
)
@click.option(
    "--table-cell-ids", multiple=True, type=int, default=(), help="Packed cell ID to include. Repeat for more IDs."
)
@click.option(
    "--table-bbox",
    type=(float, float, float, float),
    default=None,
    metavar="XMIN YMIN XMAX YMAX",
    help="XY window in µm for selecting table rows.",
)
@click.option(
    "--include-cell-labels/--no-include-cell-labels", default=True, show_default=True, help="Include the cell mask."
)
@click.option(
    "--include-nucleus-labels/--no-include-nucleus-labels",
    default=False,
    show_default=True,
    help="Include the nucleus mask.",
)
@click.option(
    "--include-cell-boundaries/--no-include-cell-boundaries",
    default=False,
    show_default=True,
    help="Include cell polygons.",
)
@click.option(
    "--cell-boundary-level", type=click.IntRange(min=0), default=None, help="Stored gridded cell outline detail level."
)
@click.option(
    "--cell-boundary-bbox",
    type=(float, float, float, float),
    default=None,
    metavar="XMIN YMIN XMAX YMAX",
    help="XY window in µm for selecting gridded cell outlines.",
)
@click.option(
    "--include-nucleus-boundaries/--no-include-nucleus-boundaries",
    default=False,
    show_default=True,
    help="Include nucleus polygons.",
)
@click.option(
    "--invalid-geometries",
    type=click.Choice(["keep", "drop", "raise"]),
    default="keep",
    show_default=True,
    help="How to handle invalid polygons.",
)
@click.option(
    "--include-transcripts/--no-include-transcripts", default=False, show_default=True, help="Include raw transcripts."
)
@click.option(
    "--transcript-features",
    multiple=True,
    default=(),
    help="Transcript feature name to include. Repeat for more names.",
)
@click.option(
    "--morphology-level",
    callback=_level,
    default="0",
    metavar="N|none",
    show_default=True,
    help="XY resolution of the 2D focus image, finest first. Use none to omit it.",
)
@click.option(
    "--morphology-3d-level",
    callback=_level,
    default="none",
    metavar="N|none",
    show_default=True,
    help="XY resolution of the 3D stack, finest first. Keeps all Z planes. Use none to omit it.",
)
@click.option(
    "--include-aligned-images/--no-include-aligned-images",
    default=False,
    show_default=True,
    help="Include post-run H&E and IF images.",
)
@click.option(
    "--he-alignment",
    type=click.Choice(("auto", "similarity", "affine")),
    default="auto",
    show_default=True,
    help="Use the H&E matrix or fall back to affine in auto mode. Explicit fits use matching keypoints "
    "and require --include-aligned-images.",
)
@scale_factors_option
@partial(chunks_option, allow_volume=True)
@raster_compressor_option
@shapes_geometry_encoding_option
@path_policy_option
def atera_command(  # noqa: PLR0913
    input_path: Path,
    output_path: Path,
    *,
    table_target: Literal["cell_labels", "cell_boundaries", "none"],
    feature_types: tuple[str, ...],
    feature_ids: tuple[str, ...],
    table_cell_ids: tuple[int, ...],
    table_bbox: tuple[float, float, float, float] | None,
    cell_boundary_level: int | None,
    cell_boundary_bbox: tuple[float, float, float, float] | None,
    transcript_features: tuple[str, ...],
    morphology_level: int | None,
    morphology_3d_level: int | None,
    scale_factors: tuple[int, ...] | Literal["auto"],
    chunks: int | tuple[int, int, int] | tuple[int, int, int, int] | None,
    **options: Unpack[_AteraOptions],
) -> None:
    """Read one 10x Genomics Atera ROI and write a SpatialData store."""
    from spatialdata_io.readers.atera import atera  # noqa: PLC0415

    atera(
        input_path,
        table_target=None if table_target == "none" else table_target,
        feature_types="all" if feature_types == ("all",) else feature_types or None,
        feature_ids=feature_ids or None,
        table_cell_ids=table_cell_ids or None,
        table_bbox=table_bbox,
        cell_boundary_level=cell_boundary_level,
        cell_boundary_bbox=cell_boundary_bbox,
        transcript_features=transcript_features or None,
        morphology_level=morphology_level,
        morphology_3d_level=morphology_3d_level,
        scale_factors=scale_factors,
        chunks=chunks,
        include_table=options["include_table"],
        include_cell_labels=options["include_cell_labels"],
        include_nucleus_labels=options["include_nucleus_labels"],
        include_cell_boundaries=options["include_cell_boundaries"],
        include_nucleus_boundaries=options["include_nucleus_boundaries"],
        include_transcripts=options["include_transcripts"],
        include_aligned_images=options["include_aligned_images"],
        he_alignment=options["he_alignment"],
        invalid_geometries=options["invalid_geometries"],
        path_policy=options["path_policy"],
    ).write(
        output_path,
        raster_compressor=options["raster_compressor"],
        shapes_geometry_encoding=options["shapes_geometry_encoding"],
    )
