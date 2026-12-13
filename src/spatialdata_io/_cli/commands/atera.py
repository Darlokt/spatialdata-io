"""Write selected native Atera ROI products to a SpatialData Zarr store."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Literal

import click

from spatialdata_io._cli._common import (
    chunks_option,
    dataset_io_options,
    elements_option,
    feature_types_callback,
    path_policy_option,
    raster_compressor_option,
    scale_factors_option,
    shapes_geometry_encoding_option,
)

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Unpack

    from spatialdata_io._cli._common import RasterWriteOptions, ShapesWriteOptions
    from spatialdata_io.readers.atera._layout import Box, Element, TableTarget

    class _AteraOptions(RasterWriteOptions, ShapesWriteOptions):
        """Values normalized by Click."""

        elements: tuple[Element, ...] | Literal["all"] | None
        table_cell_ids: tuple[int, ...]
        table_bbox: Box | None
        cell_boundary_bbox: Box | None
        he_alignment: Literal["auto", "similarity", "affine"]
        feature_types: tuple[str, ...] | Literal["all"] | None
        feature_ids: tuple[str, ...]
        transcript_feature_names: tuple[str, ...]
        table_target: TableTarget | Literal["none"]
        cell_boundary_level: int | None
        invalid_geometries: Literal["keep", "drop", "raise"]
        morphology_focus_level: int
        morphology_3d_level: int
        scale_factors: tuple[int, ...] | Literal["auto"]
        chunks: int | tuple[int, int, int] | tuple[int, int, int, int] | None
        path_policy: Literal["strict", "relaxed"]


@click.command(name="atera")
@dataset_io_options
@elements_option(
    (
        "table",
        "cell_labels",
        "nucleus_labels",
        "cell_boundaries",
        "nucleus_boundaries",
        "transcripts",
        "morphology_focus",
        "morphology_3d",
        "he_image",
        "if_image",
    ),
    help_text=("Repeat for each required output. Defaults to morphology_focus and cell_labels."),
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
    "--cell-boundary-bbox",
    type=(float, float, float, float),
    default=None,
    metavar="XMIN YMIN XMAX YMAX",
    help="XY window in µm for selecting gridded cell outlines.",
)
@click.option(
    "--he-alignment",
    type=click.Choice(("auto", "similarity", "affine")),
    default="auto",
    show_default=True,
    help="Use the H&E matrix or fall back to similarity in auto mode. Explicit fits use matching keypoints "
    "and require --elements he_image.",
)
@click.option(
    "--feature-types",
    callback=feature_types_callback,
    multiple=True,
    default=(),
    help="Table feature type, e.g. 'Gene Expression' (default). Repeat for more types, or pass all alone.",
)
@click.option(
    "--feature-ids",
    multiple=True,
    default=(),
    help="Exact matrix feature_id, e.g. ENSG00000103460 for TOX3. Gene symbols are not translated. "
    "Repeat for more IDs. Incompatible with --feature-types.",
)
@click.option(
    "--transcript-feature-names",
    multiple=True,
    default=(),
    help="Exact transcript name, e.g. TOX3. Filters --elements transcripts only. Repeat for more names.",
)
@click.option(
    "--table-target",
    type=click.Choice(["cell_labels", "cell_boundaries", "none"]),
    default="cell_labels",
    show_default=True,
    help="When selecting a table, include its target in --elements or use --table-target none for an unlinked table.",
)
@click.option(
    "--cell-boundary-level",
    type=click.IntRange(min=0),
    default=None,
    help="Gridded outline detail, finest first. Defaults to full-resolution polygons.",
)
@click.option(
    "--invalid-geometries",
    type=click.Choice(["keep", "drop", "raise"]),
    default="keep",
    show_default=True,
    help="How to handle invalid polygons.",
)
@click.option(
    "--morphology-focus-level",
    type=click.IntRange(min=0),
    default=0,
    show_default=True,
    help="Stored focus XY resolution, finest first.",
)
@click.option(
    "--morphology-3d-level",
    type=click.IntRange(min=0),
    default=0,
    show_default=True,
    help="Stored volume XY resolution, finest first. Keeps all Z planes.",
)
@scale_factors_option
@partial(chunks_option, allow_volume=True)
@raster_compressor_option
@shapes_geometry_encoding_option
@path_policy_option
def atera_command(input_path: Path, output_path: Path, **options: Unpack[_AteraOptions]) -> None:
    """Read one 10x Genomics Atera ROI."""
    from spatialdata_io.readers.atera import atera  # noqa: PLC0415

    target = options["table_target"]
    atera(
        input_path,
        elements=options["elements"],
        table_cell_ids=options["table_cell_ids"] or None,
        table_bbox=options["table_bbox"],
        cell_boundary_bbox=options["cell_boundary_bbox"],
        he_alignment=options["he_alignment"],
        feature_types=options["feature_types"],
        feature_ids=options["feature_ids"] or None,
        transcript_feature_names=options["transcript_feature_names"] or None,
        table_target=None if target == "none" else target,
        cell_boundary_level=options["cell_boundary_level"],
        invalid_geometries=options["invalid_geometries"],
        morphology_focus_level=options["morphology_focus_level"],
        morphology_3d_level=options["morphology_3d_level"],
        scale_factors=options["scale_factors"],
        chunks=options["chunks"],
        path_policy=options["path_policy"],
    ).write(
        output_path,
        raster_compressor=options["raster_compressor"],
        shapes_geometry_encoding=options["shapes_geometry_encoding"],
    )
