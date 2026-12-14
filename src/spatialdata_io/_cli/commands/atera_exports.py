"""Export native Atera molecules or reconstruct a single Atera expression archive."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import click

from spatialdata_io._cli._common import path_policy_option

if TYPE_CHECKING:
    from typing import Literal


@click.command(name="write-atera-proseg")
@click.option(
    "--input",
    "input_path",
    "-i",
    type=click.Path(path_type=Path, exists=True, file_okay=False),
    required=True,
    help="Atera ROI containing experiment.spatial.",
)
@click.option(
    "--output",
    "output_path",
    "-o",
    type=click.Path(path_type=Path, dir_okay=False),
    required=True,
    help="New Parquet file for Proseg.",
)
@path_policy_option
def write_atera_proseg_command(input_path: Path, output_path: Path, path_policy: Literal["strict", "relaxed"]) -> None:
    """Experimental writer for Atera transcripts in Proseg's Xenium format."""
    from spatialdata_io.writers.atera import write_atera_proseg  # noqa: PLC0415

    write_atera_proseg(input_path, output_path, path_policy=path_policy)


@click.command(name="write-atera-cell-feature-matrix")
@click.option(
    "--input",
    "input_path",
    "-i",
    type=click.Path(path_type=Path, exists=True, file_okay=False),
    required=True,
    help="SpatialData Zarr store containing an Atera table.",
)
@click.option(
    "--output",
    "output_path",
    "-o",
    type=click.Path(path_type=Path, dir_okay=False),
    required=True,
    help="New matrix Zarr ZIP file.",
)
@click.option("--table-name", default="table", show_default=True, help="SpatialData table key.")
@click.option("--x-layer", default=None, show_default="X", help="Raw count layer.")
@click.option(
    "--major-axis",
    type=click.Choice(["cell", "feature"]),
    default="cell",
    show_default=True,
    help="Store CSR by cell or CSC by feature.",
)
def write_atera_cell_feature_matrix_command(
    input_path: Path, output_path: Path, table_name: str, x_layer: str | None, major_axis: Literal["cell", "feature"]
) -> None:
    """Experimental writer for an Atera cell-feature matrix from a SpatialData table."""
    from spatialdata import read_zarr  # noqa: PLC0415

    from spatialdata_io.writers.atera import write_atera_cell_feature_matrix  # noqa: PLC0415

    data = read_zarr(input_path, selection=("tables",))
    write_atera_cell_feature_matrix(data, output_path, table_name=table_name, x_layer=x_layer, major_axis=major_axis)
