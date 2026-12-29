"""Command converting one Curio Seeker sample export."""

from __future__ import annotations

from typing import TYPE_CHECKING

import click

from spatialdata_io._cli._common import dataset_io_options, path_policy_option, shapes_geometry_encoding_option

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Literal

    from spatialdata_io._cli._common import ShapesGeometryEncoding


@click.command(name="curio")
@dataset_io_options
@click.option("--analysis", is_flag=True, show_default="off", help="Add all four external Seeker analysis reports.")
@shapes_geometry_encoding_option
@path_policy_option
def curio_command(
    *,
    input_path: Path,
    output_path: Path,
    analysis: bool,
    path_policy: Literal["strict", "relaxed"],
    shapes_geometry_encoding: ShapesGeometryEncoding | None,
) -> None:
    """Read a Curio Seeker sample."""
    # Keep top-level CLI help independent of scientific reader imports.
    from spatialdata_io.readers.curio import curio  # noqa: PLC0415, RUF100

    result = curio(input_path, analysis=analysis, path_policy=path_policy)
    result.write(output_path, shapes_geometry_encoding=shapes_geometry_encoding)
