"""Translate explicit scan and mask selections for unattended PhenoCycler conversion.

Repeated associations keep paths relative to the input root. The command
constructs XY affines only during invocation and leaves registration and
scientific validation to the reader.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import click

from spatialdata_io._cli._common import (
    chunks_option,
    path_policy_option,
    raster_compressor_option,
    scale_factors_option,
    scan_io_options,
)

if TYPE_CHECKING:
    from typing import Literal, Unpack

    from spatialdata_io._cli._common import RasterWriteOptions
    from spatialdata_io.readers.phenocycler._layout import Element

    class _PhenoCyclerOptions(RasterWriteOptions):
        elements: tuple[Element, ...]
        regions: tuple[str, ...]
        label_files: tuple[tuple[str, Path], ...]
        labels_to_image: tuple[tuple[str, float, float, float, float, float, float], ...]
        channel_names: tuple[str, ...]
        scale_factors: tuple[int, ...] | Literal["auto"]
        chunks: int | tuple[int, int, int]
        path_policy: Literal["strict", "relaxed"]


@click.command(name="phenocycler")
@scan_io_options
@click.option(
    "--elements",
    multiple=True,
    default=(),
    type=click.Choice(("fullres_image", "companion_image", "instance_labels")),
    help="Repeat to replace the default fullres_image. Request both image products for a pair.",
)
@click.option(
    "--regions",
    multiple=True,
    default=(),
    help="Repeat exact scan stems. Default: all scans, or mapped scans for labels alone.",
)
@click.option(
    "--label-files",
    multiple=True,
    default=(),
    type=(str, click.Path(path_type=Path)),
    metavar="REGION FILE",
    help="Repeat for each instance_labels TIFF, relative to input. Default: none.",
)
@click.option(
    "--labels-to-image",
    multiple=True,
    default=(),
    type=(str, float, float, float, float, float, float),
    metavar="REGION A B C D E F",
    help="Repeat for each XY registration, rows (A B C) and (D E F). Default: equal grids.",
)
@click.option("--channel-names", multiple=True, default=(), help="Repeat per output channel. Default: measured names.")
@scale_factors_option
@chunks_option
@raster_compressor_option
@path_policy_option
def phenocycler_command(input_path: Path, output_path: Path, **options: Unpack[_PhenoCyclerOptions]) -> None:
    """Read PhenoCycler-Fusion, Instrument Manager or quantitative pathology scans."""
    # Keep the scientific imports out of command discovery and help.
    import numpy as np  # noqa: PLC0415, RUF100
    from spatialdata.transformations import Affine  # noqa: PLC0415, RUF100

    from spatialdata_io.readers.phenocycler import phenocycler  # noqa: PLC0415, RUF100

    files: dict[str, Path] = {}
    for region, path in options["label_files"]:
        if region in files:
            message = f"Repeated region {region!r}"
            raise click.BadParameter(message, param_hint="--label-files")
        files[region] = path
    registrations: dict[str, Affine] = {}
    for region, a, b, c, d, e, f in options["labels_to_image"]:
        if region in registrations:
            message = f"Repeated region {region!r}"
            raise click.BadParameter(message, param_hint="--labels-to-image")
        registrations[region] = Affine(
            np.array([[a, b, c], [d, e, f], [0.0, 0.0, 1.0]]), input_axes=("x", "y"), output_axes=("x", "y")
        )

    result = phenocycler(
        input_path,
        elements=options["elements"] or None,
        regions=options["regions"] or None,
        label_files=files or None,
        labels_to_image=registrations or None,
        channel_names=options["channel_names"] or None,
        scale_factors=options["scale_factors"],
        chunks=options["chunks"],
        path_policy=options["path_policy"],
    )
    result.write(output_path, raster_compressor=options["raster_compressor"])
