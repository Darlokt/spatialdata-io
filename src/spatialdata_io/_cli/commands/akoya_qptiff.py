"""Translate explicit scan and mask selections for unattended Akoya QPTIFF conversion.

Repeated associations keep paths relative to the input root. The command
constructs XY affines only during invocation and leaves registration and
scientific validation to the reader. Compression applies only when writing
the returned SpatialData to Zarr.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import click

from spatialdata_io._cli._common import (
    chunks_option,
    elements_option,
    path_policy_option,
    raster_compressor_option,
    region_affines,
    region_files,
    scale_factors_option,
    scan_io_options,
)

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Literal, Unpack

    from spatialdata_io._cli._common import RasterWriteOptions
    from spatialdata_io.readers.akoya_qptiff._layout import Element

    class _AkoyaQptiffOptions(RasterWriteOptions):
        """Scan selections and literal region associations before grouping."""

        elements: tuple[Element, ...] | Literal["all"] | None
        regions: tuple[str, ...]
        label_files: tuple[tuple[str, str], ...]
        labels_to_image: tuple[tuple[str, float, float, float, float, float, float], ...]
        channel_names: tuple[str, ...]
        scale_factors: tuple[int, ...] | Literal["auto"]
        chunks: int | tuple[int, int, int]
        path_policy: Literal["strict", "relaxed"]


@click.command(name="akoya-qptiff")
@scan_io_options
@elements_option(
    ("fullres_image", "companion_image", "instance_labels"),
    help_text=("Repeat to replace the default fullres_image. Request both image products for a pair."),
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
    type=(str, str),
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
@click.option(
    "--channel-names",
    multiple=True,
    default=(),
    help="Rename all channels in measurement order. Repeat once per channel. The same labels apply to every image "
    "without filtering or reordering channels. Defaults to measured names.",
)
@scale_factors_option
@chunks_option
@raster_compressor_option
@path_policy_option
def akoya_qptiff_command(input_path: Path, output_path: Path, **options: Unpack[_AkoyaQptiffOptions]) -> None:
    """Read standalone Akoya QPTIFF or QPI component scans.

    Select PhenoCycler-Fusion or Instrument Manager scans, paired encodings
    and optional masks. Use codex for Processor cell measurements.
    """
    from spatialdata_io.readers.akoya_qptiff import akoya_qptiff  # noqa: PLC0415, RUF100

    result = akoya_qptiff(
        input_path,
        elements=options["elements"],
        regions=options["regions"] or None,
        label_files=region_files(options["label_files"]),
        labels_to_image=region_affines(options["labels_to_image"]),
        channel_names=options["channel_names"] or None,
        scale_factors=options["scale_factors"],
        chunks=options["chunks"],
        path_policy=options["path_policy"],
    )
    result.write(output_path, raster_compressor=options["raster_compressor"])
