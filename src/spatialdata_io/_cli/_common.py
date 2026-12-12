"""Shared mechanics for private SpatialData IO commands."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import click

from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS, DEFAULT_VOLUME_CHUNKS

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import TypedDict

    class RasterWriteOptions(TypedDict):
        raster_compressor: dict[Literal["lz4", "zstd"], int] | None

    class ShapesWriteOptions(TypedDict):
        shapes_geometry_encoding: Literal["WKB", "geoarrow"] | None


_IMAGE_RANK = 3
_VOLUME_RANK = 4
_SCALE_FACTOR_RANGE = click.IntRange(min=2)


def dataset_io_options[**P](function: Callable[P, None]) -> Callable[P, None]:
    """Add the common dataset-root and output-store options."""
    return _io_options(function, allow_file=False)


def scan_io_options[**P](function: Callable[P, None]) -> Callable[P, None]:
    """Accept an individual scan or a dataset directory and an output store."""
    return _io_options(function, allow_file=True)


def _io_options[**P](function: Callable[P, None], *, allow_file: bool) -> Callable[P, None]:
    with_output = click.option(
        "--output",
        "output_path",
        "-o",
        type=click.Path(path_type=Path, file_okay=False),
        help="Path to the output SpatialData Zarr store.",
        required=True,
    )(function)
    return click.option(
        "--input",
        "input_path",
        "-i",
        type=click.Path(path_type=Path, exists=True, file_okay=allow_file, dir_okay=True),
        help="Input dataset directory or individual file." if allow_file else "Path to the input dataset directory.",
        required=True,
    )(with_output)


def path_policy_option[**P](function: Callable[P, None]) -> Callable[P, None]:
    """Add the shared ``--path-policy`` option as the last option of a dataset command."""
    return click.option(
        "--path-policy",
        type=click.Choice(["strict", "relaxed"]),
        default="strict",
        show_default=True,
        help=(
            "Symlinks inside the input dataset: 'strict' requires every artifact and relative file option "
            "to resolve inside it; 'relaxed' also accepts symlinks to targets elsewhere, as in git-annex or DVC "
            "datasets."
        ),
    )(function)


def _chunks(
    _context: click.Context, _parameter: click.Parameter, values: tuple[int, ...], *, allow_volume: bool
) -> int | tuple[int, int, int] | tuple[int, int, int, int] | None:
    """Normalize scalar, CYX or CZYX sizes."""
    if not values and allow_volume:
        return None
    if len(values) == 1:
        return values[0]
    if len(values) == _IMAGE_RANK:
        return (values[0], values[1], values[2])
    if allow_volume and len(values) == _VOLUME_RANK:
        return (values[0], values[1], values[2], values[3])
    orders = "three times in c, y, x order"
    if allow_volume:
        orders += " or four times in c, z, y, x order"
    message = f"Pass --chunks once for every axis or {orders}."
    raise click.BadParameter(message)


def _scale_factors(
    context: click.Context, parameter: click.Parameter, values: tuple[str | int, ...]
) -> tuple[int, ...] | Literal["auto"]:
    """Accept a named pyramid mode or a sequence of explicit factors."""
    if values == ("auto",):
        return "auto"
    if values == ("none",):
        return ()
    if "auto" in values or "none" in values:
        message = "Pass 'auto' or 'none' once, on its own."
        raise click.BadParameter(message)
    return tuple(
        _SCALE_FACTOR_RANGE.convert(value, parameter, context)  # pyrefly: ignore[bad-argument-type] - Click's converter accepts CLI strings.
        for value in values
    )


def scale_factors_option[**P](function: Callable[P, None]) -> Callable[P, None]:
    """Add the shared ``--scale-factors`` option of readers with images or labels."""
    return click.option(
        "--scale-factors",
        type=click.UNPROCESSED,
        metavar="INTEGER|auto|none",
        multiple=True,
        default=(DEFAULT_SCALE_FACTORS,),
        show_default=True,
        callback=_scale_factors,
        help="Size levels by chunks with 'auto', pass 'none' for one scale, or repeat an integer factor per level.",
    )(function)


def chunks_option[**P](function: Callable[P, None], *, allow_volume: bool = False) -> Callable[P, None]:
    """Add the shared ``--chunks`` option of readers with images or labels."""
    help_text = "One size for every axis or three c, y, x sizes. Labels use the y, x sizes."
    if allow_volume:
        help_text = (
            f"One size for every axis, three c, y, x sizes (z defaults to {DEFAULT_VOLUME_CHUNKS[1]}), "
            "or four c, z, y, x sizes. Labels use the spatial sizes. "
            f"Omitted: {DEFAULT_CHUNKS} for CYX and {DEFAULT_VOLUME_CHUNKS} for CZYX."
        )
    return click.option(
        "--chunks",
        type=click.IntRange(min=1),
        multiple=True,
        default=None if allow_volume else DEFAULT_CHUNKS,
        show_default=not allow_volume,
        callback=partial(_chunks, allow_volume=allow_volume),
        help=help_text,
    )(function)


def _raster_compressor(
    _context: click.Context, _parameter: click.Parameter, value: tuple[Literal["lz4", "zstd"], int] | None
) -> dict[Literal["lz4", "zstd"], int] | None:
    if value is None:
        return None
    codec, level = value
    return {codec: level}


def raster_compressor_option[**P](function: Callable[P, None]) -> Callable[P, None]:
    """Add the SpatialData writer's raster compression option."""
    return click.option(
        "--raster-compressor",
        type=(click.Choice(["lz4", "zstd"]), click.IntRange(min=0, max=9)),
        metavar="CODEC LEVEL",
        default=None,
        callback=_raster_compressor,
        help="Compress every image and label level with lz4 or zstd and a level from 0 to 9. "
        "Omit to use the SpatialData writer default.",
    )(function)


def shapes_geometry_encoding_option[**P](function: Callable[P, None]) -> Callable[P, None]:
    """Add the SpatialData writer's GeoParquet geometry encoding option."""
    return click.option(
        "--shapes-geometry-encoding",
        type=click.Choice(["WKB", "geoarrow"], case_sensitive=False),
        metavar="[wkb|geoarrow]",
        default=None,
        help="Encode shapes as WKB or GeoArrow in GeoParquet. Omit to use the SpatialData writer default (WKB).",
    )(function)


def feature_types_callback(
    _context: click.Context, _parameter: click.Parameter, values: tuple[str, ...]
) -> tuple[str, ...] | Literal["all"] | None:
    """Accept exact matrix types or the sole all-types selector."""
    if values == ("all",):
        return "all"
    if "all" in values:
        message = "Pass exact feature types, or --feature-types all alone."
        raise click.BadParameter(message)
    return values or None
