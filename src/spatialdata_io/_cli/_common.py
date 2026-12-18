"""Translate shared command-line syntax into typed reader and writer arguments.

Only the input and destination belong to the shell's working directory.
Readers resolve artifact overrides against their dataset and validate
scientific choices. Keep scientific imports out of command discovery.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import click

from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS, DEFAULT_VOLUME_CHUNKS

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import TypedDict

    from spatialdata.transformations import Affine

    class RasterWriteOptions(TypedDict):
        """Compression passed to the writer for images and labels."""

        raster_compressor: dict[Literal["lz4", "zstd"], int] | None

    class ShapesWriteOptions(TypedDict):
        """Geometry encoding for shapes written to GeoParquet."""

        shapes_geometry_encoding: Literal["WKB", "geoarrow"] | None


_IMAGE_RANK = 3
_VOLUME_RANK = 4
_SCALE_FACTOR_RANGE = click.IntRange(min=2)


def _elements(
    _context: click.Context, _parameter: click.Parameter, values: tuple[str, ...]
) -> tuple[str, ...] | Literal["all"] | None:
    """Keep repeated names intact for reader validation."""
    if values == ("all",):
        return "all"
    if "all" in values:
        message = "Pass --elements all once, on its own."
        raise click.BadParameter(message)
    return values or None


def elements_option[**P](
    choices: tuple[str, ...], *, help_text: str
) -> Callable[[Callable[P, None]], Callable[P, None]]:
    """Expose the reader's choices and the exclusive discovery mode."""
    return click.option(
        "--elements",
        type=click.Choice((*choices, "all")),
        multiple=True,
        default=(),
        callback=_elements,
        help=f"{help_text} Pass --elements all alone to read every available product.",
    )


def dataset_io_options[**P](function: Callable[P, None]) -> Callable[P, None]:
    """Add the common dataset-root and output-store options."""
    return _io_options(function, allow_file=False)


def scan_io_options[**P](function: Callable[P, None]) -> Callable[P, None]:
    """Accept an individual scan or a dataset directory and an output store."""
    return _io_options(function, allow_file=True)


def _io_options[**P](function: Callable[P, None], *, allow_file: bool) -> Callable[P, None]:
    """Check the input kind and collect a new store path for a dataset conversion."""
    with_output = click.option(
        "--output",
        "output_path",
        "-o",
        type=click.Path(path_type=Path, file_okay=False),
        help="Choose a new directory for the output SpatialData Zarr store.",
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
            "With 'strict', discovered files and relative overrides must resolve inside the dataset. "
            "Explicit absolute overrides may be external. Use 'relaxed' for trusted links to external "
            "files, as in git-annex or DVC datasets."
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
    message = f"Pass --chunks once to set all axes or repeat it {orders}."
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
    help_text = "Pass one size for all axes or repeat in CYX order, e.g. --chunks 1 --chunks 256 --chunks 256. "
    if allow_volume:
        help_text += (
            f"For volumes use CZYX order or omit Z to use {DEFAULT_VOLUME_CHUNKS[1]}. "
            f"Defaults to {DEFAULT_CHUNKS} for CYX and {DEFAULT_VOLUME_CHUNKS} for CZYX. "
        )
    help_text += "Labels use the spatial sizes."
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
    """Map the codec and level pair to the writer's single-codec mapping."""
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


def bin_sizes_callback(
    _context: click.Context, _parameter: click.Parameter, values: tuple[str, ...]
) -> tuple[int, ...] | Literal["all"]:
    """Parse decimal sizes in order, leaving duplicates and numerical rules to the reader."""
    if values == ("all",):
        return "all"
    if any(not value.isascii() or not value.isdecimal() for value in values):
        message = "Pass integer sizes or 'all' on its own."
        raise click.BadParameter(message)
    try:
        return tuple(int(value) for value in values)
    except ValueError as error:
        # Even decimal input can exceed the interpreter's integer string limit.
        message = "A bin size has too many digits to convert to an integer."
        raise click.BadParameter(message) from error


def region_files(values: tuple[tuple[str, str], ...]) -> dict[str, str] | None:
    """Keep mask spellings intact so the reader can reject blank paths before discovery."""
    files: dict[str, str] = {}
    for region, path in values:
        if region in files:
            message = f"Repeated region {region!r}"
            raise click.BadParameter(message, param_hint="--label-files")
        files[region] = path
    return files or None


def xy_affine(values: tuple[float, float, float, float, float, float]) -> Affine:
    """Interpret two affine rows in XY order, loading scientific packages only on invocation."""
    import numpy as np  # noqa: PLC0415
    from spatialdata.transformations import Affine  # noqa: PLC0415

    a, b, c, d, e, f = values
    matrix = np.array([[a, b, c], [d, e, f], [0.0, 0.0, 1.0]])
    return Affine(matrix, input_axes=("x", "y"), output_axes=("x", "y"))


def region_affines(
    values: tuple[tuple[str, float, float, float, float, float, float], ...],
) -> dict[str, Affine] | None:
    """Bind at most one mask-to-image transformation to each region."""
    registrations: dict[str, Affine] = {}
    for region, a, b, c, d, e, f in values:
        if region in registrations:
            message = f"Repeated region {region!r}"
            raise click.BadParameter(message, param_hint="--labels-to-image")
        registrations[region] = xy_affine((a, b, c, d, e, f))
    return registrations or None


def _same_file_error(error: Exception, cause: BaseException) -> bool:
    """Distinguish a missing component from a second report of the requested path."""
    return (
        isinstance(error, OSError)
        and isinstance(cause, OSError)
        and type(error) is type(cause)
        and error.errno is not None
        and error.filename is not None
        and (error.errno, error.filename, error.filename2) == (cause.errno, cause.filename, cause.filename2)
    )


def error_details(error: Exception) -> str:
    """Show source notes and any distinct direct cause without a traceback."""
    from spatialdata_io.readers._utils.errors import ReaderFormatError  # noqa: PLC0415

    details = [str(error), *getattr(error, "__notes__", ())]
    cause = error.__cause__
    # Reader errors already explain the parser failure. Raster errors leave
    # decoder detail to the cause. Let OSError render both native filenames.
    if cause is not None and not isinstance(error, ReaderFormatError):
        if not _same_file_error(error, cause):
            details.append(str(cause))
        details.extend(note for note in getattr(cause, "__notes__", ()) if note not in details)
    return "\n".join(details)
