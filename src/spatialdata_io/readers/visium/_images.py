"""Register selected Space Ranger previews and an optional original on a common pixel grid.

Each PNG may differ from its predicted extent by one pixel per axis due to
rounding or padding. Compare it directly with the original where available.
With two previews alone, allow also for hires rounding scaled into lowres
pixels. The declared factors, never the rounded dimensions, set the transforms.

Only TIFF level zero has the original registration. Use its OME spacing
when both spatial axes retain their meaning and the sizes agree. Select
the decoder by the supplied filename. TIFF segments are lazy, while PNG
and JPEG decode a whole frame on first computation. Only the original can
receive a generated pyramid.

References
----------
- `10x Genomics, Space Ranger spatial outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs>`_
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose, isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from spatialdata.models import Image2DModel
from spatialdata.transformations import BaseTransformation, Identity

from spatialdata_io._raster_defaults import DEFAULT_SCALE_FACTORS
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.image.axes import validate_data_axes
from spatialdata_io.readers._utils.image.cyx import normalize_cyx_image
from spatialdata_io.readers._utils.image.jpeg import read_jpeg
from spatialdata_io.readers._utils.image.ome import PIXEL_SIZE_RTOL, ome_pixel_sizes_um
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.image.png import read_png
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import (
    select_level,
    validate_tiff_index,
)
from spatialdata_io.readers.visium._geometry import isotropic_scale, pixel_frame

if TYPE_CHECKING:
    from collections.abc import Sequence

    from dask.array import Array
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.visium._geometry import Grid
    from spatialdata_io.readers.visium._layout import Original, SpatialLayout

type ImageKind = Literal["tiff", "png", "jpeg"]

_IMAGE_KINDS: dict[str, ImageKind] = {
    ".btf": "tiff",
    ".tif": "tiff",
    ".tiff": "tiff",
    ".png": "png",
    ".jpeg": "jpeg",
    ".jpg": "jpeg",
}
_IMAGE_AXES = ("c", "y", "x")


@dataclass(frozen=True, slots=True)
class ImageOptions:
    """Validated full-resolution selection and the shared pyramid and chunk options."""

    raster: RasterOptions
    data_axes: str | None
    tiff_series: int | None


def image_kind(path: str | Path) -> ImageKind:
    """Return the decoder of a full-resolution image from its suffix."""
    suffix = Path(path).suffix.lower()
    if suffix not in _IMAGE_KINDS:
        message = (
            "fullres_image_file must be a TIFF/BigTIFF (.tif, .tiff, .btf), PNG or JPEG (.jpg, .jpeg) file; "
            f"found suffix {suffix!r}."
        )
        raise ValueError(message)
    return _IMAGE_KINDS[suffix]


def make_image_options(
    fullres_kind: ImageKind | None,
    *,
    data_axes: str | None,
    tiff_series: int | None,
    scale_factors: Sequence[int] | Literal["auto"],
    chunks: int | tuple[int, int, int],
) -> ImageOptions:
    """Validate the image options against the kind of full-resolution image before any I/O.

    The rank of ``data_axes`` and the range of ``tiff_series`` depend on the
    file and are checked when it is read.
    """
    axes = validate_data_axes(data_axes)
    validate_tiff_index(tiff_series, parameter="tiff_series", optional=True)
    raster = make_raster_options(scale_factors, chunks)

    if fullres_kind != "tiff" and (data_axes is not None or tiff_series is not None):
        message = "data_axes and tiff_series require a TIFF-family fullres_image_file."
        raise ValueError(message)
    if fullres_kind is None and raster.scale_factors not in (DEFAULT_SCALE_FACTORS, ()):
        message = "scale_factors require fullres_image_file; the hires and lowres images stay single-scale."
        raise ValueError(message)

    return ImageOptions(raster=raster, data_axes=axes, tiff_series=tiff_series)


def _parse(
    image: Array,
    *,
    channels: list[str] | None,
    transformations: dict[str, BaseTransformation],
    raster: RasterOptions,
    scale_factors: list[int | dict[str, int]] | None = None,
) -> DataArray | DataTree:
    """Build the image model with explicit channel names and chunks."""
    return Image2DModel.parse(
        image,
        dims=_IMAGE_AXES,
        c_coords=channels,
        rgb=False,
        transformations=transformations,
        scale_factors=scale_factors,
        chunks=raster.image_chunks(),
    )


def read_fullres(
    original: Original,
    *,
    options: ImageOptions,
    frame: str,
    version: str | None,
) -> tuple[DataArray | DataTree, tuple[int, int], float | None]:
    """Read bounded metadata of the full-resolution image and build it without pixel tasks."""
    context = ReaderErrorContext("visium", "full-resolution image", version)
    path, kind = original.path, original.kind
    selection = None
    if kind == "tiff":
        metadata = inspect_tiff(path, context=context)
        selection = select_level(metadata, options.tiff_series, 0, context=context, option="tiff_series")
        raster = read_tiff(selection, context=context)
    elif kind == "png":
        raster = read_png(path, context=context)
    else:
        raster = read_jpeg(path, context=context)

    image, channels = normalize_cyx_image(raster, options.data_axes, context=context)
    scale_factors = options.raster.image_scale_factors(image, element="the full-resolution image")
    height, width = (int(size) for size in image.shape[1:])
    microns_per_pixel = None
    transformations: dict[str, BaseTransformation] = {frame: Identity()}
    # Reinterpreting the spatial axes invalidates their association with the OME sizes.
    declared = tuple(axis.lower() for axis in raster.axes)
    axes = declared if options.data_axes is None else tuple(options.data_axes)
    if selection is not None and all(
        axis in declared and axes.index(axis) == declared.index(axis) for axis in ("x", "y")
    ):
        x, y = ome_pixel_sizes_um(selection.metadata, series=selection.series, axes=("x", "y"), context=context)
        if x is not None and y is not None and isclose(x, y, rel_tol=PIXEL_SIZE_RTOL):
            if not isfinite(x * max(height, width)):
                raise ReaderFormatError(
                    context=context,
                    path=path,
                    found=f"{x} µm/pixel for a {width} by {height} pixel grid",
                    expected="a finite full-resolution extent in micrometres",
                )
            microns_per_pixel = x
            transformations["global"] = isotropic_scale(x)

    parsed = _parse(
        image,
        channels=channels,
        transformations=transformations,
        raster=options.raster,
        scale_factors=scale_factors,
    )
    return parsed, (width, height), microns_per_pixel


def validate_preview_grid(  # noqa: PLR0913, RUF100 - Explicit Space Ranger dimensions, scale, and artifact context.
    shape: tuple[int, int],
    scale: float,
    reference: tuple[int, int],
    *,
    tolerance: float,
    reference_name: str,
    context: ReaderErrorContext,
    path: ArtifactFile,
) -> None:
    """Compare XY dimensions of a Space Ranger PNG against its original or hires image."""
    expected_width, expected_height = (size * scale for size in reference)
    width, height = shape
    if not isfinite(tolerance) or abs(width - expected_width) > tolerance or abs(height - expected_height) > tolerance:
        raise ReaderFormatError(
            context=context,
            path=path,
            found=f"{width} by {height} pixels",
            expected=(
                f"the {reference_name} grid scaled by {scale:g} "
                f"({expected_width:g} by {expected_height:g} before rounding or padding)"
            ),
        )


def read_previews(
    source: SpatialLayout,
    grid: Grid,
    *,
    fullres_shape: tuple[int, int] | None,
    raster: RasterOptions,
) -> dict[str, DataArray | DataTree]:
    """Register selected single-scale previews to the original and optional physical frame."""
    images: dict[str, DataArray | DataTree] = {}
    version = source.spots.version if source.spots else None
    hires_shape = None
    for name, path, scale in (
        ("hires", source.hires_image, grid.scales.hires),
        ("lowres", source.lowres_image, grid.scales.lowres),
    ):
        if path is None:
            continue
        context = ReaderErrorContext("visium", f"{name} image", version)
        image, channels = normalize_cyx_image(read_png(path, context=context), None, context=context)
        height, width = (int(size) for size in image.shape[1:])
        shape = (width, height)
        if fullres_shape is not None:
            validate_preview_grid(
                shape,
                scale,
                fullres_shape,
                tolerance=1,
                reference_name="full-resolution image",
                context=context,
                path=path,
            )
        elif hires_shape is not None:
            ratio = scale / grid.scales.hires
            validate_preview_grid(
                shape, ratio, hires_shape, tolerance=1 + ratio, reference_name="hires image", context=context, path=path
            )
        if not isfinite(max(shape) / scale):
            raise ReaderFormatError(
                context=context,
                path=path,
                found=f"{shape} at scale {scale}",
                expected="finite preview extent in full-resolution pixels",
            )
        if name == "hires":
            hires_shape = (width, height)

        transformations: dict[str, BaseTransformation] = {
            pixel_frame(grid.dataset_id, name): Identity(),
            pixel_frame(grid.dataset_id): isotropic_scale(1 / scale),
        }
        if grid.microns_per_pixel is not None:
            spacing = grid.microns_per_pixel / scale
            if not isfinite(spacing * max(height, width)) or spacing <= 0:
                raise ReaderFormatError(
                    context=context,
                    path=path,
                    found=f"{spacing} µm/pixel for a {width} by {height} pixel grid",
                    expected="a positive finite scale and finite extent derived from the full-resolution image",
                )
            transformations["global"] = isotropic_scale(spacing)
        images[f"{name}_image"] = _parse(image, channels=channels, transformations=transformations, raster=raster)

    return images
