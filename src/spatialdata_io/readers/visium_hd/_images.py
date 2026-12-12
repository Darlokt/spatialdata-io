"""Read the Visium HD microscope and CytAssist images lazily as CYX image elements.

Space Ranger supplies ``tissue_hires_image.png``, ``tissue_lowres_image.png``
and, for some runs, ``cytassist_image.tiff``. Only the caller-supplied
microscope original can receive generated pyramid levels. Its TIFF
signature takes precedence over its suffix. Other originals use the
logical PNG or JPEG suffix, including when staged as symlinks.

Read level zero of the selected TIFF series. Preserve declared colour
channels and OME marker names where the source channel axis is retained.
A four-channel fluorescence TIFF need not contain RGB and alpha.

The microscope images retain their pixels. Their affine approximates
the projective registration over the capture grid, with maximum and RMS
errors in micrometres recorded on each image. Previews first scale by
``1 / tissue_*_scalef`` to full-resolution pixels. Rounding or padding of
a preview changes its dimensions but never this scale.

The CytAssist camera has a separate projective map in the feature slice.
Resample it lazily onto an axis-aligned physical grid using bilinear
interpolation and attach a scale and translation into ``global``.

References
----------
- `10x Genomics, Space Ranger spatial outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs>`_
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from spatialdata.models import Image2DModel
from spatialdata.transformations import Affine

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.image.axes import validate_data_axes
from spatialdata_io.readers._utils.image.cyx import normalize_cyx_image
from spatialdata_io.readers._utils.image.jpeg import read_jpeg
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.image.png import read_png
from spatialdata_io.readers._utils.image.preview import validate_preview_grid
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff, inspect_tiff_if_recognized
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level, validate_tiff_index
from spatialdata_io.readers.visium_hd._cytassist import warp_cytassist

if TYPE_CHECKING:
    from collections.abc import Sequence

    import dask.array as da
    from numpy.typing import NDArray
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.visium_hd._layout import FullresImageSource, ImageLayout
    from spatialdata_io.readers.visium_hd._metadata import ScaleFactors, SourceMetadata
    from spatialdata_io.readers.visium_hd._transforms import SlideFrame

_AXES = ("c", "y", "x")


@dataclass(frozen=True, slots=True)
class ImageOptions:
    """Validated full-resolution selection and the shared pyramid and chunk options."""

    raster: RasterOptions
    data_axes: str | None
    tiff_series: int | None


@dataclass(frozen=True, slots=True)
class _Image:
    """Lazy CYX pixels, optional channel names, and resolved pyramid factors."""

    pixels: da.Array
    channels: list[str] | None
    scale_factors: list[int | dict[str, int]] | None = None


def make_image_options(
    *,
    data_axes: str | None,
    tiff_series: int | None,
    scale_factors: Sequence[int] | Literal["auto"],
    chunks: int | tuple[int, int, int],
) -> ImageOptions:
    """Validate raster options independently of the selected files.

    The rank of ``data_axes`` and the range of ``tiff_series`` depend on the
    file and are checked when it is read.
    """
    axes = validate_data_axes(data_axes)
    validate_tiff_index(tiff_series, parameter="tiff_series", optional=True)
    raster = make_raster_options(scale_factors, chunks)
    return ImageOptions(raster, axes, tiff_series)


def _read_fullres(source: FullresImageSource, options: ImageOptions, *, version: str | None) -> _Image:
    """Build the lazy microscope original, preferring the TIFF signature over the file suffix."""
    context = ReaderErrorContext("visium_hd", "full-resolution image", version)
    path = source.path
    if (metadata := inspect_tiff_if_recognized(path, context=context)) is not None:
        selection = select_level(metadata, options.tiff_series, 0, context=context, option="tiff_series")
        raster = read_tiff(selection, context=context)
        pixels, channels = normalize_cyx_image(raster, options.data_axes, context=context)
    else:
        if options.data_axes is not None or options.tiff_series is not None:
            message = "data_axes and tiff_series apply only to TIFF-family full-resolution images."
            raise ValueError(message)

        suffix = source.suffix
        if suffix == ".png":
            raster = read_png(path, context=context)
        elif suffix in {".jpg", ".jpeg"}:
            raster = read_jpeg(path, context=context)
        else:
            raise ReaderFormatError(
                context=context,
                path=path,
                found=f"no TIFF signature and suffix {suffix!r}",
                expected="TIFF-family content, or a .png, .jpg or .jpeg file",
            )
        pixels, channels = normalize_cyx_image(raster, None, context=context)

    factors = options.raster.image_scale_factors(pixels, element="the full-resolution image")
    return _Image(pixels, channels, factors)


def _parse(
    image: _Image,
    matrix: NDArray[np.float64],
    options: RasterOptions,
) -> DataArray | DataTree:
    """Wrap lazy CYX pixels with named channels and their physical affine."""
    return Image2DModel.parse(
        image.pixels,
        dims=_AXES,
        c_coords=image.channels,
        rgb=False,
        transformations={"global": Affine(matrix, input_axes=("x", "y"), output_axes=("x", "y"))},
        chunks=options.image_chunks(),
        scale_factors=image.scale_factors,
    )


def _registration_attrs(frame: SlideFrame, scales: ScaleFactors) -> dict[str, float]:
    """Record the fitted microscope affine residuals and nominal source calibration."""
    return {
        "registration_max_residual_um": frame.max_residual_um,
        "registration_rms_residual_um": frame.rms_residual_um,
        "space_ranger_microns_per_pixel": scales.microns_per_pixel,
    }


def read_images(  # noqa: PLR0913, RUF100 - Explicit layout, registration, calibration, options and version.
    layout: ImageLayout,
    frame: SlideFrame,
    scales: ScaleFactors,
    source: SourceMetadata | None,
    options: ImageOptions,
    *,
    version: str | None,
) -> dict[str, DataArray | DataTree]:
    """Construct selected rasters without executing pixel tasks.

    Check preview dimensions against the original when available, otherwise
    compare lowres against hires. A single preview has no independent check.
    """
    fullres = None if layout.fullres is None else _read_fullres(layout.fullres, options, version=version)
    fullres_shape = None if fullres is None else (int(fullres.pixels.shape[2]), int(fullres.pixels.shape[1]))
    # If there is no original image, the hires preview supplies the reference
    # dimensions for validating the lowres preview.
    images: dict[str, DataArray | DataTree] = {}
    hires_shape: tuple[int, int] | None = None
    for name, artifact, path, scale in (
        ("hires_image", "hires image", layout.hires, scales.hires),
        ("lowres_image", "lowres image", layout.lowres, scales.lowres),
    ):
        if path is None:
            continue

        context = ReaderErrorContext("visium_hd", artifact, version)
        image = _Image(*normalize_cyx_image(read_png(path, context=context), None, context=context))

        height, width = (int(size) for size in image.pixels.shape[1:])
        reference = fullres_shape if fullres_shape is not None else hires_shape
        if reference is not None:
            ratio = scale if fullres_shape is not None else scale / scales.hires
            validate_preview_grid(
                (width, height),
                ratio,
                reference,
                tolerance=1 if fullres_shape is not None else 1 + ratio,
                reference_name="full-resolution image" if fullres_shape is not None else "hires image",
                context=context,
                path=path,
            )
        if name == "hires_image":
            hires_shape = (width, height)

        matrix = frame.image_pixels_to_global @ np.diag([1 / scale, 1 / scale, 1.0])
        images[name] = _parse(image, matrix, options.raster)

    if fullres is not None:
        images["fullres_image"] = _parse(fullres, frame.image_pixels_to_global, options.raster)

    for image in images.values():
        image.attrs.update(_registration_attrs(frame, scales))

    if layout.cytassist is not None:
        images["cytassist_image"] = _cytassist_image(layout.cytassist, frame, source, options.raster, version=version)

    return images


def _cytassist_image(
    path: ArtifactFile,
    frame: SlideFrame,
    source: SourceMetadata | None,
    options: RasterOptions,
    *,
    version: str | None,
) -> DataArray | DataTree:
    """Register native CytAssist pixels in the slide frame by lazy bilinear resampling."""
    registration = ReaderErrorContext("visium_hd", "CytAssist registration", version)
    if source is None or source.cytassist is None:
        message = "CytAssist registration was not resolved during metadata validation."
        raise RuntimeError(message)

    context = ReaderErrorContext("visium_hd", "CytAssist image", version)
    metadata = inspect_tiff(path, context=context)
    selection = select_level(metadata, None, 0, context=context)
    raster = read_tiff(selection, context=context)
    pixels, channels = normalize_cyx_image(raster, None, context=context)

    try:
        warped, matrix = warp_cytassist(pixels, frame, source.cytassist, options, context=registration)
    except ReaderFormatError as error:
        raise ReaderFormatError(context=registration, path=path, found=error.found, expected=error.expected) from error
    parsed = _parse(_Image(warped, channels), matrix, options)
    parsed.attrs["interpolation"] = "bilinear"
    return parsed
