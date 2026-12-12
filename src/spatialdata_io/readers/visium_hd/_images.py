"""Read the Visium HD microscope and CytAssist images lazily as CYX image elements.

Space Ranger writes two downsampled copies of the registered microscope image
and the CytAssist capture image; the full-resolution microscope image is an
input to Space Ranger selected explicitly with ``fullres_image_file``::

    spatial/tissue_hires_image.png    full-resolution x tissue_hires_scalef (longest side 6000)
    spatial/tissue_lowres_image.png   full-resolution x tissue_lowres_scalef
    spatial/cytassist_image.tiff      CytAssist camera image (explicit cytassist_image selection)
    tissue_image.tif                  full-resolution microscope image: TIFF, OME-TIFF,
                                      BigTIFF/BTF, PNG or JPEG

The ``spatial/`` directory is the root one or ``binned_outputs/square_002um/spatial``.
A full-resolution file is a TIFF when its first four bytes are a (Big)TIFF
signature, whatever its suffix (public ``.tif`` files can be BigTIFF);
otherwise ``.png``, ``.jpg`` and ``.jpeg`` select those decoders.

Axes and channels::

    source axes    TIFF: file-declared (``YX``, ``CYX``, ``YXS``, ...) or
                   ``data_axes`` (full-resolution only); PNG and JPEG: ``YXS``
    samples (S)    interleaved samples become channels
    other axes     singleton dimensions are dropped; any other extra axis fails
    channels       ``r, g, b(, a)`` for samples the file declares RGB(A);
                   otherwise OME channel names when all are nonempty and
                   unique, else OME channel IDs; positional integers without
                   either declaration

RGB(A) is declared by TIFF ``PhotometricInterpretation`` RGB (alpha through
``ExtraSamples``) or JPEG-compressed YCbCr, PNG colour types 2, 3 and 6, and
three-component JPEG. The channel count or dtype never makes an image RGB, so
a four-channel immunofluorescence TIFF keeps its OME names or positions. OME
names apply when the image's channel axis is the OME channel (or samples)
axis, or when the file has a single channel; a ``data_axes`` reinterpretation
of another axis as channels gets positions. Axes the file declares that cannot
become ``c, y, x`` are malformed content and raise ``ReaderFormatError``; axes
from ``data_axes`` that do not fit the file raise ``ValueError`` with a note
naming the image.

Coordinates: microscope images keep their pixels and get one affine into
``global`` micrometres, the least-squares fit of the exact image-to-slide map
(hires and lowres compose it with ``1 / tissue_*_scalef``); its maximum and
RMS residual over the capture grid are recorded in ``attrs``. The CytAssist
camera is registered projectively (``spot_colrow_to_cytassist_colrow`` in the
feature slice), so its image is resampled lazily with bilinear interpolation
onto an axis-aligned ``global`` grid at its own physical resolution and gets a
scale-and-translation transform.

A TIFF has one series unless ``tiff_series`` selects one of several; level 0 is
read. Only the full-resolution image gets generated pyramid levels.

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
    """Validate the public raster options, in signature order, without opening images.

    The rank of ``data_axes`` and the range of ``tiff_series`` depend on the
    file and are checked when it is read.
    """
    axes = validate_data_axes(data_axes)
    validate_tiff_index(tiff_series, parameter="tiff_series", optional=True)
    raster = make_raster_options(scale_factors, chunks)
    return ImageOptions(raster, axes, tiff_series)


def _read_fullres(source: FullresImageSource, options: ImageOptions, *, version: str | None) -> _Image:
    """Read bounded metadata of the full-resolution image and build it without pixel tasks."""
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

    Microscopy images carry the measured slide affine; their residual attrs
    apply over the capture area. CytAssist is resampled exactly with bilinear
    interpolation at its physical resolution, preserving the source dtype.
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
