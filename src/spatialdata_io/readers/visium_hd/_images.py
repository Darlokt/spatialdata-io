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
The reader pairs a selected TIFF with its validated map before scanning
positions. Only lazy image tasks need the file after construction.
Resample it lazily onto an axis-aligned physical grid using bilinear
interpolation and attach a scale and translation into ``global``.

References
----------
- `10x Genomics, Space Ranger spatial outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs>`_
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from spatialdata.models import Image2DModel
from spatialdata.transformations import Affine

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers._utils.image.cyx import normalize_cyx_image
from spatialdata_io.readers._utils.image.jpeg import read_jpeg
from spatialdata_io.readers._utils.image.png import read_png
from spatialdata_io.readers._utils.image.preview import PreviewReference, validate_preview_grid
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff, inspect_tiff_if_recognized
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level
from spatialdata_io.readers.visium_hd._cytassist import warp_cytassist

if TYPE_CHECKING:
    import dask.array as da
    from numpy.typing import NDArray
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.image.options import ImageOptions, RasterOptions
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.visium_hd._layout import FullresImageSource, ImageLayout
    from spatialdata_io.readers.visium_hd._metadata import ScaleFactors
    from spatialdata_io.readers.visium_hd._transforms import SlideFrame

_AXES = ("c", "y", "x")


@dataclass(frozen=True, slots=True)
class CytAssistImage:
    """Selected CytAssist TIFF and its validated spot-to-camera homography."""

    path: ArtifactFile
    spot_to_image: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class _Image:
    """Lazy CYX pixels, optional channel names, and resolved pyramid factors."""

    pixels: da.Array
    channels: list[str] | None
    scale_factors: list[int | dict[str, int]] | None = None


def _read_fullres(source: FullresImageSource, options: ImageOptions, *, version: str | None) -> _Image:
    """Build the lazy microscope original, preferring the TIFF signature over the file suffix."""
    context = SourceIdentity("visium_hd", "full-resolution image", version)
    path = source.path
    with reading(context, path):
        metadata = inspect_tiff_if_recognized(path)
    if metadata is not None:
        with reading(context, metadata.path):
            selection = select_level(metadata, options.tiff_series, 0, option="tiff_series")
        raster = read_tiff(selection, identity=context)
    else:
        if options.data_axes is not None or options.tiff_series is not None:
            message = "data_axes and tiff_series apply only to TIFF-family full-resolution images."
            raise ValueError(message)

        suffix = source.suffix
        if suffix == ".png":
            raster = read_png(path, identity=context)
        elif suffix in {".jpg", ".jpeg"}:
            raster = read_jpeg(path, identity=context)
        else:
            message = (
                f"Expected TIFF-family content, or a .png, .jpg or .jpeg file. "
                f"Found no TIFF signature and suffix {suffix!r}."
            )
            failure = ReaderFormatError(message)
            add_source_note(failure, context, path)
            raise failure

    with reading(context, raster.path):
        pixels, channels = normalize_cyx_image(raster, options.data_axes)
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


def read_images(  # noqa: PLR0913, RUF100 - Explicit layout, registration, calibration, options and version.
    layout: ImageLayout,
    frame: SlideFrame,
    scales: ScaleFactors,
    cytassist: CytAssistImage | None,
    options: ImageOptions,
    *,
    version: str | None,
) -> dict[str, DataArray | DataTree]:
    """Construct selected rasters without executing pixel tasks.

    Check each preview's full-resolution and global extents. Compare its
    dimensions with the original if supplied, otherwise compare lowres with hires.
    """
    fullres = None if layout.fullres is None else _read_fullres(layout.fullres, options, version=version)
    reference = None
    if fullres is not None:
        height, width = (int(size) for size in fullres.pixels.shape[1:])
        reference = PreviewReference((width, height), "full-resolution image")

    images: dict[str, DataArray | DataTree] = {}
    for name, path, scale in (
        ("hires", layout.hires, scales.hires),
        ("lowres", layout.lowres, scales.lowres),
    ):
        if path is None:
            continue
        context = SourceIdentity("visium_hd", f"{name} image", version)
        preview = read_png(path, identity=context)
        with reading(context, path):
            image = _Image(*normalize_cyx_image(preview, None))
            height, width = (int(size) for size in image.pixels.shape[1:])
            shape = (width, height)
            validate_preview_grid(shape, scale, reference=reference)
        if reference is None:
            reference = PreviewReference(shape, f"{name} image", scale)

        # Affine extrema occur at the four outer pixel corners.
        corners = np.array([[0, 0, 1], [width, 0, 1], [width, height, 1], [0, height, 1]], dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            matrix = frame.image_pixels_to_global @ np.diag([1 / scale, 1 / scale, 1.0])
            coordinates = corners @ matrix.T
        if not np.isfinite(coordinates).all():
            message = f"Expected finite global coordinates at every preview corner. Found {shape} at scale {scale}."
            failure = ReaderFormatError(message)
            add_source_note(failure, context, path)
            raise failure
        images[f"{name}_image"] = _parse(image, matrix, options.raster)

    if fullres is not None:
        images["fullres_image"] = _parse(fullres, frame.image_pixels_to_global, options.raster)

    # Only microscope images use the fitted affine and the nominal source calibration.
    for image in images.values():
        image.attrs.update(
            registration_max_residual_um=frame.max_residual_um,
            registration_rms_residual_um=frame.rms_residual_um,
            space_ranger_microns_per_pixel=scales.microns_per_pixel,
        )

    if cytassist is not None:
        images["cytassist_image"] = _cytassist_image(cytassist, frame, options.raster, version=version)

    return images


def _cytassist_image(
    source: CytAssistImage, frame: SlideFrame, options: RasterOptions, *, version: str | None
) -> DataArray | DataTree:
    """Register native CytAssist pixels in the slide frame by lazy bilinear resampling."""
    registration = SourceIdentity("visium_hd", "CytAssist registration", version)
    path = source.path
    context = SourceIdentity("visium_hd", "CytAssist image", version)
    with reading(context, path):
        metadata = inspect_tiff(path)
    with reading(context, metadata.path):
        selection = select_level(metadata, None, 0)
    raster = read_tiff(selection, identity=context)
    with reading(context, raster.path):
        pixels, channels = normalize_cyx_image(raster, None)

    with reading(registration, path):
        warped, matrix = warp_cytassist(pixels, frame, source.spot_to_image, options)
    parsed = _parse(_Image(warped, channels), matrix, options)
    parsed.attrs["interpolation"] = "bilinear"
    return parsed
