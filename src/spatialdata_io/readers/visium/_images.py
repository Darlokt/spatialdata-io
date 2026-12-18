"""Register selected Space Ranger previews and an optional original on a common pixel grid.

The first available image in full-resolution, hires, lowres order sets the
reference grid. Each preview may differ from its predicted extent by one
pixel per axis due to rounding or padding. With two previews alone, allow
also for hires rounding scaled into lowres pixels. The declared factors,
never the rounded dimensions, set the transforms.

Only TIFF level zero has the original registration. Use its OME spacing
when both spatial axes retain their meaning and the sizes agree. Select
the decoder by the supplied filename. All pixels stay lazy until requested.
TIFF reads use native segments, while PNG and JPEG require whole-frame
decoding even for a small window. Only the original can receive a generated
pyramid.

References
----------
- `10x Genomics, Space Ranger spatial outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs>`_
"""

from __future__ import annotations

from math import isclose, isfinite
from typing import TYPE_CHECKING

from spatialdata.models import Image2DModel
from spatialdata.transformations import BaseTransformation, Identity

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading, warn_user
from spatialdata_io.readers._utils.image.cyx import normalize_cyx_image
from spatialdata_io.readers._utils.image.jpeg import read_jpeg
from spatialdata_io.readers._utils.image.ome import PIXEL_SIZE_RTOL, ome_pixel_sizes_um
from spatialdata_io.readers._utils.image.png import read_png
from spatialdata_io.readers._utils.image.preview import PreviewReference, validate_preview_grid
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level
from spatialdata_io.readers.visium._geometry import isotropic_scale, pixel_frame

if TYPE_CHECKING:
    from dask.array import Array
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.image.options import ImageOptions, RasterOptions
    from spatialdata_io.readers._utils.image.tiff.selection import TiffLevelSelection
    from spatialdata_io.readers.visium._geometry import Grid
    from spatialdata_io.readers.visium._layout import Original, SpatialLayout

_IMAGE_AXES = ("c", "y", "x")


def _parse(
    image: Array,
    *,
    channels: list[str] | None,
    transformations: dict[str, BaseTransformation],
    raster: RasterOptions,
    scale_factors: list[int | dict[str, int]] | None = None,
) -> DataArray | DataTree:
    """Build a CYX image with the source channel interpretation and requested chunks."""
    return Image2DModel.parse(
        image,
        dims=_IMAGE_AXES,
        c_coords=channels,
        rgb=False,
        transformations=transformations,
        scale_factors=scale_factors,
        chunks=raster.image_chunks(),
    )


def _ome_spacing(
    selection: TiffLevelSelection | None,
    data_axes: str | None,
    *,
    frame: str,
) -> float | None:
    """Return isotropic µm per pixel from the selected series, if available.

    CYX normalization has already checked the source rank and presence of X
    and Y. A channel override can preserve both spatial axes. Reassigning
    either spatial axis breaks its association with the OME pixel sizes.
    Warn for unusable OME calibration and propagate malformed length errors.
    """
    if selection is None or selection.metadata.ome is None:
        return None

    declared = tuple(axis.lower() for axis in selection.storage.axes)
    if data_axes is None or all(
        axis in declared and data_axes.index(axis) == declared.index(axis) for axis in ("x", "y")
    ):
        x, y = ome_pixel_sizes_um(selection.metadata, series=selection.series, axes=("x", "y"))
        if x is not None and y is not None and isclose(x, y, rel_tol=PIXEL_SIZE_RTOL):
            return x

    warn_user(
        "visium: the original OME image lacks usable isotropic XY spacing on the selected axes. "
        f"Keeping coordinates in pixels ({frame}) without global micrometre calibration."
    )
    return None


def read_fullres(
    original: Original,
    *,
    options: ImageOptions,
    frame: str,
    version: str | None,
) -> tuple[DataArray | DataTree, PreviewReference, float | None]:
    """Return the lazy original, its native reference grid and any verified µm per pixel.

    Only a TIFF with matching OME X and Y spacings and unchanged spatial
    axes calibrates the slide. Other originals still define a full-resolution
    pixel frame for the spots and previews. Capture width and height in
    pixels before the model can generate coarser pyramid levels.
    """
    context = SourceIdentity("visium", "full-resolution image", version)
    path, kind = original.path, original.kind
    selection = None
    if kind == "tiff":
        with reading(context, path):
            metadata = inspect_tiff(path)
            selection = select_level(metadata, options.tiff_series, 0, option="tiff_series")
        raster = read_tiff(selection, identity=context)
    elif kind == "png":
        raster = read_png(path, identity=context)
    else:
        raster = read_jpeg(path, identity=context)

    with reading(context, raster.path):
        image, channels = normalize_cyx_image(raster, options.data_axes)
    scale_factors = options.raster.image_scale_factors(image, element="the full-resolution image")
    height, width = (int(size) for size in image.shape[1:])

    reference = PreviewReference((width, height), context.artifact)
    with reading(context, path):
        spacing = _ome_spacing(selection, options.data_axes, frame=frame)
    transformations: dict[str, BaseTransformation] = {frame: Identity()}
    if spacing is not None:
        if not isfinite(spacing * max(width, height)):
            message = (
                f"Expected a finite full-resolution extent in micrometres. "
                f"Found {spacing} µm/pixel for a {width} by {height} pixel grid."
            )
            failure = ReaderFormatError(message)
            add_source_note(failure, context, path)
            raise failure
        transformations["global"] = isotropic_scale(spacing)

    parsed = _parse(
        image,
        channels=channels,
        transformations=transformations,
        raster=options.raster,
        scale_factors=scale_factors,
    )
    return parsed, reference, spacing


def read_previews(
    source: SpatialLayout,
    grid: Grid,
    *,
    reference: PreviewReference | None,
    raster: RasterOptions,
) -> dict[str, DataArray | DataTree]:
    """Register selected single-scale previews to the original and optional physical frame.

    Check each preview against the original when available. Otherwise,
    compare lowres with hires, allowing for rounding in both sizes.
    Use the declared preview factors for registration in either case.
    """
    images: dict[str, DataArray | DataTree] = {}
    version = source.spots.version if source.spots else None
    for name, path, scale in (
        ("hires", source.hires_image, grid.scales.hires),
        ("lowres", source.lowres_image, grid.scales.lowres),
    ):
        if path is None:
            continue

        context = SourceIdentity("visium", f"{name} image", version)
        preview = read_png(path, identity=context)
        with reading(context, path):
            image, channels = normalize_cyx_image(preview, None)
            height, width = (int(size) for size in image.shape[1:])
            shape = (width, height)
            validate_preview_grid(shape, scale, reference=reference)
        if reference is None:
            reference = PreviewReference(shape, context.artifact, scale)

        transformations: dict[str, BaseTransformation] = {
            pixel_frame(grid.dataset_id, name): Identity(),
            pixel_frame(grid.dataset_id): isotropic_scale(1 / scale),
        }
        if grid.microns_per_pixel is not None:
            spacing = grid.microns_per_pixel / scale
            if not isfinite(spacing * max(height, width)) or spacing <= 0:
                message = (
                    f"Expected a positive finite scale and finite extent derived from the full-resolution image. "
                    f"Found {spacing} µm/pixel for a {width} by {height} pixel grid."
                )
                failure = ReaderFormatError(message)
                add_source_note(failure, context, path)
                raise failure
            transformations["global"] = isotropic_scale(spacing)

        images[f"{name}_image"] = _parse(image, channels=channels, transformations=transformations, raster=raster)

    return images
