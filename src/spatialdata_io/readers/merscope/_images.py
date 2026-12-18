"""Build one lazy ``(c, y, x)`` image per selected z plane from the mosaic TIFFs.

Each ``images/mosaic_<stain>_z<index>.tif`` holds one full-resolution
grayscale plane (singleton extra axes are allowed). The stains of one plane
are stacked in lexical order as channels named by the stain, keeping the
source dtype. All selected planes must share one spatial shape and dtype.
Only the TIFF headers are needed to check the grid. Pixels remain lazy.

With ``micron_to_mosaic_pixel_transform.csv`` the images join the micrometre
``global`` frame through the inverse of that affine. Without it there is no
calibration, so the images keep their own ``mosaic_pixels`` frame (identity)
and no ``global`` transformation.

References
----------
https://vizgen.github.io/vizgen-postprocessing/analysis_vignettes/segmentation_heart_dataset_cellpose2.html
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import dask.array as da
from spatialdata.models import Image2DModel
from spatialdata.transformations import Identity

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers._utils.image.axes import normalize_yx_plane
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level
from spatialdata_io.readers.merscope._transforms import read_transform

if TYPE_CHECKING:
    import numpy as np
    from dask.array import Array
    from spatialdata.transformations import BaseTransformation
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.merscope._layout import Mosaics

_IMAGE_AXES = ("c", "y", "x")
_CHANNEL_CONTEXT = SourceIdentity("merscope", "mosaic channel")
_GRID_CONTEXT = SourceIdentity("merscope", "mosaic image grid")


def _read_channel(path: ArtifactFile) -> Array:
    """Require a single numeric YX plane after removing singleton axes."""
    with reading(_CHANNEL_CONTEXT, path):
        metadata = inspect_tiff(path)
    with reading(_CHANNEL_CONTEXT, metadata.path):
        selection = select_level(metadata, None, 0)
    raster = read_tiff(selection, identity=_CHANNEL_CONTEXT)
    with reading(_CHANNEL_CONTEXT, raster.path):
        array = normalize_yx_plane(raster)
    if array.dtype.kind not in {"u", "i", "f"}:
        message = f"Expected real integer or floating-point grayscale pixels. Found {array.dtype!s}."
        failure = ReaderFormatError(message)
        add_source_note(failure, _CHANNEL_CONTEXT, path)
        raise failure
    return array


def read_images(mosaics: Mosaics, *, options: RasterOptions) -> dict[str, DataArray | DataTree]:
    """Build one image ``mosaic_z<index>`` per selected plane on a common source grid.

    All selected grayscale channels must agree on native YX dimensions
    and dtype. The inverse instrument transform applies to every mosaic.
    Without this calibration, the common frame stays in mosaic pixels.
    """
    transformations: dict[str, BaseTransformation] = (
        {"mosaic_pixels": Identity()} if mosaics.transform is None else {"global": read_transform(mosaics.transform)}
    )

    images: dict[str, DataArray | DataTree] = {}

    reference: tuple[tuple[int, ...], np.dtype[np.generic]] | None = None
    for layer in mosaics.layers:
        arrays = [_read_channel(channel.path) for channel in layer.channels]
        for channel, array in zip(layer.channels, arrays, strict=True):
            if reference is None:
                # TIFF inspection provides finite integer dimensions; Dask's
                # general Array annotation also permits unknown NaN dimensions.
                reference = (cast("tuple[int, ...]", array.shape), array.dtype)
            elif (array.shape, array.dtype) != reference:
                message = (
                    f"Expected common shape {reference[0]} and dtype {reference[1]}. "
                    f"Found YX shape {array.shape} and dtype {array.dtype}."
                )
                failure = ReaderFormatError(message)
                add_source_note(failure, _GRID_CONTEXT, channel.path)
                raise failure

        image = da.stack(arrays, axis=0)
        scale_factors = options.image_scale_factors(image, element="a MERSCOPE mosaic")
        images[f"mosaic_z{layer.z}"] = Image2DModel.parse(
            image,
            dims=_IMAGE_AXES,
            c_coords=[channel.stain for channel in layer.channels],
            rgb=False,
            scale_factors=scale_factors,
            chunks=options.image_chunks(),
            transformations=transformations,
        )
    return images
