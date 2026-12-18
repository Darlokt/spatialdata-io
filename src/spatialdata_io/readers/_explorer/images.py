"""Build lazy post-run images for Atera and Xenium.

Explorer registrations use the full-resolution pixel grid, so read level
zero of the first TIFF series. Preserve the native samples and attach the
supplied transformations. Shared TIFF handling interprets the channel
metadata and reads pixels on demand.

References
----------
- `Image Alignment in 10x Explorer
  <https://www.10xgenomics.com/support/software/tenx-explorer/latest/tutorials/image-alignment>`_
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from spatialdata.models import Image2DModel

from spatialdata_io.readers._utils.errors import reading
from spatialdata_io.readers._utils.image.cyx import normalize_cyx_image
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level

if TYPE_CHECKING:
    from spatialdata.transformations import BaseTransformation
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.errors import SourceIdentity
    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_AXES = ("c", "y", "x")


def read_post_run_image(
    image: ArtifactFile,
    *,
    transformations: dict[str, BaseTransformation],
    data_axes: str | None,
    raster: RasterOptions,
    context: SourceIdentity,
) -> DataArray | DataTree:
    """Return a lazy CYX image or pyramid in the supplied destination frames.

    Use TIFF axes unless the reader supplies a validated ``data_axes`` override.
    An incompatible override or pyramid request raises ``ValueError``. Invalid
    source metadata raises ``ReaderFormatError``.
    """
    with reading(context, image):
        metadata = inspect_tiff(image)
    with reading(context, metadata.path):
        lazy = read_tiff(select_level(metadata, 0, 0), identity=context)
    with reading(context, lazy.path):
        data, channels = normalize_cyx_image(lazy, data_axes)
    scale_factors = raster.image_scale_factors(data, element=f"the post-{context.reader.capitalize()} image")

    return Image2DModel.parse(
        data,
        dims=_AXES,
        c_coords=channels,
        rgb=False,
        scale_factors=scale_factors,
        chunks=raster.image_chunks(),
        transformations=transformations,
    )
