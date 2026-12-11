"""Build lazy H&E and immunofluorescence images for Atera and Xenium.

The `post-instrument image examples from 10x Genomics
<https://www.10xgenomics.com/support/software/tenx-explorer/latest/tutorials/image-alignment>`_
pair OME-TIFF images with registrations.
The readers use the first TIFF series at level zero so the pixel grid
matches the full-resolution coordinates used for registration. Supplying
a transformation places the image in its destination frame without warping
the source data.

The shared TIFF reader owns inspection and decoding. Axis normalization
maps interleaved YXS and planar SYX samples to CYX. Declared RGB(A) samples
use colour names. Applicable OME channels use their names or IDs, with
positional labels for axes that have no matching channel metadata. Requested
chunks and pyramid levels apply to the output model. Construction reads
metadata eagerly and leaves pixel reads to the selected Dask tasks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from spatialdata.models import Image2DModel

from spatialdata_io.readers._utils.image.cyx import normalize_cyx_image
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level

if TYPE_CHECKING:
    from spatialdata.transformations import BaseTransformation
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_AXES = ("c", "y", "x")


def read_post_run_image(
    image: ArtifactFile,
    *,
    transformations: dict[str, BaseTransformation],
    data_axes: str | None,
    raster: RasterOptions,
    context: ReaderErrorContext,
) -> DataArray | DataTree:
    """Return lazy CYX pixels with their supplied SpatialData transformation.

    Parameters
    ----------
    image
        Validated path to the post-run TIFF.
    transformations
        Image-pixel maps keyed by the reader's destination frames.
    data_axes
        Validated source axis override, or ``None`` to use TIFF metadata.
    raster
        Normalized output chunks and pyramid options.
    context
        Identifies the reader and image in inspection and decoding failures.

    Returns
    -------
    xarray.DataArray or xarray.DataTree
        Lazy CYX image at one scale or a pyramid of lazy CYX images.

    Raises
    ------
    ValueError
        If lowercase ``data_axes`` cannot be mapped to CYX for the image (with
        a note naming it), or ``raster`` requests more downsampling than the
        image extent allows.
    ReaderFormatError
        If the image metadata or its declared axes are malformed.
    """
    metadata = inspect_tiff(image, context=context)
    lazy = read_tiff(select_level(metadata, 0, 0, context=context), context=context)
    data, channels = normalize_cyx_image(lazy, data_axes, context=context)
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
