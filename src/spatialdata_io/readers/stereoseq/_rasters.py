"""Read SAW registered images and masks lazily through the shared TIFF boundary.

The reader requires a single-series TIFF for each product registered to
the DNB expression grid. When calibrated, the raster transform aligns the centre of
each pixel to its bin-1 grid position in the count products.

- ``<stain>_regist.tif`` (registered microscopy) and ``bin1_img.tif``
  (expression intensity) become ``(c, y, x)`` images with the source dtype and
  channel order. Their channels are ``r, g, b(, a)`` only when the TIFF
  declares an RGB colour model for its samples axis (the shared rule in
  ``readers._utils.image``); otherwise they are positional. A grayscale image
  gains one channel.
- ``*_mask.tif``, ``*_tissue_cut.tif``, ``*_mask_edm_dis_<d>.tif`` and
  ``bin1_img_tissue_cut.tif`` become ``(y, x)`` labels with the source boolean
  or integer values. A non-singleton channel or samples axis fails.

Extra axes must be singleton. Only the first full-resolution level
provides source pixels. The model generates coarser levels using
``scale_factors``. Use the base grid to measure a mask, as downsampling
can omit small objects.

References
----------
- `SAW 8.2 count outputs
  <https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/analysis/outputs/count-outputs>`_
- `STOmics gene expression format
  <https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/advanced/expression-matrix-format>`_
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from spatialdata.models import Image2DModel, Labels2DModel

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers._utils.image.axes import normalize_raster_axes
from spatialdata_io.readers._utils.image.channels import raster_channel_names
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level

if TYPE_CHECKING:
    from collections.abc import Mapping

    from dask.array import Array
    from spatialdata.transformations import BaseTransformation
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.image.tiff.selection import TiffRaster
    from spatialdata_io.readers.stereoseq._layout import ImageSource


def _read(source: ImageSource) -> TiffRaster:
    """Read the single full-resolution series of one registered TIFF."""
    context = SourceIdentity("stereoseq", source.name)
    with reading(context, source.file):
        metadata = inspect_tiff(source.file)
    with reading(context, metadata.path):
        return read_tiff(select_level(metadata, None, 0), identity=context)


def _normalize(
    lazy: TiffRaster, source: ImageSource, axes: tuple[str, ...], *, target: tuple[str, ...], expected: str
) -> Array:
    """Report incompatible TIFF axes with the source path and expected product dimensions."""
    try:
        return normalize_raster_axes(lazy.data, axes, target_axes=target, add_missing=("c",) if "c" in target else ())
    except ValueError as error:
        message = f"Expected {expected}. Found {error!s}."
        failure = ReaderFormatError(message)
        add_source_note(failure, SourceIdentity("stereoseq", source.name), source.file)
        raise failure from error


def read_image(
    source: ImageSource, *, raster: RasterOptions, transformations: Mapping[str, BaseTransformation]
) -> DataArray | DataTree:
    """Read one 2D microscopy or expression image lazily as CYX."""
    lazy = _read(source)
    declared = tuple(axis.lower() for axis in lazy.axes)
    # Interleaved samples and scientific channels both become the channel axis.
    axes = tuple("c" if axis == "s" else axis for axis in declared)
    data = _normalize(
        lazy,
        source,
        axes,
        target=("c", "y", "x"),
        expected="Y and X axes with at most one channel or samples axis and only singleton other axes",
    )

    scale_factors = raster.image_scale_factors(data, element=f"Stereo-seq image {source.name!r}")

    return Image2DModel.parse(
        data,
        dims=("c", "y", "x"),
        c_coords=raster_channel_names(lazy.color, samples="s" in declared, ome=None),
        rgb=False,
        scale_factors=scale_factors,
        chunks=raster.image_chunks(),
        transformations=dict(transformations),
    )


def read_mask(
    source: ImageSource, *, raster: RasterOptions, transformations: Mapping[str, BaseTransformation]
) -> DataArray | DataTree:
    """Read one single-channel mask lazily as YX labels with its source values."""
    lazy = _read(source)
    # Masks have no channel semantics; a non-singleton C or S axis fails.
    data = _normalize(
        lazy, source, lazy.axes, target=("y", "x"), expected="Y and X axes with only singleton other axes"
    )
    if data.dtype.kind not in "biu":
        message = f"Expected a boolean or integer mask. Found {data.dtype} pixels."
        failure = ReaderFormatError(message)
        add_source_note(failure, SourceIdentity("stereoseq", source.name), source.file)
        raise failure

    scale_factors = raster.label_scale_factors(data, element=f"Stereo-seq mask {source.name!r}")

    return Labels2DModel.parse(
        data,
        dims=("y", "x"),
        scale_factors=scale_factors,
        chunks=raster.label_chunks(),
        transformations=dict(transformations),
    )
