"""Build lazy Xenium nucleus and cell segmentation labels from ``cells.zarr.zip``.

The cell archive reader has already selected the YX mask and checked its
integer dtype and calibration. Read the native chunks through the shared
Zarr source, register them in ``global`` micrometres using the Xenium pixel
size, then apply the caller's label chunks and requested pyramid levels.
The mask retains its source integer values for instance lookup.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from spatialdata.models import Labels2DModel
from spatialdata.transformations import Scale

from spatialdata_io.readers._utils.image.zarr import read_zarr

if TYPE_CHECKING:
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.image.zarr import ZarrArraySource


def read_labels(
    source: ZarrArraySource, *, pixel_size: float, raster: RasterOptions, context: ReaderErrorContext
) -> DataArray | DataTree:
    """Return one mask as a lazy ``(y, x)`` labels element in the micrometre frame.

    Tasks follow the native Zarr chunks, about one eighth of the image per axis in
    vendor stores, so even a small selection decodes whole vendor chunks.

    Raises
    ------
    ValueError
        If ``raster`` requests more downsampling than the mask extent allows.
    """
    data = read_zarr(source, context=context)
    scale_factors = raster.label_scale_factors(data, element=context.artifact)
    return Labels2DModel.parse(
        data,
        dims=("y", "x"),
        transformations={"global": Scale([pixel_size, pixel_size], axes=("y", "x"))},
        scale_factors=scale_factors,
        chunks=raster.label_chunks(),
    )
