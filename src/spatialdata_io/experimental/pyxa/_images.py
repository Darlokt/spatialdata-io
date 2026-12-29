"""Construct the lazy CZYX image from one inspected Pyxa mosaic grid.

The image omits the singleton time axis and preserves source channel order
and unsigned sample dtype. Native reads use logical chunks, including the
inner chunks of sharded arrays.
The shared Zarr reader opens and closes the source for each computed chunk.
The SpatialData image model optionally builds coarser scales from this grid.

References
----------
https://huggingface.co/datasets/Stellaromics/demo
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from spatialdata.models import Image3DModel

from spatialdata_io.experimental.pyxa._layout import MOSAIC_CONTEXT
from spatialdata_io.experimental.pyxa._transforms import mosaic_transform
from spatialdata_io.readers._utils.image.zarr import read_zarr

if TYPE_CHECKING:
    from xarray import DataArray, DataTree

    from spatialdata_io.experimental.pyxa._transforms import MosaicGrid
    from spatialdata_io.readers._utils.image.options import RasterOptions


def read_image(grid: MosaicGrid, *, raster: RasterOptions) -> DataArray | DataTree:
    """Build the CZYX image with native samples and registration."""
    return Image3DModel.parse(
        read_zarr(grid.array, identity=MOSAIC_CONTEXT)[0],
        dims=("c", "z", "y", "x"),
        c_coords=list(grid.channels),
        transformations={"global": mosaic_transform(grid)},
        scale_factors=raster.pyramid_scale_factors(grid.shape, element="mosaic_image"),
        chunks=raster.image_chunks(volume=True),
    )
