"""Construct lazy, padded MACSima channel stacks as SpatialData images.

Each channel TIFF is one ``(y, x)`` plane read lazily through the shared TIFF
reader, zero-padded onto the stack canvas and stacked as ``(c, y, x)`` in
channel order. The image maps pixels to micrometres with the stack's square
OME pixel size, ``Scale([size, size])``, into the stack's coordinate system.
Channels are named by the plan; MACSima planes are never RGB.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import dask.array as da
from spatialdata.models import Image2DModel
from spatialdata.transformations import Scale

from spatialdata_io.readers._utils.errors import ReaderErrorContext
from spatialdata_io.readers._utils.image.axes import normalize_raster_axes
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level
from spatialdata_io.readers.macsima._channels import NO_PADDING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers.macsima._channels import PlannedChannel

_IMAGE_AXES = ("c", "y", "x")


def _channel_array(channel: PlannedChannel) -> da.Array:
    """Read one channel lazily and zero-pad it onto the stack canvas."""
    context = ReaderErrorContext("macsima", "channel image", detected_version=channel.source.format_version)
    raster = read_tiff(select_level(channel.source.tiff, 0, 0, context=context), context=context)
    plane = normalize_raster_axes(raster.data, raster.axes, target_axes=("y", "x"))
    if channel.padding == NO_PADDING:
        return plane
    return da.pad(plane, channel.padding, mode="constant", constant_values=0)


def make_image(
    channels: Sequence[PlannedChannel],
    *,
    frame: str,
    pixel_size_um: float,
    raster: RasterOptions,
) -> DataArray | DataTree:
    """Stack planned channels as a lazy CYX image in the stack's coordinate system.

    ``frame`` is in micrometers through the validated isotropic OME scale. Building the image reads no
    pixels; channels shared with another stack reuse the same graph keys.
    """
    stack = da.stack([_channel_array(channel) for channel in channels])
    scale_factors = raster.image_scale_factors(stack, element=f"MACSima stack {frame!r}")

    transformation = Scale([pixel_size_um, pixel_size_um], axes=("x", "y"))
    return Image2DModel.parse(
        stack,
        dims=_IMAGE_AXES,
        c_coords=[channel.name for channel in channels],
        rgb=False,
        chunks=raster.image_chunks(),
        scale_factors=scale_factors,
        transformations={frame: transformation},
    )
