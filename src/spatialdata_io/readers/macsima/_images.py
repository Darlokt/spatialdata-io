"""Stack registered MACSima planes lazily on one local micrometre grid.

An OME stage position need not locate a corner of a processed image. Use
it only to check registration. A common square pixel size maps local XY
coordinates to micrometres. The requested planes must share an extent
and dtype. When both images are requested, the nuclear stains reuse the
full stack's lazy planes. SpatialData handles chunks and pyramid levels.

References
----------
- `Miltenyi Biotec, registration in MACS iQ View
  <https://static.miltenyibiotec.com/asset/150655405641/document_pqr9fnu8q962n9lcl510jc9j7u/MACS_iQ_View_Analysis_Software_MACSima_Imaging_Platform_appnote#page=1>`_
- `OME Plane positions <https://www.openmicroscopy.org/Schemas/Documentation/Generated/OME-2016-06/ome_xsd.html>`_
"""

from __future__ import annotations

from math import isfinite
from typing import TYPE_CHECKING

import dask.array as da
from ome_types.model import UnitsLength
from spatialdata.models import Image2DModel
from spatialdata.transformations import Scale

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.image.axes import normalize_raster_axes
from spatialdata_io.readers._utils.image.ome import ome_pixel_sizes_um, require_matching_pixel_sizes
from spatialdata_io.readers._utils.image.tiff.read import read_tiff

if TYPE_CHECKING:
    from collections.abc import Sequence

    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers.macsima._channels import Channel
    from spatialdata_io.readers.macsima._layout import Element, Region
    from spatialdata_io.readers.macsima._metadata import Header


def _grid(source: Header) -> tuple[float, tuple[float, float] | None]:
    """Read square pixel spacing in micrometres and the optional XY position in pixels.

    Accept physical sizes in micrometres or nanometres. When present,
    both plane coordinates must be integral pixel offsets.
    """
    metadata = source.level.metadata
    if metadata.ome is None:
        raise ReaderFormatError(
            context=source.context, path=source.path, found="missing OME", expected="a calibrated plane"
        )

    pixels = metadata.ome.images[0].pixels
    x, y = ome_pixel_sizes_um(metadata, series=0, axes=("x", "y"), context=source.context)
    units = (pixels.physical_size_x_unit, pixels.physical_size_y_unit)
    if x is None or y is None or not set(units) <= {UnitsLength.MICROMETER, UnitsLength.NANOMETER}:
        raise ReaderFormatError(
            context=source.context,
            path=source.path,
            found=f"physical sizes {(x, y)} units {units}",
            expected="physical pixel sizes in µm or nm",
        )
    require_matching_pixel_sizes(
        (y,), (x,), axes="y", context=source.context, path=source.path, expected="square pixels"
    )

    if not pixels.planes:
        return x, None
    plane = pixels.planes[0]
    px, py = plane.position_x, plane.position_y
    if px is None and py is None:
        return x, None
    if (
        px is None
        or py is None
        or not px.is_integer()
        or not py.is_integer()
        or (plane.position_x_unit, plane.position_y_unit) != (UnitsLength.PIXEL,) * 2
    ):
        raise ReaderFormatError(
            context=source.context,
            path=source.path,
            found=f"position {(px, py)}",
            expected="integral PositionX and PositionY in pixel units",
        )
    return x, (px, py)


def _scale(channels: Sequence[Channel]) -> float:
    """Require one grid with distinguishable pixel centres across all emitted channels."""
    first = channels[0].source
    storage = first.level.storage
    scale, position = _grid(first)

    # At the far edge, rounding can merge adjacent centres or put one on the boundary.
    for length in storage.shape:
        extent = scale * length
        last = scale * (length - 0.5)
        if not (isfinite(extent) and 0 < scale * 0.5 <= last < extent and last > scale * (length - 1.5)):
            raise ReaderFormatError(
                context=first.context,
                path=first.path,
                found=f"spacing {scale} over {length} pixels",
                expected="finite extent with distinct pixel centres",
            )

    for channel in channels[1:]:
        source = channel.source
        other = source.level.storage
        size, origin = _grid(source)
        if (storage.shape, storage.dtype, position) != (other.shape, other.dtype, origin):
            raise ReaderFormatError(
                context=source.context,
                path=source.path,
                found=f"shape {other.shape}, dtype {other.dtype}, XY {origin}",
                expected=f"registered grid of {first.path} with {storage.shape}, {storage.dtype}, XY {position}",
            )
        require_matching_pixel_sizes(
            (size,),
            (scale,),
            axes="x",
            context=source.context,
            path=source.path,
            expected=f"pixel size of {first.path}",
        )
    return scale


def _plane(channel: Channel) -> da.Array:
    """Expose a single lazy YX plane for stacking along the channel axis."""
    raster = read_tiff(channel.source.level, context=channel.source.context)
    return normalize_raster_axes(raster.data, raster.axes, target_axes=("y", "x"))


def make_images(
    region: Region, products: tuple[Element, ...], raster: RasterOptions
) -> dict[str, DataArray | DataTree]:
    """Build full and nuclear images on the same local micrometre grid.

    A nuclear-only request needs only the matching stain planes. When both
    products are requested, select stains from the full lazy stack using
    their original indices so that channel labels remain aligned.
    """
    full = "fullres_image" in products
    nuclear = "nuclei_image" in products
    if not (full or nuclear):
        return {}

    channels = region.channels if full else tuple(region.channels[i] for i in region.indices("nuclei_image"))
    scale = _scale(channels)
    stack = da.stack([_plane(c) for c in channels])
    factors = raster.image_scale_factors(stack, element=f"MACSima region {region.name!r}")

    def image(data: da.Array, names: list[str]) -> DataArray | DataTree:
        """Apply the region's common physical scale and pyramid levels to one channel selection."""
        return Image2DModel.parse(
            data,
            dims=("c", "y", "x"),
            c_coords=names,
            rgb=False,
            chunks=raster.image_chunks(),
            scale_factors=factors,
            transformations={region.frame: Scale([scale, scale], axes=("x", "y"))},
        )

    images = {}
    if full:
        images[region.key("fullres_image")] = image(stack, [c.name for c in channels])
    if nuclear:
        subset = stack[list(region.nuclear), :, :] if full else stack
        images[region.key("nuclei_image")] = image(subset, [region.channels[i].name for i in region.nuclear])
    return images
