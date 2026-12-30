"""Stack registered MACSima planes lazily on one local micrometre grid.

Treat integral OME pixel positions as the upper left corners of the
processed planes. A common square pixel size maps local XY coordinates
to micrometres. Zero-pad to the union of the selected planes without
resampling. When both images are requested, the nuclear stains reuse the
full stack's lazy planes. SpatialData handles chunks and pyramid levels.

References
----------
- `Miltenyi Biotec, registration in MACS iQ View
  <https://static.miltenyibiotec.com/asset/150655405641/document_pqr9fnu8q962n9lcl510jc9j7u/MACS_iQ_View_Analysis_Software_MACSima_Imaging_Platform_appnote#page=1>`_
- `MACSima pixel positions in processed exports
  <https://github.com/scverse/spatialdata-io/issues/419#issuecomment-5728709320>`_
- `OME Plane positions <https://www.openmicroscopy.org/Schemas/Documentation/Generated/OME-2016-06/ome_xsd.html>`_
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

import dask.array as da
from ome_types.model import UnitsLength
from spatialdata.models import Image2DModel
from spatialdata.transformations import Scale

from spatialdata_io.readers._utils.errors import ReaderFormatError, reading, warn_user
from spatialdata_io.readers._utils.image.ome import ome_pixel_sizes_um, require_matching_pixel_sizes
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers.macsima._schemas import pixel_offset

if TYPE_CHECKING:
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers.macsima._layout import Region
    from spatialdata_io.readers.macsima._metadata import Header


type Padding = tuple[tuple[int, int], tuple[int, int]]


def _grid(source: Header) -> tuple[float, tuple[int, int] | None]:
    """Read square pixel spacing in µm and the optional YX origin in pixels."""
    metadata = source.level.metadata
    x, y = ome_pixel_sizes_um(metadata, series=0, axes=("x", "y"))
    if metadata.ome is None or x is None or y is None:
        message = f"Expected physical pixel sizes. Found {(x, y)}."
        raise ReaderFormatError(message)
    require_matching_pixel_sizes((y,), (x,), axes="y")

    px, py = source.position_xy
    if px is None and py is None:
        return x, None
    plane = metadata.ome.images[0].pixels.planes[0]
    if px is None or py is None or (plane.position_x_unit, plane.position_y_unit) != (UnitsLength.PIXEL,) * 2:
        message = f"Expected PositionX and PositionY together in pixel units. Found position {(px, py)}."
        raise ReaderFormatError(message)
    return x, (pixel_offset(py), pixel_offset(px))


@dataclass(frozen=True, slots=True)
class Alignment:
    """Grid spacing, declared YX positions and applied padding by unique channel name."""

    spacing_um: float
    positions: dict[str, tuple[int, int] | None]
    padding: dict[str, Padding]


def align_planes(region: Region) -> Alignment:
    """Inspect the grid once for all planes used by either image."""
    first = region.channels[0].source
    with reading(first.context, first.path):
        scale, position = _grid(first)
    positions = {region.channels[0].name: position}
    for channel in region.channels[1:]:
        source = channel.source
        with reading(source.context, source.path):
            size, positions[channel.name] = _grid(source)
            dtype = source.level.storage.dtype
            if dtype != first.level.storage.dtype:
                message = f"Expected dtype {first.level.storage.dtype} of {first.path}. Found dtype {dtype}."
                raise ReaderFormatError(message)
            require_matching_pixel_sizes((size,), (scale,), axes="x")

    if len({pos is None for pos in positions.values()}) > 1:
        warn_user(f"macsima: assuming (0, 0) for missing plane positions in {region.directory}.")
    bounds = {}
    for channel in region.channels:
        y, x = positions[channel.name] or (0, 0)
        height, width = channel.source.level.storage.shape
        bounds[channel.name] = (y, x, y + height, x + width)

    top = min(b[0] for b in bounds.values())
    left = min(b[1] for b in bounds.values())
    bottom = max(b[2] for b in bounds.values())
    right = max(b[3] for b in bounds.values())
    shape = (bottom - top, right - left)
    with reading(first.context, first.path):
        _validate_extent(scale, shape)
    padding = {
        name: ((y - top, bottom - end_y), (x - left, right - end_x))
        for name, (y, x, end_y, end_x) in bounds.items()
        if (y, x, end_y, end_x) != (top, left, bottom, right)
    }
    if padding:
        warn_user(f"macsima: zero-padding planes in {region.directory} to a common YX shape of {shape}.")
    return Alignment(scale, positions, padding)


def _validate_extent(scale: float, shape: tuple[int, int]) -> None:
    """Require distinguishable pixel centres across the entire aligned grid."""
    # At the far edge, rounding can merge adjacent centres or put one on the boundary.
    for length in shape:
        extent = scale * length
        last = scale * (length - 0.5)
        if not (isfinite(extent) and 0 < scale * 0.5 <= last < extent and last > scale * (length - 1.5)):
            message = f"Expected finite extent with distinct pixel centres. Found spacing {scale} over {length} pixels."
            raise ReaderFormatError(message)


def make_images(region: Region, alignment: Alignment, raster: RasterOptions) -> dict[str, DataArray | DataTree]:
    """Place each lazy plane once, then stack the requested channels in image order."""
    planes = {}
    for channel in region.channels:
        source = channel.source
        data = read_tiff(source.level, identity=source.context, row_target=raster.chunks[1]).data
        if padding := alignment.padding.get(channel.name):
            data = da.pad(data, padding, mode="constant", constant_values=0)
        if alignment.padding:
            # Align chunk boundaries so distinct offsets do not fragment every channel.
            data = data.rechunk(raster.chunks[1:])
        planes[channel.name] = data

    images = {}
    scale = alignment.spacing_um
    for key, channels in region.products():
        names = [c.name for c in channels]
        stack = da.stack([planes[name] for name in names])
        images[key] = Image2DModel.parse(
            stack,
            dims=("c", "y", "x"),
            c_coords=names,
            rgb=False,
            chunks=raster.image_chunks(),
            scale_factors=raster.image_scale_factors(stack, element=key),
            transformations={region.frame: Scale([scale, scale], axes=("x", "y"))},
        )
    return images
