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

if TYPE_CHECKING:
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.image.tiff.metadata import TiffMetadata
    from spatialdata_io.readers.macsima._channels import Channel
    from spatialdata_io.readers.macsima._layout import Region


type Padding = tuple[tuple[int, int], tuple[int, int]]


def _grid(metadata: TiffMetadata) -> tuple[float, tuple[int, int] | None]:
    """Read square pixel spacing in micrometres and the optional YX position in pixels.

    Accept physical sizes in micrometres or nanometres. When present,
    both plane coordinates must be integral pixel offsets.
    """
    x, y = ome_pixel_sizes_um(metadata, series=0, axes=("x", "y"))
    if metadata.ome is None or x is None or y is None:
        message = f"Expected physical pixel sizes in µm or nm. Found {(x, y)}."
        raise ReaderFormatError(message)
    pixels = metadata.ome.images[0].pixels
    units = (pixels.physical_size_x_unit, pixels.physical_size_y_unit)
    if not set(units) <= {UnitsLength.MICROMETER, UnitsLength.NANOMETER}:
        message = f"Expected physical pixel sizes in µm or nm. Found units {units}."
        raise ReaderFormatError(message)
    require_matching_pixel_sizes((y,), (x,), axes="y")

    if not pixels.planes:
        return x, None
    plane = pixels.planes[0]
    px, py = plane.position_x, plane.position_y
    if px is None and py is None:
        return x, None
    if (
        px is None
        or py is None
        or max(abs(px), abs(py)) >= 2**53
        or not px.is_integer()
        or not py.is_integer()
        or (plane.position_x_unit, plane.position_y_unit) != (UnitsLength.PIXEL,) * 2
    ):
        message = (
            f"Expected integral PositionX and PositionY in pixel units with magnitude below 2**53. "
            f"Found position {(px, py)}."
        )
        raise ReaderFormatError(message)
    return x, (int(py), int(px))


@dataclass(frozen=True, slots=True)
class Alignment:
    """Grid spacing, declared YX positions and applied padding by regional channel index."""

    spacing_um: float
    positions: dict[int, tuple[int, int] | None]
    padding: dict[int, Padding]


def align_planes(region: Region) -> Alignment:
    """Inspect the grid once for all planes used by either image."""
    indices = region.plane_indices
    first = region.channels[indices[0]].source
    with reading(first.context, first.path):
        scale, position = _grid(first.level.metadata)
    positions = {indices[0]: position}
    for i in indices[1:]:
        source = region.channels[i].source
        with reading(source.context, source.path):
            size, positions[i] = _grid(source.level.metadata)
            dtype = source.level.storage.dtype
            if dtype != first.level.storage.dtype:
                message = f"Expected dtype {first.level.storage.dtype} of {first.path}. Found dtype {dtype}."
                raise ReaderFormatError(message)
            require_matching_pixel_sizes((size,), (scale,), axes="x")

    if len({pos is None for pos in positions.values()}) > 1:
        warn_user(f"macsima: assuming (0, 0) for missing plane positions in {region.directory}.")
    bounds = {}
    for i, pos in positions.items():
        y, x = pos or (0, 0)
        height, width = region.channels[i].source.level.storage.shape
        bounds[i] = (y, x, y + height, x + width)

    top = min(b[0] for b in bounds.values())
    left = min(b[1] for b in bounds.values())
    bottom = max(b[2] for b in bounds.values())
    right = max(b[3] for b in bounds.values())
    shape = (bottom - top, right - left)
    with reading(first.context, first.path):
        _validate_extent(scale, shape)
    padding = {
        i: ((y - top, bottom - end_y), (x - left, right - end_x))
        for i, (y, x, end_y, end_x) in bounds.items()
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


def _plane(channel: Channel, padding: Padding | None) -> da.Array:
    """Place one lazy YX plane on the selected grid."""
    data = read_tiff(channel.source.level, identity=channel.source.context).data
    return da.pad(data, padding, mode="constant", constant_values=0) if padding else data


def make_images(region: Region, alignment: Alignment, raster: RasterOptions) -> dict[str, DataArray | DataTree]:
    """Build full and nuclear images on the same local micrometre grid.

    A nuclear-only request needs only the matching stain planes. When both
    products are requested, select stains from the full lazy stack using
    their original indices so that channel labels remain aligned.
    """
    indices = region.plane_indices
    scale = alignment.spacing_um
    padding = alignment.padding
    planes = [_plane(region.channels[i], padding.get(i)) for i in indices]
    if padding:
        # Align chunk boundaries before stacking so distinct offsets do not fragment every channel.
        planes = [plane.rechunk(raster.chunks[1:]) for plane in planes]
    stack = da.stack(planes)
    factors = raster.image_scale_factors(stack, element=f"MACSima region {region.name!r}")

    images = {}
    for product in region.products:
        data = stack if product.indices == indices else stack[list(product.indices)]
        images[product.key] = Image2DModel.parse(
            data,
            dims=("c", "y", "x"),
            c_coords=[region.channels[i].name for i in product.indices],
            rgb=False,
            chunks=raster.image_chunks(),
            scale_factors=factors,
            transformations={region.frame: Scale([scale, scale], axes=("x", "y"))},
        )
    return images
