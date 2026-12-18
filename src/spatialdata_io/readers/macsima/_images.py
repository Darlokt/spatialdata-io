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

from math import isfinite
from typing import TYPE_CHECKING

import dask.array as da
from ome_types.model import UnitsLength
from spatialdata.models import Image2DModel
from spatialdata.transformations import Scale

from spatialdata_io.readers._utils.errors import ReaderFormatError, add_source_note, reading, warn_user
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


type Padding = tuple[tuple[int, int], tuple[int, int]]


def _grid(source: Header) -> tuple[float, tuple[int, int] | None]:
    """Read square pixel spacing in micrometres and the optional YX position in pixels.

    Accept physical sizes in micrometres or nanometres. When present,
    both plane coordinates must be integral pixel offsets.
    """
    metadata = source.level.metadata
    if metadata.ome is None:
        message = "Expected a calibrated plane. Found missing OME."
        failure = ReaderFormatError(message)
        add_source_note(failure, source.context, source.path)
        raise failure

    pixels = metadata.ome.images[0].pixels
    with reading(source.context, metadata.path):
        x, y = ome_pixel_sizes_um(metadata, series=0, axes=("x", "y"))
    units = (pixels.physical_size_x_unit, pixels.physical_size_y_unit)
    if x is None or y is None or not set(units) <= {UnitsLength.MICROMETER, UnitsLength.NANOMETER}:
        message = f"Expected physical pixel sizes in µm or nm. Found physical sizes {(x, y)} units {units}."
        failure = ReaderFormatError(message)
        add_source_note(failure, source.context, source.path)
        raise failure
    with reading(source.context, source.path):
        require_matching_pixel_sizes(
            (y,),
            (x,),
            axes="y",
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
        or max(abs(px), abs(py)) >= 2**53
        or not px.is_integer()
        or not py.is_integer()
        or (plane.position_x_unit, plane.position_y_unit) != (UnitsLength.PIXEL,) * 2
    ):
        message = (
            f"Expected integral PositionX and PositionY in pixel units with magnitude below 2**53. "
            f"Found position {(px, py)}."
        )
        failure = ReaderFormatError(message)
        add_source_note(failure, source.context, source.path)
        raise failure
    return x, (int(py), int(px))


def _alignment(region: Region, indices: Sequence[int]) -> tuple[float, dict[int, Padding]]:
    """Calculate padding in YX order, keyed by the original regional channel index."""
    first = region.channels[indices[0]].source
    scale, position = _grid(first)
    positions = {indices[0]: position}
    for i in indices[1:]:
        source = region.channels[i].source
        size, positions[i] = _grid(source)
        if source.level.storage.dtype != first.level.storage.dtype:
            message = (
                f"Expected dtype {first.level.storage.dtype} of {first.path}. Found dtype {source.level.storage.dtype}."
            )
            failure = ReaderFormatError(message)
            add_source_note(failure, source.context, source.path)
            raise failure
        with reading(source.context, source.path):
            require_matching_pixel_sizes(
                (size,),
                (scale,),
                axes="x",
            )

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
    _validate_extent(first, scale, shape)
    padding = {
        i: ((y - top, bottom - end_y), (x - left, right - end_x))
        for i, (y, x, end_y, end_x) in bounds.items()
        if (y, x, end_y, end_x) != (top, left, bottom, right)
    }
    if padding:
        warn_user(f"macsima: zero-padding planes in {region.directory} to a common YX shape of {shape}.")
    return scale, padding


def _validate_extent(first: Header, scale: float, shape: tuple[int, int]) -> None:
    """Require distinguishable pixel centres across the entire aligned grid."""
    # At the far edge, rounding can merge adjacent centres or put one on the boundary.
    for length in shape:
        extent = scale * length
        last = scale * (length - 0.5)
        if not (isfinite(extent) and 0 < scale * 0.5 <= last < extent and last > scale * (length - 1.5)):
            message = f"Expected finite extent with distinct pixel centres. Found spacing {scale} over {length} pixels."
            failure = ReaderFormatError(message)
            add_source_note(failure, first.context, first.path)
            raise failure


def _plane(channel: Channel, padding: Padding | None) -> da.Array:
    """Place one lazy YX plane on the selected grid."""
    raster = read_tiff(channel.source.level, identity=channel.source.context)
    data = normalize_raster_axes(raster.data, raster.axes, target_axes=("y", "x"))
    return da.pad(data, padding, mode="constant", constant_values=0) if padding else data


def make_images(
    region: Region, products: tuple[Element, ...], raster: RasterOptions
) -> tuple[dict[str, DataArray | DataTree], dict[int, Padding]]:
    """Build full and nuclear images on the same local micrometre grid.

    A nuclear-only request needs only the matching stain planes. When both
    products are requested, select stains from the full lazy stack using
    their original indices so that channel labels remain aligned.
    """
    full = "fullres_image" in products
    nuclear = "nuclei_image" in products
    if not (full or nuclear):
        return {}, {}

    indices = region.indices("fullres_image" if full else "nuclei_image")
    scale, padding = _alignment(region, indices)
    planes = [_plane(region.channels[i], padding.get(i)) for i in indices]
    if padding:
        # Align chunk boundaries before stacking so distinct offsets do not fragment every channel.
        planes = [plane.rechunk(raster.chunks[1:]) for plane in planes]
    stack = da.stack(planes)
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
        images[region.key("fullres_image")] = image(stack, [c.name for c in region.channels])
    if nuclear:
        subset = stack[list(region.nuclear), :, :] if full else stack
        images[region.key("nuclei_image")] = image(subset, [region.channels[i].name for i in region.nuclear])
    return images, padding
