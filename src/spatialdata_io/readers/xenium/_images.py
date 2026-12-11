"""Read Xenium morphology images lazily with their OME channel names.

XOA 1.x writes single-file ``morphology_focus.ome.tif`` and
``morphology_mip.ome.tif``. XOA 2.0+ writes one OME-TIFF per channel in
``morphology_focus/`` (``morphology_focus_NNNN`` or, from 4.0,
``chNNNN_<marker>``); every file lists the complete UUID-linked set, whose
channel order is the OME channel order. File names are not channel labels.
Protein channels carry a documented +100 intensity offset in their metadata;
pixels are returned as recorded.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from ome_types.model import UnitsLength
from spatialdata.models import Image2DModel
from spatialdata.transformations import Scale

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.image.axes import normalize_raster_axes
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level

if TYPE_CHECKING:
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers.xenium._layout import MorphologyImage

# Pixel sizes are decimal text in both experiment.xenium and the OME metadata.
_PIXEL_SIZE_RTOL = 1e-9


def read_morphology(
    image: MorphologyImage, *, pixel_size: float, raster: RasterOptions, context: ReaderErrorContext
) -> DataArray | DataTree:
    """Return one CYX morphology image in the micrometre frame without reading pixels.

    Raises
    ------
    ReaderFormatError
        If the file has not exactly one OME image series, has unnamed or repeated
        channels, a calibration other than ``pixel_size``, a linked file set
        different from the OME-TIFF files beside it, or declared axes other than
        channels, Y and X (and singleton axes).
    ValueError
        If ``raster`` requests more downsampling than the image extent allows.
    """
    metadata = inspect_tiff(image.entry, context=context)

    def error(*, found: str, expected: str) -> ReaderFormatError:
        """Identify the morphology entry responsible for an OME contract error."""
        return ReaderFormatError(context=context, path=image.entry, found=found, expected=expected)

    selection = select_level(metadata, None, 0, context=context)
    # Inspection pairs every series with one OME image, so only OME's absence remains.
    if metadata.ome is None:
        raise error(found="a TIFF without OME metadata", expected="one OME image series")
    pixels = metadata.ome.images[selection.series].pixels

    names = [channel.name for channel in pixels.channels]
    if any(not name for name in names) or len(set(names)) != len(names):
        raise error(found=f"channel names {names!r}", expected="unique nonempty OME channel names")

    for size, unit in (
        (pixels.physical_size_x, pixels.physical_size_x_unit),
        (pixels.physical_size_y, pixels.physical_size_y_unit),
    ):
        if (
            size is None
            or unit != UnitsLength.MICROMETER
            or not math.isclose(size, pixel_size, rel_tol=_PIXEL_SIZE_RTOL)
        ):
            raise error(found=f"physical pixel size {size} {unit}", expected=f"{pixel_size} µm from experiment.xenium")

    # A block without a file reference lives in the entry file itself. Names are
    # compared, not resolved paths, so symlinked files keep their bundle names.
    linked = {
        image.name if block.uuid is None or block.uuid.file_name is None else block.uuid.file_name
        for block in pixels.tiff_data_blocks
    }
    if linked != image.members:
        raise error(
            found=f"OME-linked files {sorted(linked)}",
            expected=f"exactly the OME-TIFF files {sorted(image.members)}",
        )

    lazy = read_tiff(selection, context=context)
    try:
        data = normalize_raster_axes(lazy.data, lazy.axes, target_axes=("c", "y", "x"), add_missing=("c",))
    except ValueError as cause:
        raise error(found=str(cause), expected="channel, Y and X axes with only singleton other axes") from cause
    if data.shape[0] != len(names):
        raise error(found=f"{data.shape[0]} channels for {len(names)} names", expected="one OME name per channel")

    scale_factors = raster.image_scale_factors(data, element="the morphology image")
    return Image2DModel.parse(
        data,
        dims=("c", "y", "x"),
        c_coords=[str(name) for name in names],
        rgb=False,
        scale_factors=scale_factors,
        chunks=raster.image_chunks(),
        transformations={"global": Scale([pixel_size, pixel_size], axes=("y", "x"))},
    )
