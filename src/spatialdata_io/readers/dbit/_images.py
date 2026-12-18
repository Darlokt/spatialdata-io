"""Build a lazy CYX tissue image in its selected native pixel frame.

The selected TIFF series and level identify a pixel frame. PNG and JPEG
use the acquisition's image frame. Registration uses the native width and
height of that frame regardless of generated pyramid levels. Channel names
follow the declared colour model and OME metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from spatialdata.models import Image2DModel
from spatialdata.transformations import Identity

from spatialdata_io.readers._utils.errors import reading
from spatialdata_io.readers._utils.image.axes import validate_data_axes
from spatialdata_io.readers._utils.image.cyx import normalize_cyx_image
from spatialdata_io.readers._utils.image.jpeg import read_jpeg
from spatialdata_io.readers._utils.image.png import read_png
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level, validate_tiff_index
from spatialdata_io.readers.dbit._layout import IMAGE_CONTEXT

if TYPE_CHECKING:
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.image.raster import ImageFormat
    from spatialdata_io.readers.dbit._layout import ImageSource

_IMAGE_AXES = ("c", "y", "x")


@dataclass(frozen=True, slots=True)
class ImageGrid:
    """Selected native pixel extent and resolved stored TIFF indexes."""

    frame: str
    width: int
    height: int
    tiff: tuple[int, int] | None


def validate_image_options(
    data_axes: str | None, tiff_series: int | None, tiff_level: int, *, kind: ImageFormat | None
) -> None:
    """Validate the caller's source axes and TIFF selections before any I/O.

    The rank of ``data_axes`` and the range of the TIFF indexes depend on the
    file and are checked when it is read.
    """
    validate_data_axes(data_axes)
    validate_tiff_index(tiff_series, parameter="tiff_series", optional=True)
    validate_tiff_index(tiff_level, parameter="tiff_level", optional=False)
    if kind != "tiff" and (data_axes is not None or tiff_series is not None or tiff_level != 0):
        message = "data_axes, tiff_series and tiff_level require a TIFF-family tissue_image_file."
        raise ValueError(message)


def read_image(  # noqa: PLR0913 - Independent native grid and representation parameters.
    source: ImageSource,
    dataset_id: str,
    *,
    data_axes: str | None,
    tiff_series: int | None,
    tiff_level: int,
    raster: RasterOptions,
) -> tuple[DataArray | DataTree, ImageGrid]:
    """Return the lazy image and its native grid for optional whole-grid alignment."""
    path = source.path
    tiff = None
    frame = f"dbit_{dataset_id}_image_pixels"
    if source.kind == "tiff":
        with reading(IMAGE_CONTEXT, path):
            metadata = inspect_tiff(path)
        with reading(IMAGE_CONTEXT, metadata.path):
            selection = select_level(metadata, tiff_series, tiff_level, option="tiff_series")
        tiff = selection.index
        frame = f"dbit_{dataset_id}_tiff_s{tiff[0]}_l{tiff[1]}_pixels"
        lazy = read_tiff(selection, identity=IMAGE_CONTEXT)
    elif source.kind == "png":
        lazy = read_png(path, identity=IMAGE_CONTEXT)
    else:
        lazy = read_jpeg(path, identity=IMAGE_CONTEXT)

    with reading(IMAGE_CONTEXT, lazy.path):
        image, channels = normalize_cyx_image(lazy, data_axes)
    scale_factors = raster.image_scale_factors(image, element="the tissue image")
    parsed = Image2DModel.parse(
        image,
        dims=_IMAGE_AXES,
        c_coords=channels,
        rgb=False,
        scale_factors=scale_factors,
        chunks=raster.image_chunks(),
        transformations={frame: Identity()},
    )
    return parsed, ImageGrid(frame, int(image.shape[2]), int(image.shape[1]), tiff)
