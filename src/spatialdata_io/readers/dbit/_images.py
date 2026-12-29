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
from spatialdata_io.readers._utils.image.cyx import normalize_cyx_image
from spatialdata_io.readers._utils.image.jpeg import read_jpeg
from spatialdata_io.readers._utils.image.png import read_png
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level
from spatialdata_io.readers.dbit._layout import IMAGE_CONTEXT

if TYPE_CHECKING:
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.image.options import ImageOptions
    from spatialdata_io.readers._utils.metadata.json import JsonValue
    from spatialdata_io.readers.dbit._layout import ImageSource

_IMAGE_AXES = ("c", "y", "x")


@dataclass(frozen=True, slots=True)
class ImageGrid:
    """Selected native pixel extent and resolved stored TIFF indexes."""

    frame: str
    width: int
    height: int
    tiff: tuple[int, int] | None

    def metadata(self) -> dict[str, JsonValue]:
        """Describe the stored pixel grid independently of any generated pyramid."""
        record: dict[str, JsonValue] = {
            "frame": self.frame,
            "units": "pixel",
            "width": self.width,
            "height": self.height,
        }
        if self.tiff is not None:
            series, level = self.tiff
            record["source"] = {"tiff_series": series, "tiff_level": level}
        return record


def read_image(
    source: ImageSource,
    dataset_id: str,
    *,
    options: ImageOptions,
    tiff_level: int = 0,
) -> tuple[DataArray | DataTree, ImageGrid]:
    """Return the lazy image and its native grid for optional whole-grid alignment."""
    path = source.path
    tiff = None
    frame = f"dbit_{dataset_id}_image_pixels"
    if source.kind == "tiff":
        with reading(IMAGE_CONTEXT, path):
            metadata = inspect_tiff(path)
            selection = select_level(metadata, options.tiff_series, tiff_level, option="tiff_series")
        tiff = selection.index
        frame = f"dbit_{dataset_id}_tiff_s{tiff[0]}_l{tiff[1]}_pixels"
        lazy = read_tiff(selection, identity=IMAGE_CONTEXT)
    elif source.kind == "png":
        lazy = read_png(path, identity=IMAGE_CONTEXT)
    else:
        lazy = read_jpeg(path, identity=IMAGE_CONTEXT)

    with reading(IMAGE_CONTEXT, lazy.path):
        image, channels = normalize_cyx_image(lazy, options.data_axes)
    parsed = Image2DModel.parse(
        image,
        dims=_IMAGE_AXES,
        c_coords=channels,
        rgb=False,
        scale_factors=options.raster.image_scale_factors(image, element="the tissue image"),
        chunks=options.raster.image_chunks(),
        transformations={frame: Identity()},
    )
    return parsed, ImageGrid(frame, int(image.shape[2]), int(image.shape[1]), tiff)
