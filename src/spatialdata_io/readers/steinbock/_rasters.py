"""Inspect native grids once and build lazy scientific images and integer labels.

Read level zero of the only TIFF series as lazy CYX intensities or integer
YX labels. Paired rasters share their native shape, transform and spatial
chunks. The mask determines whether the pair can be downsampled safely.
Complete, unique OME channel names permit a check against the measured
panel. Fallback channel IDs label the image without implying marker identity.

References
----------
https://github.com/BodenmillerGroup/steinbock/blob/848fc5ed547c5c98f25d69b29b75de9be9824f3c/steinbock/export/_cli/_cli.py
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from spatialdata.models import Image2DModel, Labels2DModel
from spatialdata.transformations import Identity, Scale

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, reading
from spatialdata_io.readers._utils.image.axes import normalize_raster_axes
from spatialdata_io.readers._utils.image.ome import ome_channel_names, ome_pixel_sizes_um
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level
from spatialdata_io.readers.steinbock._layout import Segmented
from spatialdata_io.readers.steinbock._metadata import Grid, read_image_metadata
from spatialdata_io.readers.steinbock._schemas import IMAGE_METADATA_CONTEXT

if TYPE_CHECKING:
    from collections.abc import Mapping

    from dask.array import Array
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.image.tiff.metadata import TiffMetadata
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.steinbock._layout import ImageOnly, Layout

_IMAGE_AXES = ("c", "y", "x")
_LABEL_AXES = ("y", "x")
_IMAGE_CONTEXT = SourceIdentity("steinbock", "OME image")
_MASK_CONTEXT = SourceIdentity("steinbock", "mask")


@dataclass(frozen=True, slots=True)
class Image:
    """Native channels and whether they carry measured marker names."""

    data: Array
    channels: list[str]
    named: bool


@dataclass(frozen=True, slots=True)
class Rasters:
    """The selected lazy arrays and their common acquisition grid."""

    grid: Grid
    image: Image | None
    labels: Array | None


def _read_raster(path: ArtifactFile, *, mask: bool) -> tuple[Array, TiffMetadata]:
    """Read the native plane grid without applying an implicit rotation or reflection."""
    axes, identity = (_LABEL_AXES, _MASK_CONTEXT) if mask else (_IMAGE_AXES, _IMAGE_CONTEXT)
    metadata = inspect_tiff(path, include_base_planes=True)
    level = select_level(metadata, None, 0)
    for plane in level.storage.planes:
        if plane.orientation not in (None, 1):
            message = (
                f"Expected top-left TIFF planes. Found orientation {plane.orientation} "
                f"in {plane.path} IFD {plane.index}."
            )
            raise ReaderFormatError(message)
    raster = read_tiff(level, identity=identity)
    try:
        data = normalize_raster_axes(raster.data, raster.axes, target_axes=axes, add_missing=() if mask else ("c",))
    except ValueError as error:
        message = f"Expected scientific 2D axes {axes}, with only singleton extra dimensions. Found {error!s}."
        raise ReaderFormatError(message) from error
    if mask and data.dtype.kind not in {"i", "u"}:
        message = f"Expected integer mask pixels. Found dtype {data.dtype}."
        raise ReaderFormatError(message)
    return data, metadata


def _inspect(acquisition: ImageOnly | Segmented) -> Rasters:
    """Establish the native grid from a mask when selected, otherwise from the image."""
    if isinstance(acquisition, Segmented):
        with reading(_MASK_CONTEXT, acquisition.mask):
            labels, tiff = _read_raster(acquisition.mask, mask=True)
            grid = Grid(acquisition, (int(labels.shape[0]), int(labels.shape[1])))
            x, y = ome_pixel_sizes_um(tiff, series=0, axes=("x", "y"))
            grid.add_sizes((x, y), source="mask OME")
        path = acquisition.image
        if path is None:
            return Rasters(grid, None, labels)
    else:
        labels = grid = None
        path = acquisition.image

    with reading(_IMAGE_CONTEXT, path):
        data, tiff = _read_raster(path, mask=False)
        shape = (int(data.shape[1]), int(data.shape[2]))
        if grid is None:
            grid = Grid(acquisition, shape)
        elif shape != grid.shape:
            message = f"Expected mask YX {grid.shape} of {acquisition.name}. Found image YX {shape}."
            raise ReaderFormatError(message)
        channels = ome_channel_names(tiff, series=0, count=int(data.shape[0]), samples=False)
        if channels is None or tiff.ome is None:
            message = "Expected a Steinbock OME-TIFF export. Found no OME metadata."
            raise ReaderFormatError(message)
        # Fallback IDs label planes but cannot identify measured markers.
        named = channels == [c.name for c in tiff.ome.images[0].pixels.channels]
        grid.image_channels = len(channels)
        x, y = ome_pixel_sizes_um(tiff, series=0, axes=("x", "y"))
        grid.add_sizes((x, y), source="image OME")
    return Rasters(grid, Image(data, channels, named), labels)


def inspect_rasters(layout: Layout) -> dict[str, Rasters]:
    """Check selected TIFFs and sidecar declarations before opening the potentially large table."""
    metadata = layout.metadata
    records = read_image_metadata(metadata, {a.name for a in layout.acquisitions}) if metadata is not None else {}
    result = {}
    for acquisition in layout.acquisitions:
        item = _inspect(acquisition)
        if row := records.get(acquisition.name):
            with reading(IMAGE_METADATA_CONTEXT, metadata):
                item.grid.add_metadata(row, source="images.csv")
        result[acquisition.name] = item
    return result


def build_rasters(
    rasters: Mapping[str, Rasters], options: RasterOptions
) -> tuple[dict[str, DataArray | DataTree], dict[str, DataArray | DataTree]]:
    """Apply the resolved frame and spacing to each image and mask pair.

    Paired images reuse the mask's eligible pyramid levels so that a label
    dtype requiring native resolution also keeps its image at native scale.
    """
    images = {}
    labels = {}
    for item in rasters.values():
        grid = item.grid
        calibration = grid.calibration
        transform = Identity() if calibration is None else Scale(list(calibration.spacing), axes=("x", "y"))
        image = item.image

        factors = None
        if item.labels is not None:
            key = grid.acquisition.key("cell_labels")
            factors = options.label_scale_factors(item.labels, element=key)
            labels[key] = Labels2DModel.parse(
                item.labels,
                dims=_LABEL_AXES,
                chunks=options.label_chunks(),
                scale_factors=factors,
                transformations={grid.frame: transform},
            )

        if image is not None:
            key = grid.acquisition.key("fullres_image")
            if item.labels is None:
                factors = options.image_scale_factors(image.data, element=key)
            images[key] = Image2DModel.parse(
                image.data,
                dims=_IMAGE_AXES,
                c_coords=image.channels,
                rgb=False,
                chunks=options.image_chunks(),
                scale_factors=factors,
                transformations={grid.frame: transform},
            )
    return images, labels
