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

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers._utils.image.axes import normalize_raster_axes
from spatialdata_io.readers._utils.image.ome import ome_channel_names, ome_pixel_sizes_um
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level
from spatialdata_io.readers.steinbock._layout import MaskSource
from spatialdata_io.readers.steinbock._metadata import Grid, read_image_metadata
from spatialdata_io.readers.steinbock._schemas import IMAGE_METADATA_CONTEXT

if TYPE_CHECKING:
    from collections.abc import Mapping

    from dask.array import Array
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.image.tiff.metadata import TiffMetadata
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.steinbock._layout import ImageLayout, ImageSource, MaskLayout

_IMAGE_AXES = ("c", "y", "x")
_LABEL_AXES = ("y", "x")
_IMAGE_CONTEXT = SourceIdentity("steinbock", "OME image")
_MASK_CONTEXT = SourceIdentity("steinbock", "mask")


@dataclass(frozen=True, slots=True)
class Image:
    """Native channels and whether they carry measured marker names."""

    source: ImageSource
    data: Array
    channels: list[str]
    named: bool


@dataclass(frozen=True, slots=True)
class Rasters:
    """The selected lazy arrays and their common acquisition grid."""

    grid: Grid
    image: Image | None
    labels: Array | None


def inspect_rasters(layout: ImageLayout | MaskLayout) -> dict[str, Rasters]:
    """Create lazy native rasters and one mutable grid per acquisition.

    A selected mask fixes the YX extent for its paired image. Reconcile
    optional CSV metadata here and leave the grid open to evidence from
    the table before assigning a physical frame.
    """
    metadata = layout.metadata
    records = read_image_metadata(metadata, {a.name for a in layout.acquisitions}) if metadata is not None else {}
    result = {}
    for acquisition in layout.acquisitions:
        if isinstance(acquisition, MaskSource):
            data, tiff = _read_raster(acquisition.file, target_axes=_LABEL_AXES, context=_MASK_CONTEXT)
        else:
            data, tiff = _read_raster(acquisition.file, target_axes=_IMAGE_AXES, context=_IMAGE_CONTEXT)

        grid = Grid(acquisition, (int(data.shape[-2]), int(data.shape[-1])), len(layout.acquisitions) > 1)
        if metadata is not None and acquisition.name in records:
            with reading(IMAGE_METADATA_CONTEXT, metadata):
                grid.add_metadata(records[acquisition.name], source="images.csv")

        if not isinstance(acquisition, MaskSource):
            result[acquisition.name] = Rasters(grid, _image(acquisition, data, tiff, grid), None)
            continue

        if data.dtype.kind not in {"i", "u"}:
            message = f"Expected integer mask pixels. Found dtype {data.dtype}."
            failure = ReaderFormatError(message)
            add_source_note(failure, _MASK_CONTEXT, acquisition.file)
            raise failure
        with reading(_MASK_CONTEXT, tiff.path):
            x, y = ome_pixel_sizes_um(tiff, series=0, axes=("x", "y"))
            grid.add_sizes((x, y), source="mask OME")

        paired = acquisition.image
        image = None
        if paired is not None:
            pixels, info = _read_raster(paired.file, target_axes=_IMAGE_AXES, context=_IMAGE_CONTEXT)
            image = _image(paired, pixels, info, grid)
        result[acquisition.name] = Rasters(grid, image, data)
    return result


def _image(source: ImageSource, data: Array, tiff: TiffMetadata, grid: Grid) -> Image:
    """Check the image against its acquisition grid and distinguish marker names from fallback IDs."""
    if data.shape[-2:] != grid.shape:
        message = f"Expected mask YX {grid.shape} of {grid.acquisition.name}. Found image YX {data.shape[-2:]}."
        failure = ReaderFormatError(message)
        add_source_note(failure, _IMAGE_CONTEXT, source.file)
        raise failure

    with reading(_IMAGE_CONTEXT, tiff.path):
        channels = ome_channel_names(tiff, series=0, count=int(data.shape[0]), samples=False)
    if channels is None or tiff.ome is None:
        message = "Expected a Steinbock OME-TIFF export. Found no OME metadata."
        failure = ReaderFormatError(message)
        add_source_note(failure, _IMAGE_CONTEXT, source.file)
        raise failure

    with reading(_IMAGE_CONTEXT, tiff.path):
        x, y = ome_pixel_sizes_um(tiff, series=0, axes=("x", "y"))
        grid.add_sizes((x, y), source="image OME")
    # The shared helper falls back to unique IDs if any name is missing or repeated.
    named = channels == [c.name for c in tiff.ome.images[0].pixels.channels]
    return Image(source, data, channels, named)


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
        transform = Identity() if grid.calibration is None else Scale(list(grid.calibration.spacing), axes=("x", "y"))
        image = item.image

        factors = None
        if item.labels is not None:
            key = grid.acquisition.key
            factors = options.label_scale_factors(item.labels, element=key)
            labels[key] = Labels2DModel.parse(
                item.labels,
                dims=_LABEL_AXES,
                chunks=options.label_chunks(),
                scale_factors=factors,
                transformations={grid.frame: transform},
            )

        if image is not None:
            if item.labels is None:
                factors = options.image_scale_factors(image.data, element=image.source.key)
            images[image.source.key] = Image2DModel.parse(
                image.data,
                dims=_IMAGE_AXES,
                c_coords=image.channels,
                rgb=False,
                chunks=options.image_chunks(),
                scale_factors=factors,
                transformations={grid.frame: transform},
            )
    return images, labels


def _read_raster(
    path: ArtifactFile, *, target_axes: tuple[str, ...], context: SourceIdentity
) -> tuple[Array, TiffMetadata]:
    """Return the lazy full-resolution pixels of the only series in the target axes, and the metadata."""
    with reading(context, path):
        metadata = inspect_tiff(path)
    with reading(context, metadata.path):
        raster = read_tiff(select_level(metadata, None, 0), identity=context)
    try:
        array = normalize_raster_axes(
            raster.data,
            tuple(axis.lower() for axis in raster.axes),
            target_axes=target_axes,
            add_missing=("c",) if "c" in target_axes else (),
        )
    except ValueError as error:
        message = f"Expected scientific 2D axes {target_axes}, with only singleton extra dimensions. Found {error!s}."
        failure = ReaderFormatError(message)
        add_source_note(failure, context, path)
        raise failure from error
    return array, metadata
