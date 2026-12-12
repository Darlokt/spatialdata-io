"""Build a lazy image from caller-declared storage axes and a selected raster.

Normalize the caller's storage axes to CYX or CZYX, adding a singleton
channel when needed. TIFF tasks read tiles or strips from the selected
series and level. PNG and JPEG tasks decode whole frames. A transform to
micrometres requires complete base-level OME sizes on unchanged spatial axes.

References
----------
https://ome-model.readthedocs.io/en/stable/ome-tiff/specification.html
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from spatialdata.models import Image2DModel, Image3DModel
from spatialdata.transformations import Identity, Scale

from spatialdata_io.readers._utils.errors import ReaderErrorContext, add_reader_context
from spatialdata_io.readers._utils.image.axes import normalize_raster_axes
from spatialdata_io.readers._utils.image.channels import channel_names
from spatialdata_io.readers._utils.image.jpeg import read_jpeg
from spatialdata_io.readers._utils.image.ome import ome_pixel_sizes_um
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.image.png import read_png
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import (
    TiffLevelSelection,
    TiffRaster,
    select_level,
    validate_tiff_index,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.image.raster import LazyRaster
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

type _ImageFormat = Literal["tiff", "png", "jpeg"]

_FORMATS: dict[str, _ImageFormat] = {
    ".btf": "tiff",
    ".tif": "tiff",
    ".tiff": "tiff",
    ".png": "png",
    ".jpeg": "jpeg",
    ".jpg": "jpeg",
}
_VOLUME_AXES = ("c", "z", "y", "x")
_CANONICAL_AXES: dict[frozenset[str], tuple[str, ...]] = {
    frozenset("yx"): ("c", "y", "x"),
    frozenset("cyx"): ("c", "y", "x"),
    frozenset("zyx"): _VOLUME_AXES,
    frozenset("czyx"): _VOLUME_AXES,
}
_SPATIAL_AXES = ("x", "y", "z")
_CONTEXT = ReaderErrorContext("generic", "image")


def _source_axes(data_axes: str) -> tuple[str, ...]:
    """Return the caller's lowercase axes, one string permuting a supported axis set."""
    if not isinstance(data_axes, str):
        message = f"data_axes must be a string such as 'cyx'; found {type(data_axes).__name__}."
        raise TypeError(message)
    axes = tuple(data_axes.lower())
    # The length check rejects repeated axes, which collapse in the set.
    if frozenset(axes) not in _CANONICAL_AXES or len(axes) != len(set(axes)):
        message = f"data_axes must be a permutation of 'yx', 'cyx', 'zyx', or 'czyx'; found {data_axes!r}."
        raise ValueError(message)
    return axes


def prepare_image(  # noqa: PLR0913
    suffix: str,
    *,
    coordinate_system: str,
    data_axes: str | None,
    tiff_series: int | None,
    tiff_level: int,
    scale_factors: Sequence[int] | Literal["auto"],
    chunks: int | tuple[int, int, int] | tuple[int, int, int, int] | None,
) -> ImageInput:
    """Validate the selected decoder, axes, indices and rank-specific options before I/O."""
    image_format = _FORMATS.get(suffix)
    if image_format is None:
        message = f"Unsupported image suffix {suffix!r}. Expected one of {tuple(_FORMATS)}."
        raise ValueError(message)
    if data_axes is None:
        message = "data_axes must be provided for image inputs."
        raise ValueError(message)
    axes = _source_axes(data_axes)

    validate_tiff_index(tiff_series, parameter="tiff_series", optional=True)
    validate_tiff_index(tiff_level, parameter="tiff_level", optional=False)
    if image_format != "tiff" and (tiff_series is not None or tiff_level != 0):
        message = "tiff_series and tiff_level can only select TIFF-family inputs."
        raise ValueError(message)

    if "z" not in axes and isinstance(chunks, tuple) and len(chunks) == len(_VOLUME_AXES):
        message = "Four chunks require a volume with a z axis."
        raise ValueError(message)
    return ImageInput(
        coordinate_system,
        image_format,
        axes,
        tiff_series,
        tiff_level,
        make_raster_options(scale_factors, chunks, allow_volume=True),
    )


def _spatial_positions(axes: tuple[str, ...]) -> tuple[str | None, ...]:
    """Keep each spatial axis in its source position for comparison with the declared OME axes."""
    return tuple(axis if axis in _SPATIAL_AXES else None for axis in axes)


def _physical_transform(raster: LazyRaster | TiffRaster, axes: tuple[str, ...]) -> Identity | Scale:
    """Map native pixels to micrometres when every retained axis has an OME size.

    A stored level above zero or a reinterpretation of a spatial axis breaks
    the association with base-level OME sizes. In either case keep the whole
    image in a single pixel frame.
    """
    if (
        not isinstance(raster, TiffRaster)
        or not isinstance(selection := raster.selection, TiffLevelSelection)
        or selection.level != 0
    ):
        return Identity()
    metadata, series = selection.metadata, selection.series
    if metadata.ome is None:
        return Identity()

    # An explicit reinterpretation of spatial axes breaks their OME association.
    declared = tuple(axis.lower() for axis in raster.axes)
    if _spatial_positions(declared) != _spatial_positions(axes):
        return Identity()

    spatial_axes: tuple[Literal["x", "y", "z"], ...] = tuple(axis for axis in _SPATIAL_AXES if axis in axes)
    declared_sizes = ome_pixel_sizes_um(metadata, series=series, axes=spatial_axes, context=_CONTEXT)
    sizes = [size for size in declared_sizes if size is not None]
    # Mixing physical and pixel axes in one frame is not a valid calibration.
    return Scale(sizes, axes=spatial_axes) if len(sizes) == len(spatial_axes) else Identity()


@dataclass(frozen=True, slots=True)
class ImageInput:
    """Validated image options shared by direct reads and store conversion.

    The supplied axes describe decoded storage order. The chunk sizes
    describe the final channel-first array. Keeping those orders distinct
    lets a TIFF row read use the chunk size of the correct output axis.
    """

    coordinate_system: str
    image_format: _ImageFormat
    axes: tuple[str, ...]
    series: int | None
    level: int
    options: RasterOptions
    context = _CONTEXT

    def _read_raster(self, file: ArtifactFile, chunks: Mapping[str, int]) -> LazyRaster | TiffRaster:
        """Choose the lazy decoder and size TIFF row reads in the caller's storage axes."""
        if self.image_format == "tiff":
            metadata = inspect_tiff(file, context=_CONTEXT)
            selection = select_level(metadata, self.series, self.level, context=_CONTEXT, option="tiff_series")
            return read_tiff(selection, context=_CONTEXT, row_target=selection.storage.row_target(chunks, self.axes))
        if self.image_format == "png":
            return read_png(file, context=_CONTEXT)
        return read_jpeg(file, context=_CONTEXT)

    def read(self, file: ArtifactFile) -> DataArray | DataTree:
        """Build a lazy CYX or CZYX image from the caller's decoded storage axes.

        Normalize axes before generating levels. Resolve physical spacing and
        channel labels against the original storage order, where the source
        metadata can still be matched to the caller's interpretation.
        """
        source_axes = self.axes
        target_axes = _CANONICAL_AXES[frozenset(source_axes)]
        chunks_by_axis = self.options.image_chunks(volume="z" in source_axes)
        raster = self._read_raster(file, chunks_by_axis)

        try:
            normalized = normalize_raster_axes(
                raster.data,
                source_axes,
                target_axes=target_axes,
                add_missing=("c",) if "c" not in source_axes else (),
            )
        except ValueError as error:
            # The axes are the caller's, so a mismatch with the file is a caller error.
            add_reader_context(error, context=_CONTEXT, path=file)
            raise

        factors = self.options.image_scale_factors(normalized, element="the image")
        transform = _physical_transform(raster, source_axes)
        channels = channel_names(raster, source_axes, count=int(normalized.shape[0]), context=_CONTEXT)

        model = Image2DModel if target_axes == ("c", "y", "x") else Image3DModel
        return model.parse(
            normalized,
            dims=target_axes,
            c_coords=channels,
            transformations={self.coordinate_system: transform},
            scale_factors=factors,
            chunks=chunks_by_axis,
        )
