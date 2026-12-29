"""Build a lazy image from caller-declared storage axes and a selected raster.

Normalize the caller's storage axes to CYX or CZYX, adding a singleton
channel when needed. TIFF tasks read tiles or strips from the selected
series and level. PNG and JPEG tasks decode whole frames. A transform to
micrometres requires complete base-level OME sizes on unchanged spatial axes.

References
----------
https://ome-model.readthedocs.io/en/stable/ome-tiff/specification.html
https://www.openmicroscopy.org/Schemas/OME/2016-06/ome.xsd
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from spatialdata.models import Image2DModel, Image3DModel
from spatialdata.transformations import Identity, Scale

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, reading
from spatialdata_io.readers._utils.image.axes import normalize_raster_axes
from spatialdata_io.readers._utils.image.channels import channel_names
from spatialdata_io.readers._utils.image.jpeg import read_jpeg
from spatialdata_io.readers._utils.image.ome import ome_pixel_sizes_um
from spatialdata_io.readers._utils.image.png import read_png
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level

if TYPE_CHECKING:
    from collections.abc import Mapping

    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.image.raster import ImageFormat, LazyRaster
    from spatialdata_io.readers._utils.image.tiff.selection import TiffLevelSelection, TiffRaster
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile


def _validate_channels(selection: TiffLevelSelection) -> None:
    """Check OME channel records against storage even if the caller reassigns C or S."""
    ome = selection.metadata.ome
    if ome is None:
        return
    pixels = ome.images[selection.series].pixels
    storage = selection.storage
    sizes = dict(zip(storage.axes, storage.shape, strict=True))
    channels, samples = sizes.get("C", 1), sizes.get("S", 1)
    # All planes in a decoded TIFF level share one sample layout.
    declared_samples = {channel.samples_per_pixel or 1 for channel in pixels.channels}
    if len(pixels.channels) != channels or declared_samples != {samples} or pixels.size_c != channels * samples:
        message = (
            f"Found {len(pixels.channels)} OME channels with SizeC={pixels.size_c} and "
            f"SamplesPerPixel values {sorted(declared_samples)[:5]}. "
            f"TIFF series {selection.series} level {selection.level} requires C={channels}, S={samples}."
        )
        raise ReaderFormatError(message)


def _physical_transform(selection: TiffLevelSelection, axes: str) -> Identity | Scale:
    """Use complete base-level OME sizes only on unchanged spatial axes."""
    if selection.level != 0 or selection.metadata.ome is None:
        return Identity()
    declared = "".join(selection.storage.axes).lower()
    if any(axes.find(axis) != declared.find(axis) for axis in "xyz"):
        return Identity()

    spatial: tuple[Literal["x", "y", "z"], ...] = ("x", "y", "z") if "z" in axes else ("x", "y")
    sizes = ome_pixel_sizes_um(selection.metadata, series=selection.series, axes=spatial)
    # Mixing physical and pixel axes in one frame is not a valid calibration.
    calibrated = [size for size in sizes if size is not None]
    return Scale(calibrated, axes=spatial) if len(calibrated) == len(spatial) else Identity()


@dataclass(frozen=True, slots=True)
class ImageInput:
    """Validated image options shared by direct reads and store conversion.

    The supplied axes describe decoded storage order. The chunk sizes
    describe the final channel-first array. Keeping those orders distinct
    lets a TIFF row read use the chunk size of the correct output axis.
    """

    coordinate_system: str
    kind: ImageFormat
    axes: str
    series: int | None
    level: int
    options: RasterOptions
    context = SourceIdentity("generic", "image")

    def _read_raster(
        self, file: ArtifactFile, chunks: Mapping[str, int]
    ) -> tuple[LazyRaster | TiffRaster, Identity | Scale]:
        """Resolve TIFF selection and calibration while the storage axes are available."""
        if self.kind == "png":
            return read_png(file, identity=self.context), Identity()
        if self.kind == "jpeg":
            return read_jpeg(file, identity=self.context), Identity()

        with reading(self.context, file):
            selection = select_level(inspect_tiff(file), self.series, self.level, option="tiff_series")
            _validate_channels(selection)
            rows = selection.storage.row_target(chunks, self.axes)
            raster = read_tiff(selection, identity=self.context, row_target=rows)
            return raster, _physical_transform(selection, self.axes)

    def read(self, file: ArtifactFile) -> DataArray | DataTree:
        """Normalize the decoded axes before generating pyramid levels."""
        volume = "z" in self.axes
        model = Image3DModel if volume else Image2DModel
        chunks = self.options.image_chunks(volume=volume)
        raster, transform = self._read_raster(file, chunks)
        with reading(self.context, file):
            normalized = normalize_raster_axes(raster.data, self.axes, target_axes=model.dims, add_missing=("c",))
            factors = self.options.image_scale_factors(normalized, element="the image")
            channels = channel_names(raster, self.axes, count=int(normalized.shape[0]))

        return model.parse(
            normalized,
            c_coords=channels,
            transformations={self.coordinate_system: transform},
            scale_factors=factors,
            chunks=chunks,
        )
