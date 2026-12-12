"""Inspect native MCMICRO grids before constructing any lazy rasters.

The registration supplies XY spacing for unresampled descendants. Backsub
can copy X to both axes and change its unit. Coreograph crops retain native
spacing but have local origins. Each tissue mask has its own grid. Native
TIFF metadata is inspected once even for a table-only read. Only returned
rasters acquire Dask graphs and generated pyramid levels.

References
----------
- `Backsub 0.4.1 metadata handling
  <https://github.com/SchapiroLabor/background_subtraction/blob/v0.4.1/background_sub.py>`_
- `Backsub 0.5.1 OME writer
  <https://github.com/SchapiroLabor/background_subtraction/blob/v0.5.1/backsub/ome_writer.py>`_
- `Coreograph 2.2.9 crop and ImageJ writer
  <https://github.com/HMS-IDAC/UNetCoreograph/blob/2.2.9/UNetCoreograph.py#L743-L769>`_
- `Coreograph 2.4.6 channel selection and OME writer
  <https://github.com/HMS-IDAC/UNetCoreograph/blob/2.4.6/UNetCoreograph.py#L1114-L1219>`_
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from spatialdata.models import Image2DModel, Labels2DModel
from spatialdata.transformations import Identity, Scale

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.image.axes import normalize_raster_axes
from spatialdata_io.readers._utils.image.ome import ome_pixel_sizes_um, require_matching_pixel_sizes
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level

if TYPE_CHECKING:
    from spatialdata.transformations import BaseTransformation
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.image.tiff.selection import TiffLevelSelection
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.mcmicro._schemas import MarkerPanel

_IMAGE_AXES = ("c", "y", "x")
_LABEL_AXES = ("y", "x")
_PIXEL_FRAME_SUFFIX = "_pixels"
_IMAGE_CONTEXT = ReaderErrorContext("mcmicro", "image")
_LABELS_CONTEXT = ReaderErrorContext("mcmicro", "labels")
_CALIBRATION_CONTEXT = ReaderErrorContext("mcmicro", "OME calibration")


@dataclass(frozen=True, slots=True)
class ImageGrid:
    """The inspected base extent, declared XY sizes and frame of one raster grid.

    Keep each declared parent axis for agreement checks. Only a complete
    pair calibrates. ``rewritten`` tracks a known Backsub declaration that
    later stages may copy verbatim.
    """

    name: str
    shape: tuple[int, int]
    declared_sizes_um: tuple[float | None, float | None]
    calibrated_frame: str
    rewritten: tuple[float | None, float | None] | None = None

    @property
    def spacing_um(self) -> tuple[float, float] | None:
        """Return the complete XY spacing in micrometres per pixel, if declared."""
        x, y = self.declared_sizes_um
        return None if x is None or y is None else (x, y)

    @property
    def frame(self) -> str:
        """Return the micrometre frame when calibrated, else the grid's pixel frame."""
        return self.calibrated_frame if self.spacing_um is not None else f"{self.name}{_PIXEL_FRAME_SUFFIX}"

    @property
    def calibration(self) -> str:
        """Describe the calibration evidence recorded with physical positions."""
        return (
            f"Registered image OME PhysicalSizeX/PhysicalSizeY in source units. XY={self.spacing_um!r} micrometer/pixel"
        )

    def transformations(self) -> dict[str, BaseTransformation]:
        """Map the grid to its single frame."""
        spacing = self.spacing_um
        return {self.frame: Identity() if spacing is None else Scale(list(spacing), axes=("x", "y"))}


@dataclass(frozen=True, slots=True)
class Raster:
    """A closed native TIFF selection with its resolved scientific grid."""

    level: TiffLevelSelection
    grid: ImageGrid

    @property
    def channels(self) -> int:
        """Return the number of named planes before model construction."""
        storage = self.level.storage
        return storage.shape[storage.axes.index("C")] if "C" in storage.axes else 1


def _inspect(path: ArtifactFile, name: str, frame: str, *, labels: bool) -> Raster:
    """Read the native YX grid and OME spacing, permitting only singleton extra axes."""
    context = _LABELS_CONTEXT if labels else _IMAGE_CONTEXT
    metadata = inspect_tiff(path, context=context)
    level = select_level(metadata, None, 0, context=context)
    storage = level.storage
    sizes = dict(zip(storage.axes, storage.shape, strict=True))
    allowed = "YX" if labels else "CYX"
    if (
        len(sizes) != len(storage.axes)
        or not {"Y", "X"} <= sizes.keys()
        or any(size != 1 and axis not in allowed for axis, size in sizes.items())
    ):
        raise ReaderFormatError(
            context=context,
            path=path,
            found=f"axes {storage.axes} shape {storage.shape}",
            expected=f"{allowed} with only singleton additional axes",
        )
    if labels and storage.dtype.kind not in {"u", "i"}:
        raise ReaderFormatError(
            context=context, path=path, found=str(storage.dtype), expected="integer labels with background zero"
        )

    x, y = ome_pixel_sizes_um(metadata, series=0, axes=("x", "y"), context=_CALIBRATION_CONTEXT)
    return Raster(level, ImageGrid(name, (sizes["Y"], sizes["X"]), (x, y), frame))


def _agree(source: Raster, grid: ImageGrid, owner: str) -> None:
    """Compare overlapping XY declarations, allowing an inherited Backsub rewrite."""
    sizes = source.grid.declared_sizes_um
    if grid.rewritten is not None and sizes == grid.rewritten:
        return
    require_matching_pixel_sizes(
        sizes,
        grid.declared_sizes_um,
        axes="xy",
        context=_CALIBRATION_CONTEXT,
        path=source.level.path,
        expected=f"calibration agreeing with {owner}, XY {grid.declared_sizes_um} µm",
    )


def _derived(source: Raster, parent: Raster, *, backsub: Literal["labsyspharm", "nf_core"] | None) -> ImageGrid:
    """Transfer the registration spacing to a corrected image or crop.

    Backsub preserves the slide extent but can write X spacing on both
    axes. Recognize that specific rewrite, warn and retain the parent
    spacing for descendants. Other conflicting declarations fail.
    """
    grid = source.grid
    reference = parent.grid
    if backsub and grid.shape != reference.shape:
        raise ReaderFormatError(
            context=_IMAGE_CONTEXT,
            path=source.level.path,
            found=f"corrected YX {grid.shape}",
            expected=f"original grid {reference.shape}",
        )

    rewritten = reference.rewritten
    if backsub and grid.declared_sizes_um != reference.declared_sizes_um:
        x = reference.declared_sizes_um[0]
        if backsub == "nf_core":
            ome = parent.level.metadata.ome
            x = (ome.images[0].pixels.physical_size_x if ome else None) or 1.0
        if x is not None and grid.declared_sizes_um == (x, x):
            rewritten = (x, x)
            warnings.warn(
                f"mcmicro: Backsub spacing {rewritten} µm at {source.level.path} copies X. "
                f"Using registration XY {reference.declared_sizes_um} µm from {parent.level.path}.",
                UserWarning,
                stacklevel=3,
            )

    if grid.declared_sizes_um != rewritten:
        _agree(source, reference, str(parent.level.path))
    return ImageGrid(grid.name, grid.shape, reference.declared_sizes_um, grid.calibrated_frame, rewritten)


def inspect_image(  # noqa: PLR0913, RUF100 - Parent calibration and panel identity are independent.
    path: ArtifactFile,
    *,
    name: str,
    frame: str,
    panel: MarkerPanel | None,
    parent: Raster | None = None,
    backsub: Literal["labsyspharm", "nf_core"] | None = None,
) -> Raster:
    """Check native extent and spacing, plus channel identity when a panel is available."""
    source = _inspect(path, name, frame, labels=False)
    if parent:
        source = Raster(source.level, _derived(source, parent, backsub=backsub))
        if not backsub and source.channels != parent.channels:
            raise ReaderFormatError(
                context=_IMAGE_CONTEXT,
                path=path,
                found=f"{source.channels} core channels",
                expected=f"all {parent.channels} parent channels",
            )

    if panel:
        if source.channels != len(panel.features):
            raise ReaderFormatError(
                context=_IMAGE_CONTEXT,
                path=path,
                found=f"{source.channels} channels for {len(panel.features)} markers",
                expected="one registered channel per markers.csv row",
            )
        ome = source.level.metadata.ome
        if backsub and ome:
            names = [channel.name for channel in ome.images[0].pixels.channels]
            if any(names) and names != panel.var["marker_name"].tolist():
                raise ReaderFormatError(
                    context=_IMAGE_CONTEXT,
                    path=path,
                    found=f"OME channel names {names}",
                    expected="raw reduced markers in plane order",
                )
    return source


def inspect_labels(path: ArtifactFile, grid: ImageGrid) -> Raster:
    """Check a mask against its measured source without scheduling pixel reads."""
    source = _inspect(path, grid.name, grid.frame, labels=True)
    if source.grid.shape != grid.shape:
        raise ReaderFormatError(
            context=_LABELS_CONTEXT,
            path=path,
            found=f"YX shape {source.grid.shape}",
            expected=f"image grid {grid.shape}",
        )
    _agree(source, grid, grid.name)
    return Raster(source.level, grid)


def read_image(source: Raster, channels: tuple[str, ...], options: RasterOptions) -> DataArray | DataTree:
    """Build the selected CYX image with panel-defined channels."""
    raster = read_tiff(source.level, context=_IMAGE_CONTEXT)
    image = normalize_raster_axes(raster.data, raster.axes, target_axes=_IMAGE_AXES, add_missing=("c",))
    return Image2DModel.parse(
        image,
        dims=_IMAGE_AXES,
        c_coords=list(channels),
        rgb=False,
        scale_factors=options.image_scale_factors(image, element="an MCMICRO raster"),
        chunks=options.image_chunks(),
        transformations=source.grid.transformations(),
    )


def read_labels(source: Raster, options: RasterOptions) -> DataArray | DataTree:
    """Build lazy YX labels in the original integer dtype."""
    raster = read_tiff(source.level, context=_LABELS_CONTEXT)
    labels = normalize_raster_axes(raster.data, raster.axes, target_axes=_LABEL_AXES)
    return Labels2DModel.parse(
        labels,
        dims=_LABEL_AXES,
        scale_factors=options.label_scale_factors(labels, element="an MCMICRO mask"),
        chunks=options.label_chunks(),
        transformations=source.grid.transformations(),
    )


def read_mask(path: ArtifactFile, *, name: str, options: RasterOptions) -> DataArray | DataTree:
    """Build an independent tissue mask with only its own calibration."""
    return read_labels(_inspect(path, name, name, labels=True), options)
