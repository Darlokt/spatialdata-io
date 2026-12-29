"""Construct the lazy seqFISH DAPI image and segmentation labels of one ROI.

Both rasters are single-series TIFFs read at full resolution:

- ``<ROI>_DAPI.tiff``: an OME-TIFF image with physical pixel sizes (see
  :mod:`._transforms`) and spatial axes ``YX`` plus optional singleton axes
  or a channel axis ``C``. It becomes a ``(c, y, x)`` image whose channel
  coordinates are the OME channel names, or their IDs when names are missing
  or repeated.
- ``<ROI>_Segmentation.tiff``: integer ``(y, x)`` cell labels, ``0`` for
  background and otherwise the cell ID, on the DAPI pixel grid. It must have
  the DAPI shape, and every OME physical size it declares must equal the DAPI
  one; a size it does not declare is inherited from DAPI.

Both are mapped into the ROI's micrometre frame by shifting pixel centres
to integer indices and applying the DAPI pixel scale.
The largest available cell ID must fit the label dtype before any geometry
drops. This check needs no pixel scan. Both returned rasters reject a
non-singleton samples axis, including RGB.

Reference-only reads inspect native dimensions, calibration and orientation
without imposing an image channel model. Lazy tasks reopen the original TIFFs.

References
----------
Example export, https://exampledata.scverse.org/spatialdata/raw_data/seqfish-2-test-dataset.zip
OME-TIFF, https://ome-model.readthedocs.io/en/stable/ome-tiff/specification.html
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from spatialdata.models import Image2DModel, Labels2DModel

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, reading
from spatialdata_io.readers._utils.image.axes import normalize_raster_axes, normalize_yx_plane
from spatialdata_io.readers._utils.image.ome import ome_channel_names, ome_pixel_sizes_um, require_matching_pixel_sizes
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level
from spatialdata_io.readers.seqfish._transforms import pixel_scale, raster_transform

if TYPE_CHECKING:
    from spatialdata.transformations import Scale
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.image.tiff.selection import TiffLevelSelection
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_DAPI_CONTEXT = SourceIdentity("seqfish", "DAPI")
_SEGMENTATION_CONTEXT = SourceIdentity("seqfish", "Segmentation")
_IMAGE_AXES = ("c", "y", "x")
_LABEL_AXES = ("y", "x")


def _inspect(path: ArtifactFile) -> tuple[TiffLevelSelection, tuple[int, int]]:
    """Inspect a TIFF once and require exactly one series, read at full resolution."""
    metadata = inspect_tiff(path, include_base_planes=True)
    level = select_level(metadata, None, 0)
    axes = level.storage.axes
    if axes.count("Y") != 1 or axes.count("X") != 1:
        message = f"Expected one Y and one X axis. Found axes {axes}."
        raise ReaderFormatError(message)
    sizes = dict(zip(axes, level.storage.shape, strict=True))
    for plane in level.storage.planes:
        if plane.orientation not in (1, None):
            message = (
                f"Expected top-left base planes (absent tag or 1). "
                f"Found TIFF orientation tag 274 = {plane.orientation} in {plane.path} IFD {plane.index}."
            )
            raise ReaderFormatError(message)
    return level, (sizes["Y"], sizes["X"])


@dataclass(frozen=True, slots=True)
class DapiGrid:
    """Closed TIFF metadata and native extent shared by image, mask and boundaries."""

    level: TiffLevelSelection
    shape: tuple[int, int]
    scale: Scale


def inspect_dapi(path: ArtifactFile) -> DapiGrid:
    """Resolve the grid without applying image-only channel requirements."""
    with reading(_DAPI_CONTEXT, path):
        level, shape = _inspect(path)
        scale = pixel_scale(level.metadata)
    return DapiGrid(level, shape, scale)


def read_image(dapi: DapiGrid, *, frame: str, options: RasterOptions) -> DataArray | DataTree:
    """Build the CYX graph only when emitting the image."""
    chunks = options.image_chunks()
    with reading(_DAPI_CONTEXT, dapi.level.path):
        raster = read_tiff(dapi.level, identity=_DAPI_CONTEXT, row_target=dapi.level.storage.row_target(chunks))
        # Only C can name scientific channels. Never reinterpret RGB samples.
        try:
            image = normalize_raster_axes(raster.data, raster.axes, target_axes=_IMAGE_AXES, add_missing=("c",))
        except ValueError as error:
            message = f"Expected a YX or CYX DAPI image. Found {error!s}."
            raise ReaderFormatError(message) from error
        names = ome_channel_names(dapi.level.metadata, series=0, count=int(image.shape[0]), samples=False)
    scale_factors = options.image_scale_factors(image, element="the seqFISH DAPI image")
    return Image2DModel.parse(
        image,
        dims=_IMAGE_AXES,
        c_coords=names,
        rgb=False,
        scale_factors=scale_factors,
        chunks=chunks,
        transformations={frame: raster_transform(dapi.scale)},
    )


def inspect_labels(path: ArtifactFile, reference: DapiGrid) -> TiffLevelSelection:
    """Require integer labels, matching spatial extent and compatible declared spacing.

    Use DAPI as the reference for extent and spacing. A segmentation
    may omit either physical pixel size, but any value it declares must
    agree with DAPI. Read only TIFF metadata at this stage.
    """
    with reading(_SEGMENTATION_CONTEXT, path):
        selection, shape = _inspect(path)
        if shape != reference.shape:
            message = (
                f"Expected the same full-resolution pixel extent for segmentation and DAPI. "
                f"Found segmentation YX shape {shape} and DAPI shape {reference.shape}."
            )
            raise ReaderFormatError(message)
        if selection.storage.dtype.kind not in {"i", "u"}:
            message = (
                f"Expected integer label pixels with zero reserved for background. Found {selection.storage.dtype}."
            )
            raise ReaderFormatError(message)
        require_matching_pixel_sizes(
            ome_pixel_sizes_um(selection.metadata, series=0, axes=("y", "x")),
            [float(size) for size in reference.scale.to_scale_vector(("y", "x"))],
            axes="yx",
        )
    return selection


def read_labels(
    selection: TiffLevelSelection, *, scale: Scale, frame: str, options: RasterOptions, max_instance_id: int
) -> DataArray | DataTree:
    """Check original IDs against the mask dtype before building the calibrated YX graph."""
    chunks = options.label_chunks()
    with reading(_SEGMENTATION_CONTEXT, selection.path):
        if max_instance_id > np.iinfo(selection.storage.dtype.name).max:
            message = f"Found cell ID {max_instance_id} exceeding the label dtype {selection.storage.dtype}."
            raise ReaderFormatError(message)
        raster = read_tiff(selection, identity=_SEGMENTATION_CONTEXT, row_target=selection.storage.row_target(chunks))
        labels = normalize_yx_plane(raster)
    scale_factors = options.label_scale_factors(labels, element="the seqFISH segmentation")
    return Labels2DModel.parse(
        labels,
        dims=_LABEL_AXES,
        scale_factors=scale_factors,
        chunks=chunks,
        transformations={frame: raster_transform(scale)},
    )
