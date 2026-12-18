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

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers._utils.image.axes import normalize_raster_axes
from spatialdata_io.readers._utils.image.ome import ome_channel_names, ome_pixel_sizes_um, require_matching_pixel_sizes
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level
from spatialdata_io.readers.seqfish._transforms import pixel_scale, raster_transform

if TYPE_CHECKING:
    from dask.array import Array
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
    metadata = inspect_tiff(path, include_pages=True)
    level = select_level(metadata, None, 0)
    axes = level.storage.axes
    if axes.count("Y") != 1 or axes.count("X") != 1:
        message = f"Expected one Y and one X axis. Found axes {axes}."
        raise ReaderFormatError(message)
    sizes = dict(zip(axes, level.storage.shape, strict=True))
    # IFD numbers are independent of OME series. Check every possible base plane.
    orientations = []
    for page in metadata.pages or ():
        dims = dict(zip(page.axes, page.shape, strict=True))
        if page.dtype == level.storage.dtype and all(dims.get(a) == sizes[a] for a in ("Y", "X")):
            orientations.append(page.orientation)
    if not orientations or any(value not in (1, None) for value in orientations):
        message = (
            f"Expected identifiable top-left base planes (absent tag or 1). "
            f"Found TIFF orientation tag 274 values {orientations!r}."
        )
        raise ReaderFormatError(message)
    return level, (sizes["Y"], sizes["X"])


def _array(selection: TiffLevelSelection, target_axes: tuple[str, ...], context: SourceIdentity) -> Array:
    """Normalize full-resolution named axes without reading pixels."""
    raster = read_tiff(selection, identity=context)
    try:
        return normalize_raster_axes(
            raster.data,
            raster.axes,
            target_axes=target_axes,
            add_missing=("c",) if target_axes == _IMAGE_AXES else (),
        )
    except ValueError as error:
        message = f"Expected 2D spatial axes {target_axes} with only singleton additional axes. Found {error!s}."
        failure = ReaderFormatError(message)
        add_source_note(failure, context, selection.path)
        raise failure from error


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
    image = _array(dapi.level, _IMAGE_AXES, _DAPI_CONTEXT)
    with reading(_DAPI_CONTEXT, dapi.level.metadata.path):
        names = ome_channel_names(
            dapi.level.metadata,
            series=0,
            count=int(image.shape[0]),
            samples=False,
        )
    scale_factors = options.image_scale_factors(image, element="the seqFISH DAPI image")
    return Image2DModel.parse(
        image,
        dims=_IMAGE_AXES,
        c_coords=names,
        rgb=False,
        scale_factors=scale_factors,
        chunks=options.image_chunks(),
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
    metadata = selection.metadata
    if shape != reference.shape:
        message = (
            f"Expected the same full-resolution pixel extent for segmentation and DAPI. "
            f"Found segmentation YX shape {shape} and DAPI shape {reference.shape}."
        )
        failure = ReaderFormatError(message)
        add_source_note(failure, _SEGMENTATION_CONTEXT, path)
        raise failure
    if selection.storage.dtype.kind not in {"i", "u"}:
        message = f"Expected integer label pixels with zero reserved for background. Found {selection.storage.dtype!s}."
        failure = ReaderFormatError(message)
        add_source_note(failure, _SEGMENTATION_CONTEXT, path)
        raise failure

    with reading(_SEGMENTATION_CONTEXT, metadata.path):
        require_matching_pixel_sizes(
            ome_pixel_sizes_um(metadata, series=0, axes=("y", "x")),
            [float(size) for size in reference.scale.to_scale_vector(("y", "x"))],
            axes="yx",
        )
    return selection


def read_labels(
    selection: TiffLevelSelection, *, scale: Scale, frame: str, options: RasterOptions, max_instance_id: int
) -> DataArray | DataTree:
    """Check original IDs against the mask dtype before building the calibrated YX graph."""
    if max_instance_id > np.iinfo(selection.storage.dtype.name).max:
        message = f"Expected IDs representable by {selection.storage.dtype}. Found cell IDs exceeding the label dtype."
        failure = ReaderFormatError(message)
        add_source_note(failure, _SEGMENTATION_CONTEXT, selection.path)
        raise failure

    labels = _array(selection, _LABEL_AXES, _SEGMENTATION_CONTEXT)
    scale_factors = options.label_scale_factors(labels, element="the seqFISH segmentation")
    return Labels2DModel.parse(
        labels,
        dims=_LABEL_AXES,
        scale_factors=scale_factors,
        chunks=options.label_chunks(),
        transformations={frame: raster_transform(scale)},
    )
