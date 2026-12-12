"""Lazy CosMx FOV composite images and cell labels with their source pixels unchanged.

Rasters are read through the shared boundary by suffix: ``.jpg``/``.jpeg``
(whole-frame JPEG), ``.png`` (whole-frame PNG) and ``.tif``/``.tiff`` with exactly
one series, at full resolution::

    CellComposite/<prefix>_F<fov>.<jpg|jpeg|png|tif|tiff>   (c, y, x) image
    CellLabels/<prefix>_F<fov>.<tif|tiff>                  (y, x) integer labels

Interleaved samples (TIFF ``S``, PNG and JPEG components) become the image
channels, and a single-channel image gets a length-one ``c`` axis; any other
extra axis must be a singleton. Channels are ``r, g, b(, a)`` only when the
file declares RGB(A) samples (TIFF ``PhotometricInterpretation`` RGB or
JPEG-compressed YCbCr, PNG colour types 2, 3 and 6, three-component JPEG);
otherwise use declared OME channel names or IDs, then positional indices.

Pixels are never flipped: the reflection between raster rows and CosMx local
coordinates is part of each element's transformations (see ``_transforms``).
Labels must have the image's ``(y, x)`` grid when both exist.

References
----------
https://www.brukerspatialbiology.com/wp-content/uploads/2023/09/SMI-ReadMe-BETA_humanBrainRelease.html
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
from spatialdata.models import Image2DModel, Labels2DModel
from spatialdata.transformations import Scale
from spatialdata.transformations import Sequence as TransformSequence

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.image.axes import normalize_raster_axes
from spatialdata_io.readers._utils.image.cyx import normalize_cyx_image
from spatialdata_io.readers._utils.image.jpeg import read_jpeg
from spatialdata_io.readers._utils.image.png import read_png
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level
from spatialdata_io.readers.cosmx._layout import IMAGES
from spatialdata_io.readers.cosmx._schemas import CELL_ID, LABELS, validate_label_ids
from spatialdata_io.readers.cosmx._transforms import fov_frame, global_frame, raster_to_local

if TYPE_CHECKING:
    from collections.abc import Mapping

    from spatialdata.transformations import BaseTransformation
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.image.raster import LazyRaster
    from spatialdata_io.readers._utils.image.tiff.selection import TiffRaster
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.cosmx._layout import CellLabels, CosmxLayout, FovFile, RasterEncoding
    from spatialdata_io.readers.cosmx._tables import CellMetadata
    from spatialdata_io.readers.cosmx._transforms import Placement

_IMAGE_AXES = ("c", "y", "x")
_LABEL_AXES = ("y", "x")
_IMAGE_CONTEXT = ReaderErrorContext("cosmx", IMAGES)
_LABEL_CONTEXT = ReaderErrorContext("cosmx", LABELS)
_PLACEMENT_CONTEXT = ReaderErrorContext("cosmx", "FOV raster placement")


def _source(path: ArtifactFile, encoding: RasterEncoding, context: ReaderErrorContext) -> LazyRaster | TiffRaster:
    """Read one full-resolution raster through the shared suffix-specific boundary."""
    if encoding == "jpeg":
        return read_jpeg(path, context=context)
    if encoding == "png":
        return read_png(path, context=context)
    metadata = inspect_tiff(path, context=context)
    return read_tiff(select_level(metadata, None, 0, context=context), context=context)


def _frames(
    fov: int, height: int, placement: Placement, pixel_size_um: float | None, path: ArtifactFile
) -> dict[str, BaseTransformation]:
    """Map pixel centres to the FOV's local frame, then to the global frame."""
    local = raster_to_local(height)
    steps: list[BaseTransformation] = [local, placement.local_to_global()]
    if pixel_size_um is not None:
        steps.append(Scale([pixel_size_um, pixel_size_um], axes=("x", "y")))
    global_ = TransformSequence(steps)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        matrix = global_.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y"))
    if not np.isfinite(matrix).all():
        raise ReaderFormatError(
            context=_PLACEMENT_CONTEXT,
            path=path,
            found=f"FOV {fov} nonfinite global raster affine",
            expected="a finite affine after pixel-centre placement and calibration",
        )
    return {fov_frame(fov): local, global_frame(pixel_size_um): global_}


def read_image(
    item: FovFile,
    *,
    placement: Placement,
    options: RasterOptions,
    pixel_size_um: float | None = None,
) -> tuple[DataArray | DataTree, tuple[int, int]]:
    """Return a lazy CYX FOV image and its trusted YX grid."""
    raster = _source(item.path, item.encoding, _IMAGE_CONTEXT)
    image, channels = normalize_cyx_image(raster, None, context=_IMAGE_CONTEXT)
    scale_factors = options.image_scale_factors(image, element="a CosMx FOV raster")
    # Raster inspection provides finite integer dimensions; Dask also permits NaN dimensions.
    grid = cast("tuple[int, int]", image.shape[-2:])
    element = Image2DModel.parse(
        image,
        dims=_IMAGE_AXES,
        c_coords=channels,
        rgb=False,
        scale_factors=scale_factors,
        chunks=options.image_chunks(),
        transformations=_frames(item.fov, grid[0], placement, pixel_size_um, item.path),
    )
    return element, grid


def read_labels(
    item: FovFile,
    *,
    grid: tuple[int, int] | None,
    placement: Placement,
    options: RasterOptions,
    pixel_size_um: float | None = None,
) -> tuple[DataArray | DataTree, np.dtype[np.generic]]:
    """Return lazy integer YX labels and their dtype, matching any selected image grid."""
    path = item.path
    raster = _source(path, item.encoding, _LABEL_CONTEXT)
    try:
        labels = normalize_raster_axes(raster.data, raster.axes, target_axes=_LABEL_AXES)
    except ValueError as error:
        raise ReaderFormatError(
            context=_LABEL_CONTEXT,
            path=path,
            found=str(error),
            expected="spatial axes ('y', 'x') with only singleton additional axes",
        ) from error

    if grid is not None and labels.shape != grid:
        raise ReaderFormatError(
            context=_LABEL_CONTEXT, path=path, found=f"YX shape {labels.shape}", expected=f"the FOV image grid {grid}"
        )
    if labels.dtype.kind not in {"i", "u"}:
        raise ReaderFormatError(
            context=_LABEL_CONTEXT, path=path, found=str(labels.dtype), expected="integer labels with background zero"
        )

    scale_factors = options.label_scale_factors(labels, element="a CosMx FOV mask")

    element = Labels2DModel.parse(
        labels,
        dims=_LABEL_AXES,
        scale_factors=scale_factors,
        chunks=options.label_chunks(),
        transformations=_frames(item.fov, int(labels.shape[0]), placement, pixel_size_um, path),
    )
    return element, labels.dtype


def build_rasters(
    layout: CosmxLayout,
    metadata: CellMetadata,
    placements: Mapping[int, Placement],
    *,
    options: RasterOptions,
    pixel_size_um: float | None,
) -> tuple[dict[str, DataArray | DataTree], dict[str, DataArray | DataTree]]:
    """Check all metadata cell IDs against their mask dtype, including on label-only reads.

    Only fields with both products need a grid comparison. An image or
    mask on its own still needs a validated placement. Reading headers
    suffices for the grid and ID checks, so pixels stay lazy.
    """
    images: dict[str, DataArray | DataTree] = {}
    grids: dict[int, tuple[int, int]] = {}
    for item in layout.images:
        images[item.key], grids[item.fov] = read_image(
            item,
            placement=placements[item.fov],
            options=options,
            pixel_size_um=pixel_size_um,
        )

    labels: dict[str, DataArray | DataTree] = {}
    for item in () if layout.labels is None else layout.labels.files:
        labels[item.key], dtype = read_labels(
            item,
            grid=grids.get(item.fov),
            placement=placements[item.fov],
            options=options,
            pixel_size_um=pixel_size_um,
        )
        # The inspected dtype bounds the IDs without reading label pixels.
        if (rows := metadata.fov_rows.get(item.fov)) is not None:
            validate_label_ids(pd.Index(metadata.obs[CELL_ID].array[rows]), dtype, item.path)

    return images, labels


def label_regions(metadata: CellMetadata, labels: CellLabels) -> tuple[str, ...]:
    """Require a label raster for every FOV with cells, before counts or rasters are read."""
    targets = {item.fov: item.key for item in labels.files}
    missing = sorted(metadata.fov_rows.keys() - targets.keys())
    if missing:
        raise ReaderFormatError(
            context=ReaderErrorContext("cosmx", LABELS),
            path=labels.directory,
            found=f"no labels for FOVs {missing}",
            expected="labels for every FOV with cells",
        )
    return tuple(targets[fov] for fov in metadata.fov_rows)
