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

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers._utils.image.axes import normalize_yx_plane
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
_IMAGE_CONTEXT = SourceIdentity("cosmx", IMAGES)
_LABEL_CONTEXT = SourceIdentity("cosmx", LABELS)
_PLACEMENT_CONTEXT = SourceIdentity("cosmx", "FOV raster placement")


def _source(path: ArtifactFile, encoding: RasterEncoding, context: SourceIdentity) -> LazyRaster | TiffRaster:
    """Read one full-resolution raster through the shared suffix-specific boundary."""
    if encoding == "jpeg":
        return read_jpeg(path, identity=context)
    if encoding == "png":
        return read_png(path, identity=context)
    with reading(context, path):
        metadata = inspect_tiff(path)
    with reading(context, metadata.path):
        return read_tiff(select_level(metadata, None, 0), identity=context)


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
        message = (
            f"Expected a finite affine after pixel-centre placement and calibration. "
            f"Found FOV {fov} nonfinite global raster affine."
        )
        failure = ReaderFormatError(message)
        add_source_note(failure, _PLACEMENT_CONTEXT, path)
        raise failure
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
    with reading(_IMAGE_CONTEXT, raster.path):
        image, channels = normalize_cyx_image(raster, None)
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
    with reading(_LABEL_CONTEXT, raster.path):
        labels = normalize_yx_plane(raster)

    if grid is not None and labels.shape != grid:
        message = f"Expected the FOV image grid {grid}. Found YX shape {labels.shape}."
        failure = ReaderFormatError(message)
        add_source_note(failure, _LABEL_CONTEXT, path)
        raise failure
    if labels.dtype.kind not in {"i", "u"}:
        message = f"Expected integer labels with background zero. Found {labels.dtype!s}."
        failure = ReaderFormatError(message)
        add_source_note(failure, _LABEL_CONTEXT, path)
        raise failure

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
            with reading(SourceIdentity("cosmx", "cell labels"), item.path):
                validate_label_ids(pd.Index(metadata.obs[CELL_ID].array[rows]), dtype)

    return images, labels


def label_regions(metadata: CellMetadata, labels: CellLabels) -> tuple[str, ...]:
    """Require a label raster for every FOV with cells, before counts or rasters are read."""
    targets = {item.fov: item.key for item in labels.files}
    missing = sorted(metadata.fov_rows.keys() - targets.keys())
    if missing:
        message = f"Expected labels for every FOV with cells. Found no labels for FOVs {missing}."
        failure = ReaderFormatError(message)
        add_source_note(failure, SourceIdentity("cosmx", LABELS), labels.directory)
        raise failure
    return tuple(targets[fov] for fov in metadata.fov_rows)
