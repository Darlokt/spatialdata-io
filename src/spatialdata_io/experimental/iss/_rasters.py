"""Interpret the selected ISS intensity and segmentation planes on one 2D grid.

ISS requires top-left storage and lossless mask compression. The reader
checks the native YX extent before assigning one transform to the lazy CYX
image and integer YX labels. Registration and the common origin are caller
assertions. A complete OME XY pair from the image or mask calibrates both.
Partial declarations must agree where they overlap but cannot be combined.

References
----------
OME Pixels, https://www.openmicroscopy.org/Schemas/OME/2016-06
TIFF 6.0, https://www.itu.int/itudoc/itu-t/com16/tiff-fx/docs/tiff6.pdf
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from spatialdata.models import Image2DModel, Labels2DModel
from spatialdata.transformations import Identity, Scale

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading, warn_user
from spatialdata_io.readers._utils.image.axes import normalize_yx_plane
from spatialdata_io.readers._utils.image.cyx import normalize_cyx_image
from spatialdata_io.readers._utils.image.ome import ome_pixel_sizes_um, require_matching_pixel_sizes
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level

if TYPE_CHECKING:
    import dask.array as da
    import numpy as np
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.image.tiff.selection import TiffLevelSelection
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_IMAGE = SourceIdentity("iss", "fullres_image")
_LABELS = SourceIdentity("iss", "cell_labels")
# None, LZW, Adobe Deflate, Deflate, PackBits, LZMA and Zstandard.
_MASK_CODECS = (1, 5, 8, 32946, 32773, 34925, 50000)


@dataclass(frozen=True, slots=True)
class Segmentation:
    """Keep the native dtype available even when the model is a pyramid."""

    model: DataArray | DataTree
    dtype: np.dtype[np.integer]


def _base(path: ArtifactFile) -> TiffLevelSelection:
    """Check the orientation of every contributing plane at level zero of the only TIFF series."""
    metadata = inspect_tiff(path, include_base_planes=True)
    selection = select_level(metadata, None, 0)
    for plane in selection.storage.planes:
        if plane.orientation not in (None, 1):
            location = "" if plane.path == path else f"{plane.path} "
            message = (
                f"Expected top-left (1) or absent Orientation. "
                f"Found {location}IFD {plane.index} Orientation={plane.orientation}."
            )
            raise ReaderFormatError(message)
    return selection


def _mask(selection: TiffLevelSelection, raster: RasterOptions) -> da.Array:
    """Require one integer YX plane while retaining singleton spatial axes."""
    for plane in selection.storage.planes:
        if plane.compression not in _MASK_CODECS:
            location = "" if plane.path == selection.path else f"{plane.path} "
            message = (
                f"Expected a lossless mask compression in {_MASK_CODECS}. "
                f"Found {location}IFD {plane.index} Compression={plane.compression}."
            )
            failure = ReaderFormatError(message)
            add_source_note(failure, _LABELS, selection.path)
            raise failure

    source = read_tiff(selection, identity=_LABELS, row_target=selection.storage.row_target(raster.label_chunks()))
    with reading(_LABELS, source.path):
        labels = normalize_yx_plane(source)
    if labels.dtype.kind not in {"i", "u"}:
        message = f"Expected integer label pixels with zero reserved for background. Found dtype {labels.dtype}."
        failure = ReaderFormatError(message)
        add_source_note(failure, _LABELS, selection.path)
        raise failure
    return labels


def _grid(
    image: TiffLevelSelection | None, mask: TiffLevelSelection | None, data_axes: str | None
) -> tuple[str, Identity | Scale]:
    """Choose one complete OME XY calibration for the common native grid.

    Prefer a complete image declaration, checking mask sizes wherever they
    overlap. Moving a spatial axis invalidates calibration for an image
    alone and violates the registration assumption for paired rasters.
    """
    sizes: tuple[float | None, ...] = (None, None)
    if image is not None:
        with reading(_IMAGE, image.metadata.path):
            sizes = ome_pixel_sizes_um(image.metadata, series=0, axes=("x", "y"))
        if data_axes is not None and any(
            (declared.lower() in "xy" or given in "xy") and declared.lower() != given
            for declared, given in zip(image.storage.axes, data_axes, strict=True)
        ):
            if mask is not None:
                message = f"data_axes cannot move X or Y of {image.path} when paired with cell_labels."
                raise ValueError(message)
            return "image_pixels", Identity()

    if mask is not None:
        with reading(_LABELS, mask.metadata.path):
            spacing = ome_pixel_sizes_um(mask.metadata, series=0, axes=("x", "y"))
        with reading(_LABELS, mask.path):
            require_matching_pixel_sizes(
                spacing,
                sizes,
                axes="xy",
            )
        if None in sizes:
            sizes = spacing

    x, y = sizes
    if x is None or y is None:
        return "image_pixels", Identity()
    return "global", Scale([x, y], axes=("x", "y"))


def read_rasters(
    image_file: ArtifactFile | None, labels_file: ArtifactFile | None, *, data_axes: str | None, raster: RasterOptions
) -> tuple[DataArray | DataTree | None, Segmentation | None]:
    """Return selected lazy models and the native segmentation dtype.

    Paired rasters require the same YX extent. The label dtype determines
    which pyramid levels are safe for both models and bounds the IDs that
    a linked table can represent.
    """
    with reading(_LABELS, labels_file):
        mask = _base(labels_file) if labels_file is not None else None
    labels = _mask(mask, raster) if mask is not None else None

    with reading(_IMAGE, image_file):
        image = _base(image_file) if image_file is not None else None
    pixels = channels = None
    if image is not None:
        source = read_tiff(
            image, identity=_IMAGE, row_target=image.storage.row_target(raster.image_chunks(), data_axes)
        )
        with reading(_IMAGE, source.path):
            pixels, channels = normalize_cyx_image(source, data_axes)
        if labels is not None and pixels.shape[-2:] != labels.shape:
            message = (
                f"Expected the same full-resolution pixel extent. "
                f"Found image YX shape {pixels.shape[-2:]} and labels {labels_file} shape {labels.shape}."
            )
            failure = ReaderFormatError(message)
            add_source_note(failure, _IMAGE, image.path)
            raise failure

    frame, transform = _grid(image, mask, data_axes)
    if frame == "image_pixels" and (image is not None or mask is not None):
        warn_user(
            "iss: no complete OME XY calibration on the selected axes. Keeping rasters in image_pixels "
            "without a global micrometre transform."
        )
    segmentation = None
    factors = None
    if labels is not None:
        factors = raster.label_scale_factors(labels, element=f"ISS labels {labels_file}")
        model = Labels2DModel.parse(
            labels,
            dims=("y", "x"),
            chunks=raster.label_chunks(),
            scale_factors=factors,
            transformations={frame: transform},
        )
        segmentation = Segmentation(model, labels.dtype)

    if pixels is None:
        return None, segmentation
    if labels is None:
        factors = raster.image_scale_factors(pixels, element=f"ISS image {image_file}")
    intensity = Image2DModel.parse(
        pixels,
        dims=("c", "y", "x"),
        c_coords=channels,
        rgb=False,
        chunks=raster.image_chunks(),
        scale_factors=factors,
        transformations={frame: transform},
    )
    return intensity, segmentation
