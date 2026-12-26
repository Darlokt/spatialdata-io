"""Build lazy post-run images and publish import metadata for Atera and Xenium.

Explorer registrations use the full-resolution pixel grid, so read level
zero of the first TIFF series. Preserve the native samples and attach the
supplied transformations. Shared TIFF handling interprets the channel
metadata and reads pixels on demand. Publish registration with each
image and any recovered native pitch once on the dataset.

References
----------
- `Image Alignment in 10x Explorer
  <https://www.10xgenomics.com/support/software/tenx-explorer/latest/tutorials/image-alignment>`_
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, cast

from spatialdata.models import Image2DModel

from spatialdata_io.readers._explorer.alignment import image_registration
from spatialdata_io.readers._utils.errors import reading
from spatialdata_io.readers._utils.image.cyx import normalize_cyx_image
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level

if TYPE_CHECKING:
    from spatialdata.transformations import BaseTransformation
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._explorer.alignment import AlignedImage, ImageRegistration
    from spatialdata_io.readers._explorer.transforms import RecoveredPitch
    from spatialdata_io.readers._utils.errors import SourceIdentity
    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.metadata.json import JsonValue
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_AXES = ("c", "y", "x")


def read_post_run_image(
    image: ArtifactFile,
    *,
    transformations: dict[str, BaseTransformation],
    data_axes: str | None,
    raster: RasterOptions,
    context: SourceIdentity,
) -> DataArray | DataTree:
    """Return a lazy CYX image or pyramid in the supplied destination frames.

    Use TIFF axes unless the reader supplies a validated ``data_axes`` override.
    An incompatible override or pyramid request raises ``ValueError``. Invalid
    source metadata raises ``ReaderFormatError``.
    """
    with reading(context, image):
        metadata = inspect_tiff(image)
    with reading(context, metadata.path):
        lazy = read_tiff(select_level(metadata, 0, 0), identity=context)
    with reading(context, lazy.path):
        data, channels = normalize_cyx_image(lazy, data_axes)
    scale_factors = raster.image_scale_factors(data, element=f"the post-{context.reader.capitalize()} image")

    return Image2DModel.parse(
        data,
        dims=_AXES,
        c_coords=channels,
        rgb=False,
        scale_factors=scale_factors,
        chunks=raster.image_chunks(),
        transformations=transformations,
    )


def _image_metadata(value: ImageRegistration | RecoveredPitch) -> dict[str, JsonValue]:
    """Publish a completed registration or recovered pitch as JSON."""
    # Both TypedDicts contain only JSON scalars. Mutable dictionaries are
    # invariant, so widen the records only at publication without copying.
    return cast("dict[str, JsonValue]", value)


def add_post_run_images(
    images: dict[str, DataArray | DataTree],
    sources: tuple[AlignedImage, ...],
    *,
    pixel_size: float | None,
    raster: RasterOptions,
    context: SourceIdentity,
) -> dict[str, JsonValue]:
    """Add selected stains to the reader's images and return their registration records.

    Both the transform and the record use the native morphology grid,
    independent of the selected output level.
    """
    elements: dict[str, JsonValue] = {}
    for image in sources:
        name = image.name
        identity = replace(context, artifact=f"post-{context.reader.capitalize()} {image.kind.upper()} image")
        transformations, facts = image_registration(
            image.alignment, pixel_frame=f"{name}_pixels", pixel_size=pixel_size, context=identity
        )
        images[name] = read_post_run_image(
            image.file, transformations=transformations, data_axes=None, raster=raster, context=identity
        )
        elements[name] = {"registration": _image_metadata(facts)}
    return elements


def publish_metadata(
    metadata: dict[str, JsonValue],
    *,
    source: dict[str, JsonValue],
    recovered: RecoveredPitch | None,
    elements: dict[str, JsonValue],
) -> None:
    """Attach selected declarations, recovered calibration and element records to the import record."""
    dataset: dict[str, JsonValue] = {}
    if source:
        dataset["source"] = source
    if recovered is not None:
        dataset["pixel_calibration"] = _image_metadata(recovered)
    if dataset:
        metadata["dataset"] = dataset
    if elements:
        metadata["elements"] = elements
