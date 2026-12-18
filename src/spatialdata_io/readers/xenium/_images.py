"""Register Xenium morphology and post-run images without reading pixels.

Resolve the morphology pitch once for images and boundary vertices.
Return the effective pitch and any recovered calibration or post-run
registration metadata alongside the lazy images.

Notes
-----
XOA 1.x writes single-file ``morphology_focus.ome.tif`` and
``morphology_mip.ome.tif``. XOA 2.0+ writes one OME-TIFF per channel in
``morphology_focus/`` (``morphology_focus_NNNN`` or, from 4.0,
``chNNNN_<marker>``); every file lists the complete UUID-linked set, whose
channel order is the OME channel order. File names are not channel labels.
Protein channels carry a documented +100 intensity offset in their metadata;
pixels are returned as recorded.

Morphology images and segmentation masks must share a pixel grid. Optional
post-run H&E and IF images have independent grids. Their alignment maps them
into the morphology frame when a registration is available. The shared
TIFF reader owns file handles during inspection and lazy pixel reads.

References
----------
- `10x Genomics, Understanding Xenium outputs
  <https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/xoa-output-understanding-outputs>`_
- `10x Genomics, Gene and protein assay outputs
  <https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/protein-data>`_
- `10x Genomics, Image alignment in Xenium Explorer
  <https://www.10xgenomics.com/support/software/xenium-explorer/latest/tutorials/xe-image-alignment>`_
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from ome_types.model import UnitsLength
from spatialdata.models import Image2DModel
from spatialdata.transformations import Scale
from xarray import DataTree

from spatialdata_io.readers._explorer.alignment import image_metadata, image_registration
from spatialdata_io.readers._explorer.images import read_post_run_image
from spatialdata_io.readers._explorer.transforms import ome_pitch, recover_pitch
from spatialdata_io.readers._utils.errors import ReaderFormatError, add_source_note, reading
from spatialdata_io.readers._utils.image.axes import normalize_raster_axes
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level

if TYPE_CHECKING:
    from xarray import DataArray

    from spatialdata_io.readers._explorer.alignment import ImageRegistration
    from spatialdata_io.readers._utils.errors import SourceIdentity
    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.metadata.json import JsonValue
    from spatialdata_io.readers.xenium._layout import MorphologyImage, XeniumLayout

# Pixel sizes are decimal text in both experiment.xenium and the OME metadata.
_PIXEL_SIZE_RTOL = 1e-9


def read_morphology(
    image: MorphologyImage, *, pixel_size: float | None, raster: RasterOptions, context: SourceIdentity
) -> tuple[DataArray | DataTree, float]:
    """Return one lazy CYX morphology image and its full-resolution pitch in micrometres.

    Raises
    ------
    ReaderFormatError
        If the file has not exactly one OME image series, has unnamed or repeated
        channels, a calibration other than ``pixel_size``, a linked file set
        different from the OME-TIFF files beside it, or declared axes other than
        channels, Y and X (and singleton axes).
    ValueError
        If ``raster`` requests more downsampling than the image extent allows.
    """
    with reading(context, image.entry):
        metadata = inspect_tiff(image.entry)

    with reading(context, metadata.path):
        selection = select_level(metadata, None, 0)
    # Inspection pairs every series with one OME image, so only OME's absence remains.
    if metadata.ome is None:
        message = "Expected one OME image series. Found a TIFF without OME metadata."
        failure = ReaderFormatError(message)
        add_source_note(failure, context, image.entry)
        raise failure
    pixels = metadata.ome.images[selection.series].pixels

    names = [channel.name for channel in pixels.channels]
    if any(not name for name in names) or len(set(names)) != len(names):
        message = f"Expected unique nonempty OME channel names. Found channel names {names!r}."
        failure = ReaderFormatError(message)
        add_source_note(failure, context, image.entry)
        raise failure

    if pixel_size is None:
        with reading(context, image.entry):
            pixel_size = ome_pitch(pixels.physical_size_x, pixels.physical_size_y)

    for size, unit in (
        (pixels.physical_size_x, pixels.physical_size_x_unit),
        (pixels.physical_size_y, pixels.physical_size_y_unit),
    ):
        if (
            size is None
            or unit != UnitsLength.MICROMETER
            or not math.isclose(size, pixel_size, rel_tol=_PIXEL_SIZE_RTOL)
        ):
            message = f"Expected {pixel_size} µm from experiment.xenium. Found physical pixel size {size} {unit}."
            failure = ReaderFormatError(message)
            add_source_note(failure, context, image.entry)
            raise failure

    # A block without a file reference lives in the entry file itself. Names are
    # compared, not resolved paths, so symlinked files keep their bundle names.
    linked = {
        image.name if block.uuid is None or block.uuid.file_name is None else block.uuid.file_name
        for block in pixels.tiff_data_blocks
    }
    if linked != image.members:
        message = (
            f"Expected exactly the OME-TIFF files {sorted(image.members)}. Found OME-linked files {sorted(linked)}."
        )
        failure = ReaderFormatError(message)
        add_source_note(failure, context, image.entry)
        raise failure

    lazy = read_tiff(selection, identity=context)
    try:
        data = normalize_raster_axes(lazy.data, lazy.axes, target_axes=("c", "y", "x"), add_missing=("c",))
    except ValueError as cause:
        message = f"Expected channel, Y and X axes with only singleton other axes. Found {cause!s}."
        failure = ReaderFormatError(message)
        add_source_note(failure, context, image.entry)
        raise failure from cause
    if data.shape[0] != len(names):
        message = f"Expected one OME name per channel. Found {data.shape[0]} channels for {len(names)} names."
        failure = ReaderFormatError(message)
        add_source_note(failure, context, image.entry)
        raise failure

    scale_factors = raster.image_scale_factors(data, element="the morphology image")
    model = Image2DModel.parse(
        data,
        dims=("c", "y", "x"),
        c_coords=[str(name) for name in names],
        rgb=False,
        scale_factors=scale_factors,
        chunks=raster.image_chunks(),
        transformations={"global": Scale([pixel_size, pixel_size], axes=("y", "x"))},
    )
    return model, pixel_size


def build_images(
    layout: XeniumLayout,
    raster: RasterOptions,
    labels: dict[str, DataArray | DataTree],
    mask_spacing: tuple[float, float] | None,
) -> tuple[dict[str, DataArray | DataTree], float | None, dict[str, JsonValue]]:
    """Return images, the effective pitch for boundaries and the registration and calibration metadata."""
    pixel_size = layout.experiment.pixel_size
    records: dict[str, ImageRegistration] = {}
    images: dict[str, DataArray | DataTree] = {}

    pitches = []

    for name, image, artifact in (
        ("morphology_focus", layout.focus, "morphology focus image"),
        ("morphology_mip", layout.mip, "maximum-intensity projection"),
    ):
        if image is not None:
            context = layout.experiment.context(artifact)
            images[name], pitch = read_morphology(image, pixel_size=pixel_size, raster=raster, context=context)
            pitches.append(pitch)

    with reading(layout.experiment.context("pixel grid")):
        check_grid(labels | images)

    # A cell index may have been opened only to check transcript assignments.
    # Those coordinates are already physical and need no mask calibration.
    attrs: dict[str, JsonValue] = {}
    needs_pitch = (
        labels
        or pitches
        or layout.cell_boundaries
        or layout.nucleus_boundaries
        or any(item.alignment is not None for item in layout.aligned)
    )
    if pixel_size is None and needs_pitch:
        recovered = recover_pitch(
            pitches, mask_spacing, context=layout.experiment.context("pixel grid"), path=layout.root.path
        )
        if recovered:
            pixel_size = recovered["pixel_size_um"]
            attrs["pixel_calibration"] = image_metadata(recovered)

    # Post-run images may have an independent pixel frame when no registration was supplied.
    for image in layout.aligned:
        context = layout.experiment.context(f"post-Xenium {image.kind.upper()} image")
        transformations, records[image.name] = image_registration(
            image.alignment, pixel_frame=f"{image.name}_pixels", pixel_size=pixel_size, context=context
        )
        images[image.name] = read_post_run_image(
            image.file, transformations=transformations, data_axes=None, raster=raster, context=context
        )
    if records:
        attrs["image_registration"] = image_metadata(records)
    return images, pixel_size, attrs


def _scale0_shape(element: DataArray | DataTree) -> tuple[int, ...]:
    """Get the full-resolution raster shape without decoding any pixels."""
    if isinstance(element, DataTree):
        return tuple(next(iter(element["scale0"].data_vars.values())).shape)
    return tuple(element.shape)


def check_grid(rasters: dict[str, DataArray | DataTree]) -> None:
    """Require all selected masks and morphology images to share the same full-resolution YX shape."""
    grids = {name: _scale0_shape(element)[-2:] for name, element in rasters.items()}
    if len(set(grids.values())) > 1:
        message = f"Expected masks and morphology images on one pixel grid. Found grids {grids}."
        raise ReaderFormatError(message)
