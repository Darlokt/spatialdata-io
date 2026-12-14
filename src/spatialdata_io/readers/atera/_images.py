"""Read one stored level of each selected Atera morphology image lazily.

The 2D focus series can link channel peers such as
``morphology_2d/ch0000_dapi.ome.tif`` and ``ch0001_18s.ome.tif``. The separate
volume can start at ``morphology_3d/ch0000_dapi_3d.ome.tif``. OME channel
records and plane mappings determine names and order. The reader returns
uint16 CYX or CZYX, with every declared channel. Native volume levels retain
all Z planes.

OME and manifest metadata calibrate the base grid. At each coarser native
level the stored dimensions must identify one common integer XY reduction,
allowing floor rounding at odd edges. The focus image uses global ROI
micrometres. The volume uses ``morphology_3d_um`` because its Z spacing is
known and its first-plane offset relative to transcript Z is undetermined.
Compare a selected mask to the full-resolution focus YX dimensions even for a
coarse focus selection. Shared TIFF tasks own the files they reopen. Generated
pyramid levels start from the selected native grid.

Post-run H&E and IF are independent TIFFs. The 10x Explorer sidecar maps their
pixels to the full-resolution focus grid. Its pixel size converts the result
to ROI micrometres regardless of the requested morphology level. Images
without registrations use independent pixel coordinate systems.

References
----------
- `10x Genomics, Atera output bundle
  <https://www.10xgenomics.com/support/software/atera-onboard-analysis/latest/analysis/output-understanding-outputs>`_
- `10x Genomics, Generating the 3D morphology image
  <https://www.10xgenomics.com/support/software/atera-onboard-analysis/latest/algorithms-overview/algo1_3d-image>`_
- `10x Genomics, Image alignment in 10x Explorer
  <https://www.10xgenomics.com/support/software/tenx-explorer/latest/tutorials/image-alignment>`_
"""

from __future__ import annotations

from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np
from spatialdata.models import Image2DModel, Image3DModel
from spatialdata.transformations import Scale

from spatialdata_io.readers._explorer.alignment import image_metadata, image_registration
from spatialdata_io.readers._explorer.images import read_post_run_image
from spatialdata_io.readers._explorer.transforms import ome_pitch, recover_pitch
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.image.axes import normalize_raster_axes
from spatialdata_io.readers._utils.image.ome import ome_channel_names, ome_pixel_sizes_um, require_matching_pixel_sizes
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level
from spatialdata_io.readers.atera._layout import RegisteredStain, Volume

if TYPE_CHECKING:
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._explorer.alignment import AlignedImage, ImageRegistration
    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.metadata.json import JsonValue
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.atera._cells import Cells
    from spatialdata_io.readers.atera._layout import AteraLayout, Morphology


def _native_reduction(grids: tuple[tuple[int, int], ...], *, context: ReaderErrorContext, path: ArtifactFile) -> int:
    """Find the unique common integer reduction at each native XY level.

    The source exposes full-resolution OME pixel sizes. For a lower level,
    an input width ``n`` and a stored width ``m`` establish the interval
    ``n // (m + 1) < factor <= n // m`` when ``m > 1``. A singleton
    has no upper bound because a native dimension stays at least one pixel.
    """
    reduction = 1
    for previous, current in pairwise(grids):
        axes = tuple(zip(previous, current, strict=True))
        smallest = max(2, *(size // (result + 1) + 1 for size, result in axes))
        largest = min((size // result for size, result in axes if result > 1), default=0)
        if smallest != largest:
            raise ReaderFormatError(
                context=context,
                path=path,
                expected="one unambiguous integer XY reduction between successive, floor-rounded native grids",
                found=f"native YX grids {previous} then {current}",
            )
        reduction *= smallest
    return reduction


def read_aligned_images(
    sources: tuple[AlignedImage | RegisteredStain, ...],
    *,
    version: str,
    raster: RasterOptions,
    recovered_pitch: float | None,
) -> tuple[dict[str, DataArray | DataTree], dict[str, ImageRegistration]]:
    """Register each stain to ROI micrometres when possible, otherwise retain its own pixel frame."""
    records: dict[str, ImageRegistration] = {}
    images: dict[str, DataArray | DataTree] = {}
    for source in sources:
        image = source.image if isinstance(source, RegisteredStain) else source
        context = ReaderErrorContext("atera", f"post-Atera {image.kind.upper()} image", version)
        transformations, records[image.name] = image_registration(
            image.alignment,
            pixel_frame=f"{image.name}_pixels",
            pixel_size=(source.pixel_size or recovered_pitch) if isinstance(source, RegisteredStain) else None,
            context=context,
        )
        images[image.name] = read_post_run_image(
            image.file, transformations=transformations, data_axes=None, raster=raster, context=context
        )
    return images, records


def read_morphology(
    source: Morphology,
    *,
    version: str,
    raster: RasterOptions,
    mask_grid: tuple[ArtifactFile, tuple[int, ...]] | None = None,
) -> tuple[DataArray | DataTree, float | None]:
    """Return the selected native level and any native pitch recovered from OME.

    Check the focus image against the mask at full resolution even for
    a coarser selection. The native reduction changes XY spacing only.
    Volumes use their own micrometre frame because Z spacing does not
    establish an origin shared with transcripts. Pixel reads stay lazy.
    """
    z_step = source.z_step if isinstance(source, Volume) else None
    context = ReaderErrorContext("atera", "3D morphology" if z_step is not None else "2D morphology", version)
    metadata = inspect_tiff(source.path, context=context)
    try:
        selection = select_level(metadata, None, source.level, context=context)
    except IndexError as error:
        count = len(metadata.series[0].levels)
        msg = f"{context.describe(path=source.path)} has {count} level(s), requested level {source.level}."
        raise ValueError(msg) from error
    levels = metadata.series[selection.series].levels

    prefix = levels[: source.level + 1]
    grids = tuple(dict(zip(level.axes, level.shape, strict=True)) for level in prefix)
    ome = metadata.ome
    if ome is None:
        raise ReaderFormatError(
            context=context, path=source.path, expected="an OME morphology series", found="TIFF without OME metadata"
        )

    pixels = ome.images[selection.series].pixels
    if mask_grid is not None and mask_grid[1] != (pixels.size_y, pixels.size_x):
        raise ReaderFormatError(
            context=context,
            path=source.path,
            expected=f"full-resolution focus YX matching {mask_grid[0]} mask {mask_grid[1]}",
            found=f"focus YX {(pixels.size_y, pixels.size_x)}",
        )

    axes = {"Y", "X"}
    if pixels.size_c > 1:
        axes.add("C")
    if z_step is not None and pixels.size_z > 1:
        axes.add("Z")
    if (
        pixels.type.value != np.dtype(np.uint16).name
        or pixels.size_t != 1
        or any(
            level.dtype != np.uint16
            or set(sizes) != axes
            or sizes.get("Z", 1) != pixels.size_z
            or sizes.get("C", 1) != pixels.size_c
            for level, sizes in zip(prefix, grids, strict=True)
        )
    ):
        summary = [(size, level.dtype) for size, level in zip(grids, prefix, strict=True)]
        raise ReaderFormatError(
            context=context,
            path=source.path,
            expected=f"uint16 OME levels with axes {sorted(axes)} and the declared channel and plane counts",
            found=f"OME type {pixels.type.value}, level grids and dtypes {summary}",
        )

    factor = _native_reduction(tuple((sizes["Y"], sizes["X"]) for sizes in grids), context=context, path=source.path)
    calibration = ome_pixel_sizes_um(metadata, series=selection.series, axes=("x", "y", "z"), context=context)
    require_matching_pixel_sizes(
        calibration,
        (source.pixel_size, source.pixel_size, z_step),
        axes="xyz",
        context=context,
        path=source.path,
        expected="agreement with experiment.spatial",
    )

    channels = ome_channel_names(metadata, series=selection.series, count=pixels.size_c, samples=False, context=context)

    # OME spacing describes the finest level. Scale only the returned image.
    recovered = None
    if source.pixel_size is None:
        recovered = ome_pitch(calibration[0], calibration[1], context=context, path=source.path)
        xy = recovered * factor
    else:
        xy = source.pixel_size * factor

    decoded = read_tiff(selection, context=context)
    if z_step is None:
        dims = ("c", "y", "x")
        cyx = normalize_raster_axes(decoded.data, decoded.axes, target_axes=dims, add_missing={"c"})
        image = Image2DModel.parse(
            cyx,
            dims=dims,
            c_coords=channels,
            rgb=False,
            transformations={"global": Scale([xy, xy], axes=("x", "y"))},
            scale_factors=raster.image_scale_factors(cyx, element=context.artifact),
            chunks=raster.image_chunks(),
        )

        return image, recovered

    dims_3d = ("c", "z", "y", "x")
    czyx = normalize_raster_axes(decoded.data, decoded.axes, target_axes=dims_3d, add_missing={"c", "z"})
    # The export calibrates Z spacing but does not locate plane centres against the transcript Z origin.
    volume = Image3DModel.parse(
        czyx,
        dims=dims_3d,
        c_coords=channels,
        rgb=False,
        transformations={"morphology_3d_um": Scale([xy, xy, z_step], axes=("x", "y", "z"))},
        scale_factors=raster.image_scale_factors(czyx, element=context.artifact),
        chunks=raster.image_chunks(volume=True),
    )
    return volume, recovered


def build_images(
    layout: AteraLayout,
    cells: Cells | None,
    raster: RasterOptions,
) -> tuple[dict[str, DataArray | DataTree], dict[str, JsonValue]]:
    """Resolve the native ROI pitch before registering any post-run stains."""
    images: dict[str, DataArray | DataTree] = {}
    pitches = []

    if layout.morphology is not None:
        images["morphology_focus"], pitch = read_morphology(
            layout.morphology, version=layout.version, raster=raster, mask_grid=cells.mask_grid if cells else None
        )
        if pitch is not None:
            pitches.append(pitch)

    if layout.volume is not None:
        images["morphology_3d"], pitch = read_morphology(layout.volume, version=layout.version, raster=raster)
        if pitch is not None:
            pitches.append(pitch)

    # Post-run alignment is expressed on the native grid even when the user
    # requests a coarser morphology level.
    recovered = recover_pitch(
        pitches,
        cells.recovered_spacing if cells else None,
        context=ReaderErrorContext("atera", "pixel grid", layout.version),
        path=layout.root.path,
    )

    aligned, records = read_aligned_images(
        layout.aligned,
        version=layout.version,
        raster=raster,
        recovered_pitch=recovered["pixel_size_um"] if recovered else None,
    )
    images.update(aligned)

    attrs: dict[str, JsonValue] = {}
    if records:
        attrs["image_registration"] = image_metadata(records)
    if recovered:
        attrs["pixel_calibration"] = image_metadata(recovered)

    return images, attrs
