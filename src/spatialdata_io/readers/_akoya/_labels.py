"""Register an explicitly associated instance-label TIFF to an Akoya regional image.

Each mask represents one integer YX plane. Supplying its path declares that it
segments the selected image. On the same pixel grid the shapes must agree.
A cropped, rotated or resampled mask instead needs a measured affine mapping
its native XY pixel coordinates into the image's pixel coordinates. The image
then supplies the transformation into the output coordinate system.

Full-resolution label values remain lazy and zero denotes background. Neither
registration nor CODEX table linkage requires decoding the mask to enumerate
cell IDs. The original files must remain accessible during later computations.

Use the base level of a single-series TIFF. On a calibrated grid, check
declared OME sizes against the lengths of the transformed pixel axes.
Equal extents alone cannot establish registration.

References
----------
- `Open Microscopy Environment, OME-TIFF specification
  <https://docs.openmicroscopy.org/ome-model/6.3.1/ome-tiff/specification.html>`_
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from spatialdata.models import Labels2DModel
from spatialdata.transformations import Affine

from spatialdata_io.readers._akoya._transforms import Placement, validate_xy_affine
from spatialdata_io.readers._utils.errors import ReaderFormatError, add_source_note, reading
from spatialdata_io.readers._utils.image.axes import normalize_yx_plane
from spatialdata_io.readers._utils.image.ome import ome_pixel_sizes_um, require_matching_pixel_sizes
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level

if TYPE_CHECKING:
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.errors import SourceIdentity
    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_XY = ("x", "y")


@dataclass(frozen=True, slots=True)
class MaskSource:
    """Validated label TIFF path and optional registration into its image pixels."""

    path: ArtifactFile
    to_image: tuple[tuple[float, ...], ...] | None

    @classmethod
    def from_affine(cls, path: ArtifactFile, affine: Affine | None) -> MaskSource:
        """Freeze the validated registration independently of caller-owned buffers."""
        return cls(path, None if affine is None else tuple(tuple(float(x) for x in row) for row in affine.matrix))


def read_mask(
    source: MaskSource, grid: Placement, *, options: RasterOptions, context: SourceIdentity
) -> tuple[DataArray | DataTree, np.dtype[np.integer]]:
    """Return a lazy YX mask in its image frame and its native integer dtype.

    Without an explicit registration the caller asserts a shared pixel grid,
    so the spatial shapes must match. Otherwise compose mask-to-image with
    image-to-frame before comparing any OME spacing in micrometres. A mask
    can be rotated, so spacing is the length of each transformed basis vector.
    """
    with reading(context, source.path):
        metadata = inspect_tiff(source.path, include_pages=True)
    with reading(context, metadata.path):
        selection = select_level(metadata, None, 0)
    raster = read_tiff(selection, identity=context)
    with reading(context, raster.path):
        pixels = normalize_yx_plane(raster)

    orientations = {page.orientation for page in metadata.pages or () if page.orientation is not None}
    if pixels.dtype.kind not in "iu" or orientations - {1}:
        message = (
            f"Expected a top-left oriented integer instance mask. "
            f"Found dtype {pixels.dtype}, declared TIFF orientations {sorted(orientations)}."
        )
        failure = ReaderFormatError(message)
        add_source_note(failure, context, source.path)
        raise failure

    if source.to_image is None and pixels.shape != grid.shape:
        message = (
            f"Expected equal extents on a caller-associated grid, or an explicit labels_to_image registration. "
            f"Found mask shape {pixels.shape} for image YX {grid.shape}."
        )
        failure = ReaderFormatError(message)
        add_source_note(failure, context, source.path)
        raise failure

    composed = grid.transform
    if source.to_image is not None:
        with np.errstate(over="ignore", invalid="ignore"):
            matrix = grid.transform.to_affine_matrix(_XY, _XY) @ np.array(source.to_image)
        composed = Affine(matrix, input_axes=_XY, output_axes=_XY)
        validate_xy_affine(composed, option="composed mask registration")

    with reading(context, metadata.path):
        declared = ome_pixel_sizes_um(metadata, series=selection.series, axes=_XY)
    if grid.unit == "micrometer":
        linear = composed.to_affine_matrix(_XY, _XY)[:2, :2]
        with reading(context, source.path):
            require_matching_pixel_sizes(
                declared,
                np.hypot(linear[0], linear[1]).tolist(),
                axes="xy",
            )

    scale_factors = options.label_scale_factors(pixels, element=f"mask {source.path.name!r}")
    labels = Labels2DModel.parse(
        pixels,
        dims=("y", "x"),
        transformations={grid.frame: composed},
        chunks=options.label_chunks(),
        scale_factors=scale_factors,
    )
    return labels, pixels.dtype
