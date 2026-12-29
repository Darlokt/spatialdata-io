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

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from spatialdata.models import Labels2DModel
from spatialdata.transformations import Affine

from spatialdata_io.readers._akoya._layout import validate_path
from spatialdata_io.readers._akoya._metadata import portable_text
from spatialdata_io.readers._akoya._transforms import Placement, validate_grid_extent, validate_xy_affine
from spatialdata_io.readers._utils.errors import ReaderFormatError, reading
from spatialdata_io.readers._utils.image.axes import normalize_yx_plane
from spatialdata_io.readers._utils.image.ome import ome_pixel_sizes_um, require_matching_pixel_sizes
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level

if TYPE_CHECKING:
    from pathlib import Path

    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.errors import SourceIdentity
    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile, DatasetRoot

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


@dataclass(frozen=True, slots=True)
class MaskProduct:
    """An emitted mask registered to the acquisition's reference grid."""

    key: str
    source: MaskSource


def validate_masks(files: Mapping[str, str | Path] | None, registrations: Mapping[str, Affine] | None) -> None:
    """Check mask keys, paths and registrations before either reader visits the input."""
    for option, mapping in (("label_files", files), ("labels_to_image", registrations)):
        if mapping is None:
            continue
        if not isinstance(mapping, Mapping):
            msg = f"{option} must be a mapping keyed by region."
            raise TypeError(msg)
        if not mapping or any(not isinstance(key, str) or portable_text(key) is None for key in mapping):
            msg = f"{option} requires nonempty portable region names."
            raise ValueError(msg)

    if files:
        for path in files.values():
            validate_path(path, "label_files")
    if registrations:
        if not files or registrations.keys() - files.keys():
            msg = "labels_to_image keys must identify supplied label_files."
            raise ValueError(msg)
        for affine in registrations.values():
            validate_xy_affine(affine, option="labels_to_image")


def resolve_masks(
    root: DatasetRoot, files: Mapping[str, str | Path], registrations: Mapping[str, Affine]
) -> dict[str, MaskSource]:
    """Resolve caller paths and freeze each registration with its mask."""
    return {
        name: MaskSource.from_affine(root.caller_file(path), registrations.get(name)) for name, path in files.items()
    }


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
            raise ReaderFormatError(message)

        if source.to_image is None:
            if pixels.shape != grid.shape:
                message = (
                    f"Expected equal extents on a caller-associated grid, or an explicit labels_to_image registration. "
                    f"Found mask shape {pixels.shape} for image YX {grid.shape}."
                )
                raise ReaderFormatError(message)
            composed = grid.transform
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                matrix = grid.transform.to_affine_matrix(_XY, _XY) @ np.array(source.to_image)
            composed = Affine(matrix, input_axes=_XY, output_axes=_XY)
            validate_xy_affine(composed, option="composed mask registration")
            height, width = pixels.shape
            validate_grid_extent(matrix, (int(height), int(width)), option="labels_to_image")

        declared = ome_pixel_sizes_um(metadata, series=selection.series, axes=_XY)
        if grid.unit == "micrometer" and any(declared):
            linear = composed.to_affine_matrix(_XY, _XY)[:2, :2]
            require_matching_pixel_sizes(declared, np.hypot(linear[0], linear[1]).tolist(), axes="xy")

    scale_factors = options.label_scale_factors(pixels, element=f"mask {source.path.name!r}")
    labels = Labels2DModel.parse(
        pixels,
        dims=("y", "x"),
        transformations={grid.frame: composed},
        chunks=options.label_chunks(),
        scale_factors=scale_factors,
    )
    return labels, pixels.dtype
