"""Check public spatial mappings against landmarks from synthetic exports."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from spatialdata import read_zarr
from spatialdata.transformations import get_transformation
from xarray import DataTree

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from numpy.typing import ArrayLike
    from spatialdata import SpatialData
    from spatialdata.transformations import BaseTransformation
    from xarray import DataArray


def before_and_after(data: SpatialData, store: Path) -> Iterator[SpatialData]:
    """Run the same landmark checks before writing and after reopening a small fixture."""
    yield data
    data.write(store)
    yield read_zarr(store)


def check_mapping(transform: BaseTransformation, source: ArrayLike, target: ArrayLike) -> None:
    """Map XY or XYZ rows in both directions, independently of transform representation."""
    native = np.asarray(source)
    expected = np.asarray(target)
    axes = ("x", "y") if native.shape[1] == 2 else ("x", "y", "z")
    for mapping, start, end in ((transform, native, expected), (transform.inverse(), expected, native)):
        matrix = mapping.to_affine_matrix(axes, axes)
        mapped = start @ matrix[:-1, :-1].T + matrix[:-1, -1]
        np.testing.assert_allclose(mapped, end, rtol=1e-10, atol=1e-10)


def check_grid(
    raster: DataArray | DataTree, frame: str, *, first: tuple[float, ...], spacing: tuple[float, ...]
) -> None:
    """Check axis-aligned pixel centres from the fixture's first centre and signed XY or XYZ pitch."""
    grid = next(iter(raster["scale0"].data_vars.values())) if isinstance(raster, DataTree) else raster
    axes = ("x", "y") if len(first) == 2 else ("x", "y", "z")
    assert tuple(dim for dim in grid.dims if dim != "c") == axes[::-1]
    # Probe each direction independently and a mixed displacement on the native grid.
    last = np.minimum([grid.sizes[axis] - 1 for axis in axes], [3, 2, 1][: len(axes)])
    indices = np.vstack((np.zeros_like(last), np.diag(last), last))
    check_pixels(grid, frame, indices, first + indices * spacing)


def check_pixels(grid: DataArray, frame: str, indices: ArrayLike, expected: ArrayLike) -> None:
    """Read actual axis coordinates at XY or XYZ indices without computing any raster values."""
    positions = np.asarray(indices)
    axes = ("x", "y") if positions.shape[1] == 2 else ("x", "y", "z")
    native = np.column_stack([grid.coords[axis].values[i] for axis, i in zip(axes, positions.T, strict=True)])
    check_mapping(get_transformation(grid, to_coordinate_system=frame), native, expected)
