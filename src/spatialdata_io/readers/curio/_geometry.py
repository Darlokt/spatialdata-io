"""Calibrate primary Seeker XY positions and build nominal capture circles.

The embedding stores native XY pixel pairs in bead order. The
manufacturer's approximate pixel size relates that frame to micrometres.
The nominal bead diameter determines a display radius. No tissue image,
segmentation or common registration across samples is implied.

References
----------
Takara Bio USA, Seeker coordinate units and bead resolution.
https://help.takarabio.com/36168/kb/article/137541/what-is-the-unit-of-the-spatial-coordinates-from-the-seeker-primary-analysis-pipeline-how-do-i-convert-them-to-m
https://help.takarabio.com/36168/kb/article/135263/what-is-the-spatial-resolution-of-the-curio-seeker-tile
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import geopandas as gpd
import numpy as np
from spatialdata.models import ShapesModel
from spatialdata.transformations import Scale

from spatialdata_io._positions import POSITIONS_KEY, PositionsMetadata
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.table.owned import is_numpy_array

if TYPE_CHECKING:
    import anndata as ad
    import pandas as pd
    from numpy.typing import NDArray

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

CIRCLES = "spot_circles"
_MICROMETRES_PER_PIXEL = 0.647
_RADIUS_PIXELS = 5.0 / _MICROMETRES_PER_PIXEL
_EXACT_INTEGER_LIMIT = 2**53
_COORDINATES = ReaderErrorContext("curio", "spatial coordinates")


def _xy(table: ad.AnnData, key: str, path: ArtifactFile) -> NDArray[np.integer | np.floating]:
    """Require one finite XY pair per bead within the supported float64 precision limits."""
    xy = table.obsm.get(key)
    if not is_numpy_array(xy) or xy.shape != (table.n_obs, 2):
        raise ReaderFormatError(
            context=_COORDINATES,
            path=path,
            found=f"{key} with shape {getattr(xy, 'shape', None)}",
            expected=f"obsm[{key!r}] as a ({table.n_obs}, 2) XY array",
        )
    if xy.dtype.kind in "iu":
        # The dtype kind establishes the integer scalar type.
        integers = cast("NDArray[np.integer]", xy)
        # Convert the extrema to Python ints to avoid unsigned or floating promotion.
        if int(integers.min()) >= -_EXACT_INTEGER_LIMIT and int(integers.max()) <= _EXACT_INTEGER_LIMIT:
            return integers
    elif xy.dtype.kind == "f" and xy.dtype.itemsize <= np.dtype(np.float64).itemsize and np.isfinite(xy).all():
        # The dtype kind establishes the floating scalar type.
        return cast("NDArray[np.floating]", xy)
    raise ReaderFormatError(
        context=_COORDINATES,
        path=path,
        found=f"invalid {key} coordinates of dtype {xy.dtype}",
        expected="finite floating XY up to float64 or integers in [-2**53, 2**53]",
    )


def prepare_positions(table: ad.AnnData, path: ArtifactFile) -> NDArray[np.integer | np.floating]:
    """Preserve native XY under ``spatial_pixels`` and put micrometres in ``spatial``.

    The owned table may contain a second native array named ``spatial``.
    Require it to agree with ``X_spatial`` before replacing it. Return the
    unaltered pixel coordinates for circle construction so the shapes and
    the calibrated table refer to the same bead centres.
    """
    conflicts = {"spatial_pixels", "X_SPATIAL"}.intersection(table.obsm)
    if conflicts:
        raise ReaderFormatError(
            context=_COORDINATES,
            path=path,
            found=f"unexpected obsm keys {sorted(conflicts)}",
            expected="primary X_spatial with optional agreeing spatial and a free spatial_pixels destination",
        )

    xy = _xy(table, "X_spatial", path)
    if "spatial" in table.obsm and not np.array_equal(xy, _xy(table, "spatial", path)):
        raise ReaderFormatError(
            context=_COORDINATES,
            path=path,
            found="disagreeing X_spatial and spatial",
            expected="exactly equal native pixel coordinates",
        )

    table.obsm["spatial_pixels"] = table.obsm.pop("X_spatial")
    table.obsm["spatial"] = np.multiply(xy, _MICROMETRES_PER_PIXEL, dtype=np.float64)

    description: PositionsMetadata = {
        "schema_version": 1,
        "coordinates": {
            "spatial_pixels": {
                "axes": ["x", "y"],
                "units": "pixel",
                "frame": "seeker_pixels",
                "position": "source bead reference position",
            },
            "spatial": {
                "axes": ["x", "y"],
                "units": "micrometer",
                "frame": "global",
                "position": "source bead reference position",
                "calibration": {
                    "global": (
                        f"Approximate manufacturer calibration: {_MICROMETRES_PER_PIXEL} µm per Seeker pixel "
                        "(https://help.takarabio.com/36168/kb/article/137541)"
                    )
                },
            },
        },
    }
    table.uns[POSITIONS_KEY] = description
    return xy


def make_circles(xy: NDArray[np.integer | np.floating], bead_ids: pd.Index[str]) -> gpd.GeoDataFrame:
    """Build circles in native pixels with a scale to global micrometres."""
    shapes = gpd.GeoDataFrame(
        {"geometry": gpd.points_from_xy(xy[:, 0], xy[:, 1]), "radius": _RADIUS_PIXELS},
        # ShapesModel keeps the index, whose mutable name must be independent of obs_names.
        index=bead_ids.copy(),
    )
    scale = Scale([_MICROMETRES_PER_PIXEL, _MICROMETRES_PER_PIXEL], axes=("x", "y"))
    return ShapesModel.parse(shapes, transformations={"global": scale})
