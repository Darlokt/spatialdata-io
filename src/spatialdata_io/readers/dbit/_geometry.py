"""Construct display squares in a grid whose X is B and Y is A.

The two barcode axes have the same number N of positions. Grid edges
span 0 to N even if only a subset of spots was observed. An explicit
whole-grid alignment scales X by width/N and Y by height/N. This assumes
the image spans the grid edge to edge, with Y increasing downwards.

References
----------
- https://github.com/MingyuYang-Yale/DBiT-seq/blob/4487131b0ecfb1e490bf16829d7376ea5fbe1c9e/Visualization/st_qa-new.py#L140-L152
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import shapely
from spatialdata.models import ShapesModel
from spatialdata.transformations import Identity, Scale

if TYPE_CHECKING:
    import numpy.typing as npt
    import pandas as pd
    from spatialdata.transformations import BaseTransformation

    from spatialdata_io.readers.dbit._images import ImageGrid


def make_grid(  # noqa: PLR0913 - Independent native grid and representation parameters.
    ids: pd.Index,
    ordinals: tuple[list[int], list[int]],
    *,
    frame: str,
    side: int,
    spot_inset: float,
    aligned_image: ImageGrid | None,
) -> tuple[gpd.GeoDataFrame, npt.NDArray[np.float64]]:
    """Return squares and XY centres in H5AD order, preserving full spot IDs.

    Subtract half a cell from each one-based ordinal. The display inset
    changes the edges only and must leave the centre strictly inside.
    """
    centres = np.stack(ordinals, axis=1, dtype=np.float64) - 0.5
    radius = 0.5 - spot_inset
    lower, upper = centres - radius, centres + radius
    # Positive width alone can still leave a centre on a rounded edge.
    invalid = np.greater_equal(lower, centres) | np.greater_equal(centres, upper)
    if invalid.any():
        row = np.nonzero(invalid)[0][0]
        message = f"spot_inset={spot_inset} leaves no strict interior at {centres[row].tolist()} for {ids[row]!r}."
        raise ValueError(message)
    squares = gpd.GeoDataFrame(
        geometry=shapely.box(lower[:, 0], lower[:, 1], upper[:, 0], upper[:, 1], ccw=False),
        index=ids.rename("spot_id"),
    )
    transforms: dict[str, BaseTransformation] = {frame: Identity()}
    if aligned_image is not None:
        transforms[aligned_image.frame] = Scale(
            [aligned_image.width / side, aligned_image.height / side], axes=("x", "y")
        )
    return ShapesModel.parse(squares, transformations=transforms), centres
