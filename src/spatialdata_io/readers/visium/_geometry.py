"""Build the Visium spot circles and the three pixel frames that relate the images.

Spot centres stay in full-resolution image pixels, the frame of
``pxl_col_in_fullres`` (``x``) and ``pxl_row_in_fullres`` (``y``). The radius
``spot_diameter_fullres / 2`` represents the display size Space Ranger draws.
It cannot establish the physical capture area.

The hires and lowres PNGs are the full-resolution image scaled by
``tissue_hires_scalef`` and ``tissue_lowres_scalef`` with aligned corners, so
one pure ``Scale`` per PNG relates the frames, with no translation::

    frame                       unit                    native elements
    <dataset_id>_pixels         full-resolution pixel   circles, full image
    <dataset_id>_hires_pixels   hires pixel             hires image
    <dataset_id>_lowres_pixels  lowres pixel            lowres image

    full-resolution -> hires:   Scale(tissue_hires_scalef)
    full-resolution -> lowres:  Scale(tissue_lowres_scalef)

The frame prefix identifies the library. Image-only selections without a
dataset ID use local frame names. The shape key is always ``spot_circles``.
An isotropically calibrated original adds a uniform scale to ``global`` in
micrometres. The circle index uses position barcodes in count matrix order.

References
----------
- `10x Genomics, Space Ranger spatial outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs>`_
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import geopandas as gpd
from spatialdata.models import ShapesModel
from spatialdata.transformations import BaseTransformation, Identity, Scale

from spatialdata_io.readers.visium._schemas import INSTANCE_KEY

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd
    from numpy.typing import NDArray

    from spatialdata_io.readers.visium._metadata import ScaleFactors


CIRCLES = "spot_circles"


def pixel_frame(dataset_id: str | None, resolution: str = "") -> str:
    """Name full-resolution or preview pixels independently of element keys."""
    return "_".join(part for part in (dataset_id, resolution, "pixels") if part)


@dataclass(frozen=True, slots=True)
class Grid:
    """One registered image grid shared by preview, shape and table construction."""

    dataset_id: str | None
    scales: ScaleFactors
    microns_per_pixel: float | None


def isotropic_scale(factor: float) -> Scale:
    """Apply one factor to both spatial axes."""
    return Scale([factor, factor], axes=("x", "y"))


def make_circles(index: pd.Index, xy: NDArray[np.float64], grid: Grid) -> gpd.GeoDataFrame:
    """Build spot circles from the same ordered XY used for the table snapshot."""
    circles = gpd.GeoDataFrame(
        {"geometry": gpd.points_from_xy(xy[:, 0], xy[:, 1]), "radius": grid.scales.radius},
        index=index.rename(INSTANCE_KEY),
    )
    transformations: dict[str, BaseTransformation] = {
        pixel_frame(grid.dataset_id): Identity(),
        pixel_frame(grid.dataset_id, "hires"): isotropic_scale(grid.scales.hires),
        pixel_frame(grid.dataset_id, "lowres"): isotropic_scale(grid.scales.lowres),
    }
    if grid.microns_per_pixel is not None:
        transformations["global"] = isotropic_scale(grid.microns_per_pixel)
    return ShapesModel.parse(circles, transformations=transformations)
