"""Place stored DNA nanoball coordinates and registered TIFFs in one frame.

The pitch in nanometres is per grid unit at every bin size. GEF origins
describe the acquisition and are retained as metadata. Raster centre
(x + 0.5, y + 0.5) corresponds to the stored site (x, y). Uncalibrated
standalone rasters stay in their intrinsic pixel frame.

References
----------
- `SAW 8.2 count outputs
  <https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/analysis/outputs/count-outputs>`_
- `STOmics gene expression format
  <https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/advanced/expression-matrix-format>`_
- `STOmics CellBin assignment
  <https://github.com/STOmics/geftools/blob/91998d84dd7a2f311304aca7f44122512bce8eae/getcellbinTask.h#L23-L39>`_
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from spatialdata.transformations import Identity, Scale, Translation
from spatialdata.transformations import Sequence as TransformSequence

from spatialdata_io.readers._utils.errors import warn_user

if TYPE_CHECKING:
    import numpy.typing as npt
    from spatialdata.transformations import BaseTransformation


def physical_positions(native: npt.NDArray[np.integer | np.floating], pitch_nm: int) -> npt.NDArray[np.float64]:
    """Convert native XY to micrometres with float64 arithmetic."""
    return np.multiply(native, pitch_nm / 1000, dtype=np.float64)


def transformations(pitch_nm: int | None, *, raster: bool = False) -> dict[str, BaseTransformation]:
    """Map native sites to micrometres or keep uncalibrated rasters in image pixels."""
    if pitch_nm is None:
        if raster:
            warn_user(
                "stereoseq: no matching GEF calibration for the selected rasters. "
                "Keeping images and masks in image_pixels without a global micrometre transform."
            )
        return {"image_pixels": Identity()}

    scale = Scale([pitch_nm / 1000, pitch_nm / 1000], axes=("x", "y"))
    if raster:
        # A registered TIFF pixel at array index (y, x) corresponds to DNB site (x, y).
        return {"global": TransformSequence([Translation([-0.5, -0.5], axes=("x", "y")), scale])}
    return {"global": scale}
