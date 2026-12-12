"""Link each CODEX cell table to centroid circles or a registered segmentation.

A circle marks the measured ``x, y`` centroid with a display radius of one
native pixel. Its index is the uint64 cell ID. Calibration maps native
positions into micrometres without changing the circle coordinates.

For circles the index provides an independent membership check. For masks
the caller asserts correspondence. The reader checks the ID range against
the mask dtype without scanning label pixels.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import anndata as ad
import geopandas as gpd
import numpy as np
import pandas as pd
from spatialdata.models import ShapesModel
from spatialdata.transformations import Identity, Scale

from spatialdata_io._positions import POSITIONS_KEY, PositionsMetadata
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.table.annotations import prepare_anndata_dataframe
from spatialdata_io.readers._utils.table.linkage import parse_linked_table
from spatialdata_io.readers._utils.table.membership import TableLinkage
from spatialdata_io.readers.codex._counts import read_cells

if TYPE_CHECKING:
    import numpy.typing as npt
    from spatialdata.transformations import BaseTransformation

    from spatialdata_io.readers.codex._layout import CellRegion
    from spatialdata_io.readers.codex._transforms import Calibration


def _make_shapes(
    cell_ids: npt.NDArray[np.uint64],
    coordinates: npt.NDArray[np.number],
    *,
    frame: str,
    transformation: BaseTransformation,
) -> gpd.GeoDataFrame:
    """Create radius-one circles indexed by cell ID from native ``x, y`` positions."""
    shapes = gpd.GeoDataFrame(
        {"geometry": gpd.points_from_xy(coordinates[:, 0], coordinates[:, 1]), "radius": 1},
        index=pd.Index(cell_ids, name="cell_id"),
    )
    return ShapesModel.parse(shapes, transformations={frame: transformation})


def _set_positions(
    table: ad.AnnData,
    coordinates: npt.NDArray[np.number],
    *,
    pixel_size_um: float,
    calibration: str,
    frame: str = "global",
) -> None:
    """Add micrometre ``obsm["spatial"]`` and its description to the owned table."""
    physical = np.multiply(coordinates, pixel_size_um, dtype=np.float64)
    # Coordinates and scale are finite, so only extreme products can overflow.
    if not np.isfinite(physical).all():
        message = "pixel_size_um produces nonfinite physical cell coordinates."
        raise ValueError(message)

    table.obsm["spatial"] = physical
    descriptions: PositionsMetadata = {
        "schema_version": 1,
        "coordinates": {
            "spatial": {
                "axes": ["x", "y"],
                "units": "micrometer",
                "position": "source cell position",
                "frame": frame,
                "calibration": {frame: f"{calibration} Resolved pixel size: {pixel_size_um} micrometres."},
            }
        },
    }
    table.uns[POSITIONS_KEY] = descriptions


def read_population(
    entry: CellRegion,
    *,
    frame: str,
    calibration: Calibration | None,
    mask_dtype: np.dtype[np.integer] | None,
) -> tuple[str, gpd.GeoDataFrame | None, ad.AnnData | None]:
    """Build selected circles and expression for one regional cell population.

    Return the original region identifier even for a circles-only request.
    A mask constrains the valid cell ID range. When circles are the target,
    their index also supplies an independent membership check.
    """
    source = entry.cell_table
    cells = read_cells(source, full=entry.target is not None, expected_region=entry.expected_region)
    if mask_dtype is not None and (cells.cell_ids.min() == 0 or int(cells.cell_ids.max()) > np.iinfo(mask_dtype).max):
        raise ReaderFormatError(
            context=ReaderErrorContext("codex", "linked cell table"),
            path=source.path,
            found=f"cell IDs outside the positive range of {mask_dtype}",
            expected="nonzero cell IDs representable by the supplied label mask",
        )

    circles = None
    if entry.circles:
        transform = Identity() if calibration is None else Scale([calibration.pixel_size_um] * 2, axes=("x", "y"))
        circles = _make_shapes(cells.cell_ids, cells.coordinates, frame=frame, transformation=transform)
    expression = cells.expression
    if expression is None:
        return cells.region, circles, None

    mask_key = entry.raster.label_key if entry.raster and entry.raster.mask else None
    target_ids = None
    if entry.target == "cell_circles" and circles is not None:
        link = source.circle_key
        target_ids = {link: circles.index}
    elif entry.target == "cell_labels" and mask_key is not None:
        link = mask_key
    else:
        msg = "Missing spatial target for the selected table."
        raise ValueError(msg)

    obs = cells.obs
    obs["region"] = pd.Categorical.from_codes(np.zeros(len(obs), dtype=np.int8), categories=pd.Index([link]))
    prepare_anndata_dataframe(obs, context=ReaderErrorContext("codex", "cell observations"), allow_float_nulls=True)
    prepare_anndata_dataframe(expression.var, context=ReaderErrorContext("codex", "cycle features"))
    table = ad.AnnData(X=expression.X, obs=obs, var=expression.var)
    table.uns["spatialdata_io_source_region"] = cells.region
    if source.compensation:
        table.uns["spatialdata_io_compensation"] = source.compensation
    if mask_key is not None and link != mask_key:
        table.uns["spatialdata_io_mask_region"] = mask_key
    if calibration:
        _set_positions(
            table,
            cells.coordinates,
            pixel_size_um=calibration.pixel_size_um,
            calibration=calibration.source,
            frame=frame,
        )

    linked = parse_linked_table(
        table,
        TableLinkage((link,), "region", "cell_id"),
        context=ReaderErrorContext("codex", "linked cell table"),
        path=source.path,
        expected_instance_ids=target_ids,
    )

    return cells.region, circles, linked
