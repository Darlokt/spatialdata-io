"""Link each CODEX cell table to centroid circles or a registered segmentation.

The selected CSV or FCS export supplies one population in source row order.
The reader keeps its literal region in table metadata and uses the emitted
target key for the link. It finalizes the owned observation and feature
frames before attaching the eager cell-by-feature CSR array.

A circle marks the measured XY centroid with radius one native pixel.
Calibration maps native positions into micrometres. The uint64 circle
index provides an independent membership check. For a registered mask
the caller asserts correspondence. Only the mask dtype is needed to
check the cell ID range, so label pixels stay lazy.

References
----------
- `Akoya, Processor cell measurements
  <https://help.codex.bio/codex/processor/technical-notes/fcs-format>`_
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import anndata as ad
import geopandas as gpd
import numpy as np
import pandas as pd
from spatialdata.models import ShapesModel
from spatialdata.transformations import Identity, Scale

from spatialdata_io._positions import FixedFrame, set_position_metadata
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers._utils.table.annotations import constant_categorical, prepare_anndata_dataframe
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
    description: FixedFrame = {
        "axes": ["x", "y"],
        "units": "micrometer",
        "position": "source cell position",
        "frame": frame,
        "calibration": {frame: f"{calibration} Resolved pixel size: {pixel_size_um} micrometres."},
    }
    set_position_metadata(table, {"spatial": description})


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
        message = (
            f"Expected nonzero cell IDs representable by the supplied label mask. "
            f"Found cell IDs outside the positive range of {mask_dtype}."
        )
        failure = ReaderFormatError(message)
        add_source_note(failure, SourceIdentity("codex", "linked cell table"), source.path)
        raise failure

    circles = None
    if entry.circles:
        transform = Identity() if calibration is None else Scale([calibration.pixel_size_um] * 2, axes=("x", "y"))
        circles = _make_shapes(cells.cell_ids, cells.coordinates, frame=frame, transformation=transform)
    expression = cells.expression
    if expression is None:
        return cells.region, circles, None

    mask_key = entry.raster.mask.key if entry.raster and entry.raster.mask else None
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
    obs["region"] = constant_categorical(link, len(obs))
    with reading(SourceIdentity("codex", "cell observations")):
        prepare_anndata_dataframe(obs, allow_float_nulls=True)
    with reading(SourceIdentity("codex", "cycle features")):
        prepare_anndata_dataframe(expression.var)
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

    with reading(SourceIdentity("codex", "linked cell table"), source.path):
        linked = parse_linked_table(
            table,
            TableLinkage((link,), "region", "cell_id"),
            expected_instance_ids=target_ids,
        )

    return cells.region, circles, linked
