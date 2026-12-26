"""Link each CODEX cell table to centroid circles or a registered segmentation.

The selected CSV or FCS export supplies one population in source row order.
The reader keeps its literal region in table metadata and uses the emitted
target key for the link. It finalizes the owned observation and feature
frames before attaching the eager cell-by-feature CSR array.

A circle marks the measured region XY centroid with radius one native
pixel. Tile-relative coordinates stay in the observation annotations.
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
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, reading
from spatialdata_io.readers._utils.table.annotations import constant_categorical, prepare_anndata_dataframe
from spatialdata_io.readers._utils.table.linkage import parse_linked_table
from spatialdata_io.readers._utils.table.membership import TableLinkage
from spatialdata_io.readers.codex._counts import read_cells

if TYPE_CHECKING:
    import numpy.typing as npt

    from spatialdata_io.readers._utils.metadata.json import JsonValue
    from spatialdata_io.readers.codex._counts import Cells
    from spatialdata_io.readers.codex._layout import CellRegion
    from spatialdata_io.readers.codex._transforms import Calibration


def _make_shapes(
    cell_ids: npt.NDArray[np.uint64],
    coordinates: npt.NDArray[np.number],
    *,
    frame: str,
    calibration: Calibration | None,
) -> gpd.GeoDataFrame:
    """Create radius-one circles indexed by cell ID from native ``x, y`` positions."""
    shapes = gpd.GeoDataFrame(
        {"geometry": gpd.points_from_xy(coordinates[:, 0], coordinates[:, 1]), "radius": 1},
        index=pd.Index(cell_ids, name="cell_id"),
    )
    transform = Identity() if calibration is None else Scale([calibration.pixel_size_um] * 2, axes=("x", "y"))
    return ShapesModel.parse(shapes, transformations={frame: transform})


def _set_positions(
    table: ad.AnnData,
    coordinates: npt.NDArray[np.number],
    *,
    calibration: Calibration,
    frame: str,
) -> None:
    """Store physical XY once, leaving the native observation columns unchanged."""
    size = calibration.pixel_size_um
    table.obsm["spatial"] = np.multiply(coordinates, size, dtype=np.float64)
    description: FixedFrame = {
        "axes": ["x", "y"],
        "units": "micrometer",
        "position": "source cell position",
        "frame": frame,
        "calibration": {frame: f"{calibration.source} Resolved pixel size: {size} micrometres."},
    }
    set_position_metadata(table, {"spatial": description})


def _population_record(region: str, cells: Cells) -> dict[str, JsonValue]:
    """Distinguish a numbered export from the literal row value already retained by a table."""
    record: dict[str, JsonValue] = {}
    if region != "flat":
        record["region_id"] = region

    source: dict[str, JsonValue] = {}
    if cells.fcs_version is not None:
        source["fcs_version"] = cells.fcs_version
    if cells.expression is None:
        source["region"] = cells.region
    if source:
        record["source"] = source
    return record


def read_population(
    entry: CellRegion,
    *,
    frame: str,
    calibration: Calibration | None,
    mask_dtype: np.dtype[np.integer] | None,
) -> tuple[dict[str, JsonValue], gpd.GeoDataFrame | None, ad.AnnData | None]:
    """Build selected circles and expression for one regional cell population.

    Keep the literal region on the table or, without a table, on the circles.
    A mask constrains the valid cell ID range. When circles are the target,
    their index also supplies an independent membership check.
    """
    source = entry.cell_table
    cells = read_cells(source, full=entry.target is not None, expected_region=entry.expected_region)
    context = SourceIdentity("codex", "linked cell table")
    with reading(context, source.path):
        if mask_dtype is not None and (
            cells.cell_ids.min() == 0 or int(cells.cell_ids.max()) > np.iinfo(mask_dtype).max
        ):
            message = (
                f"Expected nonzero cell IDs representable by the supplied label mask. "
                f"Found cell IDs outside the positive range of {mask_dtype}."
            )
            raise ReaderFormatError(message)

        if calibration is not None:
            calibration.check_extent(cells.coordinates)

    circles = None
    if entry.circles:
        circles = _make_shapes(cells.cell_ids, cells.coordinates, frame=frame, calibration=calibration)

    population = _population_record(source.region, cells)
    expression = cells.expression
    if expression is None:
        return population, circles, None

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
    if calibration is not None:
        _set_positions(table, cells.coordinates, calibration=calibration, frame=frame)

    with reading(context, source.path):
        linked = parse_linked_table(
            table,
            TableLinkage((link,), "region", "cell_id"),
            expected_instance_ids=target_ids,
        )

    return population, circles, linked
