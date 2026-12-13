"""Link Visium HD count tables to bin grids or segmentation polygons.

Selected matrices arrive as sparse counts and aligned annotations in
source observation and feature order. A bin table holds::

    X                  canonical float32 or float64 CSR sparse array of counts
    obs                in_tissue, array_row, array_col, pxl_row_in_fullres,
                       pxl_col_in_fullres (aligned positions), region, instance_id
    obs_names          s_<size:03d>um_<row:05d>_<col:05d>-1 barcodes
    var                source annotations, indexed by feature name or raw probe ID
    obsm["spatial"]    float64 nominal bin centres in global micrometres
                       or spatial_pixels for uncalibrated source points

``instance_id`` numbers the bins from one in table order and supplies the
shape index or label value. Cell and nucleus tables use the numeric owner
ID from ``cellid_<id:09d>-1``. Tables with nominal centres or vendor
centroids describe them in ``uns["spatialdata_io_positions"]``. Link each
table once against the final target IDs after filtering.

References
----------
- `10x Genomics, Space Ranger spatial outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs>`_
- `10x Genomics, Space Ranger feature-barcode matrices
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/space-ranger-feature-barcode-matrices>`_
- `10x Genomics, Space Ranger segmented outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/segmented-outputs>`_
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from anndata import AnnData
from anndata.utils import make_index_unique
from spatialdata.models import PointsModel
from spatialdata.transformations import Identity

from spatialdata_io._positions import POSITIONS_KEY
from spatialdata_io.readers._utils.errors import ReaderErrorContext
from spatialdata_io.readers._utils.table.annotations import prepare_anndata_dataframe
from spatialdata_io.readers._utils.table.linkage import parse_linked_table
from spatialdata_io.readers._utils.table.membership import TableLinkage
from spatialdata_io.readers.visium_hd._geometry import bin_squares
from spatialdata_io.readers.visium_hd._labels import make_bin_labels
from spatialdata_io.readers.visium_hd._schemas import bin_instance_ids
from spatialdata_io.readers.visium_hd._transforms import bin_centers

if TYPE_CHECKING:
    import dask.dataframe as dd
    import geopandas as gpd
    from numpy.typing import NDArray
    from scipy.sparse import csr_array
    from xarray import DataArray

    from spatialdata_io._positions import PositionsMetadata
    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.visium_hd._counts import Counts
    from spatialdata_io.readers.visium_hd._transforms import SlideFrame


def _bin_ids(counts: Counts, positions: pd.DataFrame) -> NDArray[np.uint32]:
    """Attach the selected probe flags and one-based target identifiers in matrix order."""
    if "filtered_barcodes" in counts.obs:
        positions["filtered_barcodes"] = counts.obs["filtered_barcodes"].array

    ids = bin_instance_ids(len(positions))
    positions["instance_id"] = ids
    return ids


def make_source_points(
    counts: Counts, positions: pd.DataFrame, size: int, *, make_var_names_unique: bool, version: str | None
) -> tuple[str, dd.DataFrame, AnnData]:
    """Link the deposited pixel positions in matrix order without a slide fit."""
    name = f"square_{size:03d}um"
    ids = pd.Index(_bin_ids(counts, positions))
    xy = positions[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(dtype=np.float64)

    points = PointsModel.parse(
        xy, annotation=pd.DataFrame(index=ids), sort=False, transformations={"fullres_pixels": Identity()}
    )

    table = link_table(
        counts.X,
        positions,
        counts.var,
        name,
        ids,
        centres=xy,
        position="stored bin position",
        pixel_frame=True,
        counts_path=counts.path,
        version=version,
        make_var_names_unique=make_var_names_unique,
    )
    return name, points, table


def make_bin(  # noqa: PLR0913 - Grid, counts and chosen representation.
    counts: Counts,
    positions: pd.DataFrame,
    size: int,
    shape: tuple[int, int],
    frame: SlideFrame,
    *,
    squares: bool,
    raster: RasterOptions,
    make_var_names_unique: bool,
    version: str | None,
) -> tuple[str, gpd.GeoDataFrame | DataArray, AnnData]:
    """Build the target and its linked table from one set of matrix-order coordinates.

    Assign one-based instance IDs to the owned positions. Shapes and
    lazy labels use these same IDs, so linkage needs no pixel reads.
    The physical centres come from the nominal grid pitch in micrometres.
    """
    name = f"square_{size:03d}um"
    rows = positions["array_row"].to_numpy(dtype=np.uint32)
    cols = positions["array_col"].to_numpy(dtype=np.uint32)
    instance_ids = _bin_ids(counts, positions)
    ids = pd.Index(instance_ids)

    if squares:
        target = bin_squares(rows, cols, size, frame, ids)
        identifiers = target.index
    else:
        target = make_bin_labels(frame, rows, cols, shape, size, instance_ids=instance_ids, options=raster)
        identifiers = ids

    table = link_table(
        counts.X,
        positions,
        counts.var,
        name,
        identifiers,
        centres=bin_centers(frame, rows, cols, float(size)),
        position="nominal bin centre",
        counts_path=counts.path,
        version=version,
        make_var_names_unique=make_var_names_unique,
    )
    return name, target, table


def link_table(  # noqa: PLR0913 - Completed expression, annotations, target and calibration.
    counts: csr_array,
    obs: pd.DataFrame,
    var: pd.DataFrame,
    target: str,
    identifiers: pd.Index,
    *,
    centres: NDArray[np.float64] | None,
    position: str,
    pixel_frame: bool = False,
    counts_path: ArtifactFile,
    version: str | None,
    make_var_names_unique: bool,
) -> AnnData:
    """Finalize owned annotations and link rows by instance ID, retaining the supplied coordinate frame."""
    context = ReaderErrorContext("visium_hd", "count matrix", version)
    if make_var_names_unique:
        var.index = make_index_unique(var.index)
    obs["region"] = pd.Categorical.from_codes(np.zeros(len(obs), dtype=np.int8), categories=pd.Index([target]))
    prepare_anndata_dataframe(obs, context=context)
    prepare_anndata_dataframe(var, context=context)
    table = AnnData(counts, obs=obs, var=var)

    if pixel_frame and centres is not None:
        table.obsm["spatial_pixels"] = centres
        pixel_positions: PositionsMetadata = {
            "schema_version": 1,
            "coordinates": {
                "spatial_pixels": {
                    "axes": ["x", "y"],
                    "units": "pixel",
                    "frame": "fullres_pixels",
                    "position": position,
                }
            },
        }
        table.uns[POSITIONS_KEY] = pixel_positions
    elif centres is not None:
        table.obsm["spatial"] = centres
        positions: PositionsMetadata = {
            "schema_version": 1,
            "coordinates": {
                "spatial": {
                    "axes": ["x", "y"],
                    "units": "micrometer",
                    "frame": "global",
                    "position": position,
                    "calibration": {"global": "Space Ranger manufactured bin grid and validated slide fit"},
                }
            },
        }
        table.uns[POSITIONS_KEY] = positions
    return parse_linked_table(
        table,
        TableLinkage((target,), "region", "instance_id"),
        context=context,
        expected_instance_ids={target: identifiers},
        path=counts_path,
    )
