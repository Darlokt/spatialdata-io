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
point index, shape index or label value. Cell and nucleus tables use the
numeric owner ID from ``cellid_<id:09d>-1``. Tables with nominal centres
or vendor centroids describe them in ``uns["spatialdata_io_positions"]``. Link each
table once against the final target IDs after filtering. Annotation
frames are reader-owned and finalized in place. A missing vendor
centroid leaves both the embedding and its declaration absent.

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

from anndata import AnnData
from anndata.utils import make_index_unique

from spatialdata_io._positions import POSITIONS_KEY
from spatialdata_io.readers._utils.errors import ReaderErrorContext
from spatialdata_io.readers._utils.table.annotations import constant_categorical, prepare_anndata_dataframe
from spatialdata_io.readers._utils.table.linkage import parse_linked_table
from spatialdata_io.readers._utils.table.membership import TableLinkage

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd
    from numpy.typing import NDArray
    from scipy.sparse import csr_array

    from spatialdata_io._positions import FixedFrame, PositionsMetadata
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile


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
    obs["region"] = constant_categorical(target, len(obs))
    prepare_anndata_dataframe(obs, context=context)
    prepare_anndata_dataframe(var, context=context)
    table = AnnData(counts, obs=obs, var=var)

    if centres is not None:
        key = "spatial_pixels" if pixel_frame else "spatial"
        description: FixedFrame = {
            "axes": ["x", "y"],
            "units": "pixel" if pixel_frame else "micrometer",
            "frame": "fullres_pixels" if pixel_frame else "global",
            "position": position,
        }
        if not pixel_frame:
            description["calibration"] = {"global": "Space Ranger manufactured bin grid and validated slide fit"}
        positions: PositionsMetadata = {"schema_version": 1, "coordinates": {key: description}}
        table.obsm[key] = centres
        table.uns[POSITIONS_KEY] = positions

    return parse_linked_table(
        table,
        TableLinkage((target,), "region", "instance_id"),
        context=context,
        expected_instance_ids={target: identifiers},
        path=counts_path,
    )
