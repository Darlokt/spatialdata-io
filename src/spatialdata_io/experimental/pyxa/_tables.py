"""Align cell annotations and link expression to 3D centroids.

``cell_metadata_v<N>.csv`` supplies a unique, independently indexed XYZ point
in global micrometres per cell. Counts and metadata must describe the same
population, but can order it differently. The table follows the count rows,
keeps pixel coordinates and physical Z in ``obs``, and declares physical XY in
``obsm["spatial"]``. The SpatialData instance key is the source ``cell_id`` and
the region is always ``cell_centroids``.

With voxel labels, each cell also receives its one-based lexicographic
rank in ``obs["label_id"]``, including cells outside the sampled volume.

The optional Studio CSV may describe a subset. Its lexical ``Cluster`` and
three UMAP components align by ID, leaving missing values for excluded
cells. Categories follow first appearance in the Studio report. Primary
positions and volume always come from cell metadata.

References
----------
https://huggingface.co/datasets/Stellaromics/demo
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow.csv as pacsv
from anndata import AnnData
from spatialdata.models import PointsModel
from spatialdata.transformations import Identity

from spatialdata_io._positions import FixedFrame, set_position_metadata
from spatialdata_io.experimental.pyxa._schemas import (
    CELL_ID,
    MICRON_COLUMNS,
    STRING_DTYPE,
    UMAP_COLUMNS,
    cell_annotations,
)
from spatialdata_io.readers._utils.csv.streams import open_csv_stream
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.table.annotations import constant_categorical, prepare_anndata_dataframe
from spatialdata_io.readers._utils.table.linkage import parse_linked_table
from spatialdata_io.readers._utils.table.membership import TableLinkage

if TYPE_CHECKING:
    import dask.dataframe as dd
    from numpy.typing import NDArray
    from scipy import sparse

    from spatialdata_io.experimental.pyxa._schemas import TabularSource

CENTROIDS = "cell_centroids"
_MAX_LABEL_ID = np.iinfo(np.uint32).max


def _read_annotations(source: TabularSource) -> pd.DataFrame:
    """Read primary metadata or Studio with the selected schema."""
    with open_csv_stream(source.path) as handle:
        table = pacsv.read_csv(
            handle,
            read_options=pacsv.ReadOptions(column_names=list(source.header), skip_rows=1),
            parse_options=pacsv.ParseOptions(newlines_in_values=True),
            convert_options=pacsv.ConvertOptions(
                column_types=source.schema,
                include_columns=source.schema.names,
                null_values=[],
                strings_can_be_null=False,
            ),
        )
    return cell_annotations(table)


def read_metadata(source: TabularSource) -> pd.DataFrame:
    """Read indexed, typed cell metadata in its own record order."""
    metadata = _read_annotations(source)
    if metadata.index.empty:
        message = "Expected at least one cell. Found no cell metadata rows."
        raise ReaderFormatError(message)
    return metadata


def read_studio(source: TabularSource, cell_ids: pd.Index) -> tuple[pd.Categorical, NDArray[np.float64]]:
    """Validate the Studio subset and align lexical clusters and XYZ UMAP to count order."""
    studio = _read_annotations(source)
    foreign = studio.index.difference(cell_ids, sort=False)
    if len(foreign):
        message = (
            f"Expected a subset of the counted cells. "
            f"Found Studio cell IDs absent from counts {foreign[:5].tolist()!r}."
        )
        raise ReaderFormatError(message)
    # AnnData persists pandas ArrowStringArray categories, while generic Arrow
    # categories are unsupported. Take categories in Studio source order.
    categories = pd.Index(studio["Cluster"].unique(), dtype=pd.StringDtype(storage="pyarrow"))
    aligned = studio.reindex(cell_ids)
    return (
        pd.Categorical(aligned["Cluster"], categories=categories),
        aligned[list(UMAP_COLUMNS)].to_numpy(dtype=np.float64, na_value=np.nan),
    )


def label_ranks(metadata_ids: pd.Index) -> NDArray[np.uint32]:
    """Return one-based ranks of sorted cell IDs in the original metadata row order."""
    if len(metadata_ids) > _MAX_LABEL_ID:
        message = f"Expected at most 2**32 - 1 cells for positive uint32 labels. Found {len(metadata_ids)} cells."
        raise ReaderFormatError(message)
    return metadata_ids.sort_values().get_indexer(metadata_ids).astype(np.uint32) + np.uint32(1)


def align_cells(metadata_ids: pd.Index, cell_ids: pd.Index) -> NDArray[np.intp] | None:
    """Return metadata row positions in count order, or ``None`` if already aligned."""
    if metadata_ids.equals(cell_ids):
        return None
    order = metadata_ids.get_indexer(cell_ids)
    if len(metadata_ids) != len(cell_ids) or (order < 0).any():
        message = "Expected the same cell IDs in both artifacts. Found different count and metadata cell populations."
        raise ReaderFormatError(message)

    return order


def build_cells(  # noqa: PLR0913 - expression, aligned annotations and the independent centroid target.
    expression: sparse.csr_array,
    features: tuple[str, ...],
    source_metadata: pd.DataFrame,
    *,
    order: NDArray[np.intp] | None,
    studio: tuple[pd.Categorical, NDArray[np.float64]] | None,
    ranks: NDArray[np.uint32] | None,
) -> tuple[AnnData, dd.DataFrame]:
    """Keep centroids in metadata order and link the count-ordered table by literal cell ID.

    The centroids retain physical XYZ. Reorder physical XY and optional
    label ranks with the metadata annotations for the table. Studio rows
    are already aligned to counts. A label rank is a lookup value and
    never replaces the centroid instance key.
    """
    metadata_ids = source_metadata.index
    xyz = source_metadata[list(MICRON_COLUMNS)].to_numpy(dtype=np.float64)
    centroids = PointsModel.parse(
        xyz, annotation=pd.DataFrame(index=metadata_ids), sort=False, transformations={"global": Identity()}
    )

    observations = source_metadata.drop(columns=list(MICRON_COLUMNS[:2]))
    xy = xyz[:, :2]
    if order is not None:
        observations = observations.iloc[order]
        xy = xy[order]

    cell_ids = observations.index
    observations[CELL_ID] = pd.Series(cell_ids, index=cell_ids, dtype=STRING_DTYPE)
    observations["region"] = constant_categorical(CENTROIDS, len(cell_ids))
    if ranks is not None:
        observations["label_id"] = ranks if order is None else ranks[order]
    obsm = {"spatial": xy}
    if studio is not None:
        observations["Cluster"], obsm["X_umap"] = studio

    table = AnnData(
        X=expression,
        obs=prepare_anndata_dataframe(observations),
        var=prepare_anndata_dataframe(pd.DataFrame(index=pd.Index(features))),
    )
    for name, coordinates in obsm.items():
        table.obsm[name] = coordinates

    description: FixedFrame = {
        "axes": ["x", "y"],
        "units": "micrometer",
        "frame": "global",
        "position": "vendor cell centroid",
        "calibration": {"global": "Pyxa cell_metadata X_um and Y_um in micrometres"},
    }
    set_position_metadata(table, {"spatial": description})

    linked = parse_linked_table(
        table,
        TableLinkage((CENTROIDS,), "region", CELL_ID),
        expected_instance_ids={CENTROIDS: metadata_ids},
    )
    return linked, centroids
