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

from spatialdata_io._positions import POSITIONS_KEY, PositionsMetadata
from spatialdata_io.experimental.pyxa._schemas import (
    CELL_ID,
    MICRON_COLUMNS,
    STRING_DTYPE,
    UMAP_COLUMNS,
    cell_annotations,
)
from spatialdata_io.readers._utils.csv.header import csv_errors
from spatialdata_io.readers._utils.csv.streams import open_csv_stream
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.table.annotations import prepare_anndata_dataframe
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
    context = source.context
    with (
        open_csv_stream(source.path, context=context, compressed=False) as handle,
        csv_errors(context=context, path=source.path),
    ):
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
    return cell_annotations(table, source.path, context)


def read_metadata(source: TabularSource) -> pd.DataFrame:
    """Read indexed, typed cell metadata in its own record order."""
    metadata = _read_annotations(source)
    if metadata.index.empty:
        raise ReaderFormatError(
            context=source.context, path=source.path, found="no cell metadata rows", expected="at least one cell"
        )
    return metadata


def read_studio(source: TabularSource, cell_ids: pd.Index) -> tuple[pd.Categorical, NDArray[np.float64]]:
    """Validate the Studio subset and align lexical clusters and XYZ UMAP to count order."""
    studio = _read_annotations(source)
    foreign = studio.index.difference(cell_ids, sort=False)
    if len(foreign):
        raise ReaderFormatError(
            context=source.context,
            path=source.path,
            found=f"Studio cell IDs absent from counts {foreign[:5].tolist()!r}",
            expected="a subset of the counted cells",
        )
    # AnnData persists pandas ArrowStringArray categories, while generic Arrow
    # categories are unsupported. Take categories in Studio source order.
    categories = pd.Index(studio["Cluster"].unique(), dtype=pd.StringDtype(storage="pyarrow"))
    aligned = studio.reindex(cell_ids)
    return (
        pd.Categorical(aligned["Cluster"], categories=categories),
        aligned[list(UMAP_COLUMNS)].to_numpy(dtype=np.float64, na_value=np.nan),
    )


def label_ranks(metadata_ids: pd.Index, source: TabularSource) -> NDArray[np.uint32]:
    """Return one-based ranks of sorted cell IDs in the original metadata row order."""
    if len(metadata_ids) > _MAX_LABEL_ID:
        raise ReaderFormatError(
            context=source.context,
            path=source.path,
            found=f"{len(metadata_ids)} cells",
            expected="at most 2**32 - 1 cells for positive uint32 labels",
        )
    return metadata_ids.sort_values().get_indexer(metadata_ids).astype(np.uint32) + np.uint32(1)


def align_cells(metadata_ids: pd.Index, cell_ids: pd.Index, metadata: TabularSource) -> NDArray[np.intp] | None:
    """Return metadata row positions in count order, or ``None`` if already aligned."""
    if metadata_ids.equals(cell_ids):
        return None
    order = metadata_ids.get_indexer(cell_ids)
    if len(metadata_ids) != len(cell_ids) or (order < 0).any():
        raise ReaderFormatError(
            context=metadata.context,
            path=metadata.path,
            found="different count and metadata cell populations",
            expected="the same cell IDs in both artifacts",
        )

    return order


def build_cells(  # noqa: PLR0913 - expression, aligned annotations and the independent centroid target.
    expression: sparse.csr_array,
    features: tuple[str, ...],
    source_metadata: pd.DataFrame,
    metadata: TabularSource,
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
    observations["region"] = pd.Series(CENTROIDS, index=cell_ids, dtype="category")
    if ranks is not None:
        observations["label_id"] = ranks if order is None else ranks[order]
    obsm = {"spatial": xy}
    if studio is not None:
        observations["Cluster"], obsm["X_umap"] = studio

    table_context = ReaderErrorContext("pyxa", "cell table", metadata.context.detected_version)
    table = AnnData(
        X=expression,
        obs=prepare_anndata_dataframe(observations, context=table_context),
        var=prepare_anndata_dataframe(pd.DataFrame(index=pd.Index(features)), context=table_context),
    )
    for name, coordinates in obsm.items():
        table.obsm[name] = coordinates

    position_metadata: PositionsMetadata = {
        "schema_version": 1,
        "coordinates": {
            "spatial": {
                "axes": ["x", "y"],
                "units": "micrometer",
                "frame": "global",
                "position": "vendor cell centroid",
                "calibration": {"global": "Pyxa cell_metadata X_um and Y_um in micrometres"},
            },
        },
    }
    table.uns[POSITIONS_KEY] = position_metadata

    linked = parse_linked_table(
        table,
        TableLinkage((CENTROIDS,), "region", CELL_ID),
        expected_instance_ids={CENTROIDS: metadata_ids},
        context=table_context,
        path=metadata.path,
    )
    return linked, centroids
