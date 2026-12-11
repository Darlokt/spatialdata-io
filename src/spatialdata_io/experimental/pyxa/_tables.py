"""Read Pyxa counts, align cell annotations and link expression to 3D centroids.

In ``cell_by_gene_v<N>.csv``, each row is one literal ``cell_id`` and the other
columns are the ordered panel, including controls. Parse the wide records in
1 MiB Arrow blocks as uint64 counts, convert each block to canonical CSR,
then stack once. The shared count converter selects float32 or float64
storage without rounding integer counts. Zero-count rows remain in the table.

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
cells. Primary positions and volume always come from cell metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
from anndata import AnnData
from scipy import sparse
from spatialdata.models import PointsModel
from spatialdata.transformations import Identity

from spatialdata_io._positions import POSITIONS_KEY, PositionsMetadata
from spatialdata_io.experimental.pyxa._schemas import (
    CELL_ID,
    MICRON_COLUMNS,
    STRING_DTYPE,
    UMAP_COLUMNS,
    cell_annotations,
    cell_index,
)
from spatialdata_io.readers._utils.csv.header import csv_errors
from spatialdata_io.readers._utils.csv.streams import open_csv_stream
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.table.annotations import prepare_anndata_dataframe
from spatialdata_io.readers._utils.table.counts import count_batch_to_csr
from spatialdata_io.readers._utils.table.linkage import parse_linked_table
from spatialdata_io.readers._utils.table.membership import TableLinkage

if TYPE_CHECKING:
    import dask.dataframe as dd
    from numpy.typing import NDArray

    from spatialdata_io.experimental.pyxa._schemas import TabularSource

CENTROIDS = "cell_centroids"
# Each CSV record must fit one block. The typed uint64 values in an Arrow batch
# can take up to eight times the byte block target before the tensor and CSR.
_COUNT_BATCH_BYTES = 1024 * 1024
_MAX_LABEL_ID = np.iinfo(np.uint32).max


@dataclass(frozen=True, slots=True)
class Cells:
    """Linked expression, centroid points, and the owned source metadata and panel."""

    table: AnnData
    centroids: dd.DataFrame
    metadata: pd.DataFrame
    features: tuple[str, ...]
    instance_ids: pd.Index


def _read_counts(source: TabularSource) -> tuple[sparse.csr_array, pd.Index]:
    """Stream Arrow uint64 batches and assemble exact floating counts in CSR order."""
    identifiers: list[pa.Array] = []
    blocks: list[sparse.csr_array] = []
    with (
        open_csv_stream(source.path, context=source.context, compressed=False) as handle,
        csv_errors(context=source.context, path=source.path),
        pacsv.open_csv(
            handle,
            read_options=pacsv.ReadOptions(
                block_size=_COUNT_BATCH_BYTES, use_threads=False, column_names=list(source.header), skip_rows=1
            ),
            parse_options=pacsv.ParseOptions(newlines_in_values=True),
            convert_options=pacsv.ConvertOptions(
                column_types=source.schema,
                include_columns=source.schema.names,
                null_values=[],
                strings_can_be_null=False,
            ),
        ) as reader,
    ):
        for batch in reader:
            identifiers.append(batch.column(0))
            counts = batch.select(range(1, batch.num_columns))
            blocks.append(count_batch_to_csr(counts, path=source.path, context=source.context))

    if not blocks:
        raise ReaderFormatError(
            context=source.context, path=source.path, found="no count rows", expected="at least one cell"
        )
    index = cell_index(pa.chunked_array(identifiers, type=pa.string()), source.path, source.context)
    return (blocks[0] if len(blocks) == 1 else sparse.vstack(blocks, format="csr")), index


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


def _read_cell_metadata(source: TabularSource) -> pd.DataFrame:
    """Read indexed, typed cell metadata in its own record order."""
    metadata = _read_annotations(source)
    if metadata.empty:
        raise ReaderFormatError(
            context=source.context, path=source.path, found="no cell metadata rows", expected="at least one cell"
        )
    return metadata


def _read_studio(source: TabularSource, cell_ids: pd.Index) -> tuple[pd.Categorical, NDArray[np.float64]]:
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


def read_cells(
    counts: TabularSource, metadata: TabularSource, studio: TabularSource | None = None, *, with_label_ids: bool = False
) -> Cells:
    """Build the CSR table and link it to independent metadata XYZ points."""
    expression, cell_ids = _read_counts(counts)
    source_metadata = _read_cell_metadata(metadata)
    metadata_ids = source_metadata.index
    order = None if metadata_ids.equals(cell_ids) else metadata_ids.get_indexer(cell_ids)
    if len(metadata_ids) != len(cell_ids) or (order is not None and (order < 0).any()):
        raise ReaderFormatError(
            context=metadata.context,
            path=metadata.path,
            found="different count and metadata cell populations",
            expected="the same cell IDs in both artifacts",
        )

    # Centroids retain metadata order. Only the table annotations and its
    # accompanying XY positions follow the count rows.
    xyz = source_metadata[list(MICRON_COLUMNS)].to_numpy(dtype=np.float64)
    observations = source_metadata.drop(columns=list(MICRON_COLUMNS[:2]))
    xy = xyz[:, :2]
    if order is not None:
        observations = observations.iloc[order]
        xy = xy[order]
    observations[CELL_ID] = pd.Series(cell_ids, index=cell_ids, dtype=STRING_DTYPE)
    observations["region"] = pd.Series(CENTROIDS, index=cell_ids, dtype="category")
    instance_ids = metadata_ids
    if with_label_ids:
        if len(metadata_ids) > _MAX_LABEL_ID:
            raise ReaderFormatError(
                context=metadata.context,
                path=metadata.path,
                found=f"{len(metadata_ids)} cells",
                expected="at most 2**32 - 1 cells for positive uint32 labels",
            )
        instance_ids = metadata_ids.sort_values()
        observations["label_id"] = instance_ids.get_indexer(cell_ids).astype(np.uint32) + np.uint32(1)
    obsm = {"spatial": xy}
    if studio is not None:
        observations["Cluster"], obsm["X_umap"] = _read_studio(studio, cell_ids)

    features = tuple(counts.schema.names[1:])
    table_context = ReaderErrorContext("pyxa", "cell table", counts.context.detected_version)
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

    centroids = PointsModel.parse(
        xyz, annotation=pd.DataFrame(index=metadata_ids), sort=False, transformations={"global": Identity()}
    )
    linked = parse_linked_table(
        table,
        TableLinkage((CENTROIDS,), "region", CELL_ID),
        expected_instance_ids={CENTROIDS: metadata_ids},
        context=table_context,
        path=metadata.path,
    )
    return Cells(linked, centroids, source_metadata, features, instance_ids)
