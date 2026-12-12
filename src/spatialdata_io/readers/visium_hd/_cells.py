"""Read Space Ranger 4 cell matrices and aggregate raw 2 µm bins into nucleus counts.

Segmentation writes one cell-feature matrix per population::

    segmented_outputs/
    ├── filtered_feature_cell_matrix.h5    # cells passing Space Ranger's filter
    └── raw_feature_cell_matrix.h5         # every segmented cell

Cell barcodes are ``cellid_<id:09d>-1``; the positive integer ``id`` equals the
GeoJSON ``cell_id`` of the cell and nucleus polygons and becomes the table's
``instance_id`` as uint32.

10x writes no nucleus matrix. A nucleus table sums the raw 2 µm counts
(``binned_outputs/square_002um/raw_feature_bc_matrix.h5``) over every 2 µm
square that ``barcode_mappings.parquet`` marks ``in_nucleus`` for a cell,
including squares outside the tissue mask, in the order and population of the
selected cell matrix. Every raw 2 µm barcode must be mapped exactly once, and
the raw and cell matrices must list the same features.

Sums run in float32 when a Python-integer bound (largest decoded count times
the most squares contributing to one nucleus) is at most 2**24, otherwise in
float64 when at most 2**53, so every partial sum of nonnegative integers is
exact; a larger bound raises. The completed counts are stored as float32 when
every nucleus count is at most 2**24, otherwise as float64. Counts stay sparse
throughout.

References
----------
- `10x Genomics, Space Ranger feature-barcode matrices
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/space-ranger-feature-barcode-matrices>`_
- `10x Genomics, Space Ranger segmented outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/segmented-outputs>`_
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.sparse import csr_array

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError, add_reader_context
from spatialdata_io.readers._utils.geometry.policy import invalid_geometry_mask, raise_invalid_geometries
from spatialdata_io.readers._utils.table.counts import count_accumulation_dtype, finalize_count_arrays
from spatialdata_io.readers._utils.table.sparse import as_csr_array
from spatialdata_io.readers.visium_hd._counts import Counts, read_counts
from spatialdata_io.readers.visium_hd._geometry import read_boundaries
from spatialdata_io.readers.visium_hd._layout import Cells, CountedNuclei, NucleusBoundaries
from spatialdata_io.readers.visium_hd._schemas import (
    MAPPINGS_SCHEMA,
    NUCLEUS_FEATURE_COLUMNS,
    parse_cell_barcodes,
    validate_mappings,
    validate_nucleus_feature_columns,
    validate_schema,
)
from spatialdata_io.readers.visium_hd._tables import link_table

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator

    import geopandas as gpd
    from anndata import AnnData
    from numpy.typing import NDArray

    from spatialdata_io.readers._utils.geometry.policy import InvalidGeometryPolicy
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.visium_hd._geometry import BoundaryData
    from spatialdata_io.readers.visium_hd._layout import Segmentation
    from spatialdata_io.readers.visium_hd._transforms import SlideFrame

_BATCH_SIZE = 65_536


def _aggregate_counts(  # noqa: PLR0913, RUF100 - Explicit operands, target size, source and version.
    counts: csr_array,
    rows: NDArray[np.int64],
    columns: NDArray[np.int64],
    observations: int,
    path: ArtifactFile,
    *,
    version: str | None,
) -> csr_array:
    """Sum raw bin rows by nucleus, rejecting bounds that cannot guarantee exact integer sums."""
    if not rows.size:
        return csr_array((observations, counts.shape[1]), dtype=np.float32)

    contributing = np.bincount(rows, minlength=observations)
    bound = int(counts.data.max(initial=0)) * int(contributing.max(initial=0))
    dtype = count_accumulation_dtype(bound)
    if dtype is None:
        raise ReaderFormatError(
            context=ReaderErrorContext("visium_hd", "nucleus aggregation", version),
            path=path,
            found="float64 exact-sum bound exceeds 2**53",
            expected="maximum decoded count times maximum contributing bins at most 2**53",
        )

    # Let SciPy widen values during multiplication. Only narrow a source that
    # would otherwise force wider arithmetic, sharing its immutable structure.
    operand = counts
    if np.result_type(counts.dtype, dtype) != dtype:
        operand = csr_array((counts.data.astype(dtype), counts.indices, counts.indptr), shape=counts.shape, copy=False)
    operator = csr_array((np.ones(rows.size, dtype=dtype), (rows, columns)), shape=(observations, counts.shape[0]))
    aggregated = operator @ operand
    # SciPy sparse products need not have sorted indices, even with canonical inputs.
    return as_csr_array(aggregated)


@contextmanager
def _mapping_batches(path: ArtifactFile, context: ReaderErrorContext) -> Generator[Iterator[pa.RecordBatch]]:
    """Keep the mapping file open only while consuming its projected batches."""
    try:
        with pq.ParquetFile(path) as source:
            validate_schema(source.schema_arrow, MAPPINGS_SCHEMA, path, context=context)
            yield source.iter_batches(batch_size=_BATCH_SIZE, columns=MAPPINGS_SCHEMA.names)
    except pa.ArrowInvalid as error:
        raise ReaderFormatError(
            context=context, path=path, found=str(error), expected="a readable barcode mappings Parquet file"
        ) from error
    except OSError as error:
        add_reader_context(error, context=context, path=path)
        raise


def _mapping_rows(  # noqa: PLR0913 - Batch barcodes, source axis, shared coverage and diagnostics.
    barcodes: pd.Index,
    raw_names: pd.Index,
    offset: int,
    seen: NDArray[np.bool_],
    *,
    path: ArtifactFile,
    context: ReaderErrorContext,
) -> NDArray[np.int64]:
    """Match one mapping batch to raw 2 µm rows and mark them in the shared coverage mask.

    A batch matching the corresponding matrix slice already has distinct
    barcodes. Reordered batches need both an internal duplicate check and
    the cross-batch check against ``seen``.
    """
    end = offset + len(barcodes)
    if raw_names[offset:end].equals(barcodes):
        indices = np.arange(offset, end, dtype=np.int64)
        invalid = seen[offset:end].any()
    else:
        indices = raw_names.get_indexer(barcodes)
        invalid = np.any(indices < 0) or np.unique(indices).size != indices.size or np.any(seen[indices])

    if invalid:
        raise ReaderFormatError(
            context=context,
            path=path,
            found="unknown or repeated 2 µm barcode",
            expected="one mapping per raw 2 µm bin",
        )
    seen[indices] = True
    return indices


def aggregate_nuclei(  # noqa: PLR0913 - Inputs to a single population reduction.
    raw: Counts,
    mapping_file: ArtifactFile,
    population: Counts,
    population_names: pd.Index[str],
    known_cell_ids: pd.Index,
    *,
    version: str | None,
) -> csr_array:
    """Sum assigned raw bins in retained nucleus order without modifying either matrix.

    Every raw barcode must occur once in the mapping. Check assignments
    against all source nucleus IDs, including excluded cells. Only bins
    marked ``in_nucleus`` for a retained cell contribute to its expression.
    """
    context = ReaderErrorContext("visium_hd", "nucleus aggregation", version)
    mapping_context = ReaderErrorContext("visium_hd", "barcode mappings", version)

    cell_var = population.var
    validate_nucleus_feature_columns(cell_var, population.path, context=context)
    counts, obs, var, raw_file = raw.X, raw.obs, raw.var, raw.path
    validate_nucleus_feature_columns(var, raw_file, context=context)
    if any(
        not np.array_equal(var[column].to_numpy(), cell_var[column].to_numpy()) for column in NUCLEUS_FEATURE_COLUMNS
    ):
        raise ReaderFormatError(
            context=context,
            path=raw_file,
            found="different feature IDs/order",
            expected="the same features in raw bins and cell counts",
        )

    source_rows: list[NDArray[np.int64]] = []
    target_rows: list[NDArray[np.int64]] = []
    seen = np.zeros(len(obs), dtype=np.bool_)
    raw_names = obs.index
    offset = 0

    with _mapping_batches(mapping_file, mapping_context) as batches:
        for batch in batches:
            validate_mappings(batch, mapping_file, context=mapping_context)
            barcodes = pd.Index(batch.column("square_002um"), dtype=raw_names.dtype)
            indices = _mapping_rows(barcodes, raw_names, offset, seen, path=mapping_file, context=context)
            offset += len(barcodes)

            members = batch.column("in_nucleus").to_numpy(zero_copy_only=False)
            assigned: pd.Index[str] = pd.Index(batch.column("cell_id"), dtype=population_names.dtype)
            nonnull = assigned.dropna().unique()
            if not pd.Index(parse_cell_barcodes(nonnull, mapping_file, version=version)).isin(known_cell_ids).all():
                raise ReaderFormatError(
                    context=context,
                    path=mapping_file,
                    found="unknown mapped cell ID",
                    expected="all assigned cells in nucleus geometry",
                )

            # Validate every assignment above, but look up only bins that
            # can contribute. Most sites on a sparse slide have no owner.
            cells = population_names.get_indexer(assigned[members])
            keep = cells >= 0
            source_rows.append(indices[members][keep])
            target_rows.append(cells[keep])

    if not seen.all():
        raise ReaderFormatError(
            context=context,
            path=mapping_file,
            found="incomplete barcode mappings",
            expected="one mapping per raw 2 µm bin",
        )

    rows = np.concatenate(target_rows) if target_rows else np.empty(0, dtype=np.int64)
    columns = np.concatenate(source_rows) if source_rows else np.empty(0, dtype=np.int64)
    aggregated = _aggregate_counts(counts, rows, columns, len(population_names), raw_file, version=version)
    return finalize_count_arrays((aggregated,), context=context, path=raw_file)[0]


def _retained(
    data: BoundaryData,
    path: ArtifactFile,
    kind: Literal["cell", "nucleus"],
    policy: InvalidGeometryPolicy,
    version: str | None,
) -> gpd.GeoDataFrame:
    """Apply the geometry policy to a complete source while keeping its original ID index."""
    geometry = data.shapes
    if policy == "keep":
        return geometry
    invalid = invalid_geometry_mask(geometry.geometry.to_numpy())
    context = ReaderErrorContext("visium_hd", f"{kind} boundaries", version)
    if policy == "raise":
        raise_invalid_geometries(invalid, geometry.index, context=context, path=path)
        return geometry
    if invalid.all():
        raise ReaderFormatError(
            context=context, path=path, found="empty boundary selection", expected="at least one retained polygon"
        )
    return geometry.loc[~invalid]


def _check_ids(ids: pd.Index, source: pd.Index, path: ArtifactFile, *, version: str | None, kind: str) -> None:
    """Prove membership on original source IDs before applying drops."""
    missing = ids[~ids.isin(source)]
    if len(missing):
        raise ReaderFormatError(
            context=ReaderErrorContext("visium_hd", "segmentation", version),
            path=path,
            found=f"{kind} IDs absent from polygons: {missing[:5].tolist()}",
            expected="every selected ID in the source geometry",
        )


def _centres(data: BoundaryData, ids: pd.Index) -> NDArray[np.float64] | None:
    """Gather annotated centroids from the corresponding original polygon rows."""
    return None if data.centroids is None else data.centroids[data.shapes.index.get_indexer(ids)]


def _select_nuclei(  # noqa: PLR0913 - Complete source, optional cell selection and policy.
    nuclei: BoundaryData,
    target: CountedNuclei | NucleusBoundaries,
    ids: pd.Index,
    kept: gpd.GeoDataFrame | None,
    *,
    policy: InvalidGeometryPolicy,
    version: str | None,
) -> gpd.GeoDataFrame:
    """Keep source order for standalone shapes and population order for linked nuclei."""
    geometry = _retained(nuclei, target.path, "nucleus", policy, version)
    if kept is not None:
        geometry = geometry.loc[geometry.index.isin(kept.index)]
    if isinstance(target, CountedNuclei):
        ids = ids[ids.isin(geometry.index)]
        geometry = geometry.loc[ids]
    if geometry.empty:
        raise ReaderFormatError(
            context=ReaderErrorContext("visium_hd", "nucleus boundaries", version),
            path=target.path,
            found="empty selected population",
            expected="at least one retained nucleus",
        )
    return geometry


def read_segmentations(  # noqa: PLR0913 - Selected source populations, frame and geometry policy.
    source: Segmentation,
    frame: SlideFrame,
    raw: Counts | None,
    *,
    policy: InvalidGeometryPolicy,
    make_var_names_unique: bool,
    version: str | None,
) -> tuple[dict[str, gpd.GeoDataFrame], dict[str, AnnData]]:
    """Match cell and nucleus polygons to the chosen matrix before applying geometry drops.

    A dropped cell removes its nuclei. Dropping a nucleus leaves the cell
    intact. A standalone nucleus layer keeps file order, while linked shapes
    and their tables follow the retained cell barcodes.
    """
    shapes: dict[str, gpd.GeoDataFrame] = {}
    tables: dict[str, AnnData] = {}
    if isinstance(source, NucleusBoundaries):
        data = read_boundaries(source.path, frame, kind="nucleus", version=version)
        shapes["nucleus_boundaries"] = _retained(data, source.path, "nucleus", policy, version)
        return shapes, tables

    target = source.nuclei
    nuclei = read_boundaries(target.path, frame, kind="nucleus", version=version) if target is not None else None
    population = read_counts(source.counts, version=version)
    population.obs["instance_id"] = parse_cell_barcodes(population.obs.index, source.counts, version=version)
    ids = pd.Index(population.obs["instance_id"])
    if isinstance(target, CountedNuclei) and nuclei is not None:
        _check_ids(ids, nuclei.shapes.index, target.path, version=version, kind="matrix")

    kept = None
    if isinstance(source, Cells):
        cells = read_boundaries(source.boundaries, frame, kind="cell", version=version)
        _check_ids(ids, cells.shapes.index, source.boundaries, version=version, kind="matrix")
        if nuclei is not None and target is not None:
            _check_ids(nuclei.shapes.index, cells.shapes.index, target.path, version=version, kind="nucleus owner")

        kept = _retained(cells, source.boundaries, "cell", policy, version)
        ids = ids[ids.isin(kept.index)]
        if not len(ids):
            raise ReaderFormatError(
                context=ReaderErrorContext("visium_hd", "segmentation", version),
                path=source.boundaries,
                found="empty selected population",
                expected="at least one retained cell",
            )
        geometry = kept.loc[ids]
        shapes["cell_boundaries"] = geometry

        selected = population.obs["instance_id"].isin(ids).to_numpy()
        # Only a second table needs an independent feature axis. Keep the
        # source axes untouched until aggregation has checked their order.
        shared = isinstance(target, CountedNuclei)
        complete = selected.all()
        expression = population.X if complete else population.X[selected]
        tables["cell_table"] = link_table(
            expression,
            population.obs.loc[selected] if shared or not complete else population.obs,
            population.var.copy() if shared else population.var,
            "cell_boundaries",
            geometry.index,
            centres=_centres(cells, ids),
            position="vendor cell centroid",
            counts_path=source.counts,
            version=version,
            make_var_names_unique=make_var_names_unique,
        )
    if nuclei is None or target is None:
        return shapes, tables

    geometry = _select_nuclei(nuclei, target, ids, kept, policy=policy, version=version)
    ids = geometry.index
    shapes["nucleus_boundaries"] = geometry

    if isinstance(target, CountedNuclei):
        if raw is None:
            message = "Missing raw native counts for nuclei"
            raise RuntimeError(message)
        obs = population.obs.loc[population.obs["instance_id"].isin(ids)]
        counts = aggregate_nuclei(raw, target.mappings, population, obs.index, nuclei.shapes.index, version=version)
        tables["nucleus_table"] = link_table(
            counts,
            obs,
            population.var,
            "nucleus_boundaries",
            geometry.index,
            centres=_centres(nuclei, ids),
            position="vendor nucleus centroid",
            counts_path=raw.path,
            version=version,
            make_var_names_unique=make_var_names_unique,
        )
    return shapes, tables
