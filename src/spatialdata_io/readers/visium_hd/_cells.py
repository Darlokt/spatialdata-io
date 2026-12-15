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
selected cell matrix. Match the original IDs and feature axes before applying
geometry drops. A dropped cell excludes its nuclei, while dropping a nucleus
leaves its cell intact. Unlinked nuclei retain file order and can have owners
outside the filtered cell matrix. Every raw 2 µm barcode must be mapped
exactly once, and the raw and cell matrices must list the same features.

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

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.sparse import csr_array

from spatialdata_io.readers._utils.errors import ReaderErrorContext
from spatialdata_io.readers._utils.table.counts import count_accumulation_dtype, finalize_count_arrays
from spatialdata_io.readers._utils.table.sparse import as_csr_array
from spatialdata_io.readers.visium_hd._counts import read_counts, validate_nucleus_features
from spatialdata_io.readers.visium_hd._geometry import read_boundaries
from spatialdata_io.readers.visium_hd._layout import Cells, CountedNuclei, NucleusBoundaries
from spatialdata_io.readers.visium_hd._schemas import (
    MAPPINGS_SCHEMA,
    open_parquet,
    parse_cell_barcodes,
    validate_mappings,
)
from spatialdata_io.readers.visium_hd._tables import link_table

if TYPE_CHECKING:
    import geopandas as gpd
    from anndata import AnnData
    from numpy.typing import NDArray

    from spatialdata_io.readers._utils.geometry.policy import InvalidGeometryPolicy
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.visium_hd._counts import Counts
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
        raise ReaderErrorContext("visium_hd", "nucleus aggregation", version).error(
            path,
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
        raise context.error(path, found="unknown or repeated 2 µm barcode", expected="one mapping per raw 2 µm bin")
    seen[indices] = True
    return indices


def aggregate_nuclei(
    raw: Counts,
    mapping_file: ArtifactFile,
    population_names: pd.Index[str],
    known_cell_ids: pd.Index,
    *,
    version: str | None,
) -> csr_array:
    """Sum assigned raw bins in retained nucleus order without modifying the raw matrix.

    Every raw barcode must occur once in the mapping. Check assignments
    against all source nucleus IDs, including excluded cells. Only bins
    marked ``in_nucleus`` for a retained cell contribute to its expression.
    """
    context = ReaderErrorContext("visium_hd", "nucleus aggregation", version)
    mapping_context = ReaderErrorContext("visium_hd", "barcode mappings", version)

    source_rows: list[NDArray[np.int64]] = []
    target_rows: list[NDArray[np.int64]] = []
    raw_names = raw.obs.index
    seen = np.zeros(len(raw_names), dtype=np.bool_)
    offset = 0

    with open_parquet(
        mapping_file, MAPPINGS_SCHEMA, context=mapping_context, expected="a readable barcode mappings Parquet file"
    ) as source:
        for batch in source.iter_batches(batch_size=_BATCH_SIZE, columns=MAPPINGS_SCHEMA.names):
            validate_mappings(batch, mapping_file, context=mapping_context)
            barcodes = pd.Index(batch.column("square_002um"), dtype=raw_names.dtype)
            indices = _mapping_rows(barcodes, raw_names, offset, seen, path=mapping_file, context=context)
            offset += len(barcodes)

            members = batch.column("in_nucleus").to_numpy(zero_copy_only=False)
            assigned: pd.Index[str] = pd.Index(batch.column("cell_id"), dtype=population_names.dtype)
            nonnull = assigned.dropna().unique()
            if not pd.Index(parse_cell_barcodes(nonnull, mapping_file, version=version)).isin(known_cell_ids).all():
                raise context.error(
                    mapping_file, found="unknown mapped cell ID", expected="all assigned cells in nucleus geometry"
                )

            # Validate every assignment above, but look up only bins that
            # can contribute. Most sites on a sparse slide have no owner.
            cells = population_names.get_indexer(assigned[members])
            keep = cells >= 0
            source_rows.append(indices[members][keep])
            target_rows.append(cells[keep])

    if not seen.all():
        raise context.error(mapping_file, found="incomplete barcode mappings", expected="one mapping per raw 2 µm bin")

    # Complete coverage of a nonempty raw matrix guarantees at least one batch,
    # even when every batch contributes zero bins.
    rows = np.concatenate(target_rows)
    columns = np.concatenate(source_rows)
    aggregated = _aggregate_counts(raw.X, rows, columns, len(population_names), raw.path, version=version)
    return finalize_count_arrays((aggregated,), context=context, path=raw.path)[0]


def _select_cells(
    cells: BoundaryData, ids: pd.Index, nuclei: BoundaryData | None, policy: InvalidGeometryPolicy
) -> tuple[BoundaryData, NDArray[np.bool_], NDArray[np.bool_] | None]:
    """Select matrix rows and propagate cell drops to nuclei in their original file order."""
    rows = cells.rows_for(ids)
    owners = None if nuclei is None else cells.rows_for(nuclei.shapes.index, nucleus_path=nuclei.path)
    retained = cells.retained(policy)
    selected = retained[rows]
    if not selected.any():
        raise ReaderErrorContext("visium_hd", "segmentation", cells.context.detected_version).error(
            cells.path, found="empty selected population", expected="at least one retained cell"
        )
    return cells.linked(rows[selected]), selected, None if owners is None else retained[owners]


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
        shapes["nucleus_boundaries"] = data.shapes.loc[data.retained(policy)]
        return shapes, tables

    target = source.nuclei
    nuclei = read_boundaries(target.path, frame, kind="nucleus", version=version) if target is not None else None
    population = read_counts(source.counts, version=version)
    population.obs["instance_id"] = parse_cell_barcodes(population.obs.index, source.counts, version=version)
    ids = pd.Index(population.obs["instance_id"])
    nucleus_rows = nuclei.rows_for(ids) if isinstance(target, CountedNuclei) and nuclei is not None else None
    if raw is not None:
        validate_nucleus_features(population, raw, version=version)

    retained_owners = None
    if isinstance(source, Cells):
        cells = read_boundaries(source.boundaries, frame, kind="cell", version=version)
        linked, selected, retained_owners = _select_cells(cells, ids, nuclei, policy)
        shapes["cell_boundaries"] = linked.shapes

        # A second table needs independent annotations. Both tables may finalize their axes in place.
        shared = isinstance(target, CountedNuclei)
        complete = selected.all()
        tables["cell_table"] = link_table(
            population.X if complete else population.X[selected],
            population.obs.loc[selected] if shared or not complete else population.obs,
            population.var.copy() if shared else population.var,
            "cell_boundaries",
            linked.shapes.index,
            centres=linked.centroids,
            position="vendor cell centroid",
            counts_path=source.counts,
            version=version,
            make_var_names_unique=make_var_names_unique,
        )
    if nuclei is None or target is None:
        return shapes, tables

    retained = nuclei.retained(policy)
    if retained_owners is not None:
        retained &= retained_owners
    selected = retained if nucleus_rows is None else retained[nucleus_rows]
    if not selected.any():
        raise nuclei.context.error(
            nuclei.path, found="empty selected population", expected="at least one retained nucleus"
        )
    if isinstance(target, NucleusBoundaries):
        shapes["nucleus_boundaries"] = nuclei.shapes.loc[selected]
        return shapes, tables

    if raw is None or nucleus_rows is None:
        message = "Missing raw native counts or polygon rows for nuclei"
        raise RuntimeError(message)
    linked = nuclei.linked(nucleus_rows[selected])
    shapes["nucleus_boundaries"] = linked.shapes
    obs = population.obs if selected.all() else population.obs.loc[selected]
    counts = aggregate_nuclei(raw, target.mappings, obs.index, nuclei.shapes.index, version=version)
    tables["nucleus_table"] = link_table(
        counts,
        obs,
        population.var,
        "nucleus_boundaries",
        linked.shapes.index,
        centres=linked.centroids,
        position="vendor nucleus centroid",
        counts_path=raw.path,
        version=version,
        make_var_names_unique=make_var_names_unique,
    )
    return shapes, tables
