"""Read one cell-bin GEF into an exact sparse table, cell IDs, centres and contours.

``cellBin/cell`` rows give each cell's ID, centre and span of ``cellBin/cellExp``
records, whose ``geneID`` indexes ``cellBin/gene``. A feature may occur at most
once per cell. Observations keep the source cell order and are named by the
decimal source ID; ``cellTypeID`` and ``clusterID`` become categories. Contours
(``cellBorder``) are read only when polygons are requested.

References
----------
- `SAW 8.2 count outputs
  <https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/analysis/outputs/count-outputs>`_
- `STOmics gene expression format
  <https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/advanced/expression-matrix-format>`_
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
from scipy.sparse import csr_array

from spatialdata_io.readers._utils.errors import ReaderErrorContext
from spatialdata_io.readers._utils.table.counts import finalize_count_arrays
from spatialdata_io.readers._utils.table.sparse import as_csr_array
from spatialdata_io.readers.stereoseq import _schemas
from spatialdata_io.readers.stereoseq._metadata import open_gef
from spatialdata_io.readers.stereoseq._tables import arrow_column, count_table, feature_annotations

if TYPE_CHECKING:
    import anndata as ad
    import h5py
    import numpy.typing as npt

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.stereoseq._metadata import CellSource


@dataclass(frozen=True, slots=True)
class CellCounts:
    """Own native cell counts, source IDs and optional paired contours."""

    source: CellSource
    table: ad.AnnData
    coordinates: npt.NDArray[np.int64]
    cell_ids: npt.NDArray[np.uint64]
    borders: npt.NDArray[np.int16] | None


def _canonical_native(
    counts: npt.NDArray[np.unsignedinteger],
    feature_indices: npt.NDArray[np.int64],
    indptr: npt.NDArray[np.int64],
    features: int,
    path: ArtifactFile,
) -> csr_array:
    """Sort each cell's feature indices and reject repeated native records."""
    matrix = csr_array((counts, feature_indices, indptr), shape=(len(indptr) - 1, features))
    matrix.sort_indices()
    if not matrix.has_canonical_format:
        raise _schemas.schema_error(
            path, "cellExp", found="repeated feature within a cell", expected="unique native cell-feature records"
        )

    return as_csr_array(matrix)


def _read_expression(
    expression: h5py.Dataset,
    exons: h5py.Dataset | None,
    cell_indptr: npt.NDArray[np.int64],
    feature_count: int,
    path: ArtifactFile,
) -> tuple[csr_array, csr_array | None]:
    """Decode cell counts and optional aligned exon counts into exact, canonical CSR arrays.

    Spans are already checked in source cell order. Each feature index
    must occur at most once per cell and refer to a declared gene.
    Unsorted indices are valid. Both sparse outputs keep the same axes
    and use a common precision based on their completed counts.
    """
    # Sparse numerical consumers require native byte order. Assignment converts
    # each bounded source slice directly into its final integer destination.
    counts = np.empty(len(expression), dtype=expression.dtype["count"].newbyteorder("="))
    feature_indices = np.empty(len(expression), dtype=np.int64)
    exon_values = None if exons is None else np.empty(len(expression), dtype=exons.dtype.newbyteorder("="))

    record_bytes = expression.dtype.itemsize + (0 if exons is None else exons.dtype.itemsize)
    records_per_slice = max(1, _schemas.EXPRESSION_BUFFER_BYTES // record_bytes)

    for start in range(0, len(expression), records_per_slice):
        stop = min(start + records_per_slice, len(expression))
        block = expression[start:stop]
        counts[start:stop] = block["count"]
        feature_indices[start:stop] = block["geneID"]

        if np.any(feature_indices[start:stop] >= feature_count):
            raise _schemas.schema_error(
                path, expression.name, found="out-of-range feature index", expected=f"indices below {feature_count}"
            )
        if exons is not None and exon_values is not None:
            exon_values[start:stop] = exons[start:stop]

    # Each layer owns index buffers before sorting: counts and exons may arrive
    # unsorted, and mutating a shared index would break the other layer's values.
    exon_indices = None if exon_values is None else feature_indices.copy()
    matrix = _canonical_native(counts, feature_indices, cell_indptr, feature_count, path)
    exon_matrix = None
    if exon_values is not None and exon_indices is not None:
        exon_matrix = csr_array((exon_values, exon_indices, cell_indptr.copy()), shape=matrix.shape)
        exon_matrix.sort_indices()
        exon_matrix = as_csr_array(exon_matrix)

    completed = finalize_count_arrays(
        (matrix,) if exon_matrix is None else (matrix, exon_matrix),
        context=ReaderErrorContext("stereoseq", "cell counts"),
        path=path,
    )
    return completed[0], None if exon_matrix is None else completed[1]


def _read_cells(handle: h5py.File, source: CellSource) -> CellCounts:
    """Read a cell population in GEF row order from the caller's open file.

    Each expression span belongs to a row of ``cell``, even if the source
    cell IDs are sparse or out of order. Keep native centres and optional
    border offsets aligned with those rows for later geometry construction.
    """
    path = source.file
    group = _schemas.require_group(handle, "cellBin", path)
    cells_dataset = _schemas.require_dataset(group, "cell", path)
    genes_dataset = _schemas.require_dataset(group, "gene", path)
    expression = _schemas.require_dataset(group, "cellExp", path)
    exons = _schemas.optional_counts(group, "cellExpExon", len(expression), path)

    # Named dtypes were validated before materializing required cell/feature metadata.
    cells = cast("npt.NDArray[np.void]", cells_dataset[:])
    genes = cast("npt.NDArray[np.void]", genes_dataset[:])
    cell_indptr = _schemas.validate_spans(
        cells["offset"], cells["geneCount"], len(expression), path, cells_dataset.name
    )
    ids = cells["id"].astype(np.uint64)
    if len(np.unique(ids)) != len(ids):
        raise _schemas.schema_error(
            path, cells_dataset.name, found="duplicate cell IDs", expected="unique source cell IDs"
        )

    coordinates = np.stack((cells["x"], cells["y"]), axis=1, dtype=np.int64)

    # Native IDs establish the observation order for both the table and contours.
    observations = pd.DataFrame(index=pd.Index([str(identity) for identity in ids]))
    for name in source.columns:
        observations[name] = (
            pd.Categorical(cells[name].astype(cells.dtype[name].newbyteorder("="), copy=False))
            if name in {"cellTypeID", "clusterID"}
            else arrow_column(cells[name])
        )
    annotations = feature_annotations(genes, source.features, path)

    for name, frame in (("cellExon", observations), ("geneExon", annotations)):
        summary = _schemas.optional_counts(group, name, len(frame), path)
        if summary is not None:
            frame[name] = arrow_column(summary[:])

    matrix, exon_matrix = _read_expression(expression, exons, cell_indptr, len(genes), path)
    table = count_table(observations, annotations, matrix, exon_matrix, source.grid)
    names = _schemas.cell_type_names(group, path)
    if names is not None:
        table.uns["stereoseq"]["cell_type_names"] = _schemas.decode_strings(names[:], path, names.name)

    borders = None
    if source.borders:
        offsets = _schemas.require_dataset(group, "cellBorder", path, ndim=3)
        borders = cast("npt.NDArray[np.int16]", offsets[:])
    return CellCounts(source, table, coordinates, ids, borders)


def read_cells(source: CellSource) -> CellCounts:
    """Return one independent cell population with optional contour offsets in the same row order."""
    with open_gef(source) as (handle, _):
        return _read_cells(handle, source)
