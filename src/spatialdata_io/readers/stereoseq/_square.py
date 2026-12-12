"""Read selected square bins of one GEF into exact sparse tables.

Expression records of ``geneExp/bin<N>/expression`` are grouped by feature
(spans given by ``gene.offset`` and ``gene.count``) and read in slices of about
8 MiB. Each distinct ``(x, y)`` becomes one observation, numbered in order of
first occurrence; records of the same position and feature are summed, because
bin-1 files may repeat them while coarser producer bins already sum them
(geftools ``bin_task.cpp``). Sums use float32 or float64 only when every partial
sum is exactly representable; otherwise exact integers are summed first.

References
----------
- `SAW 8.2 count outputs
  <https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/analysis/outputs/count-outputs>`_
- `STOmics gene expression format
  <https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/advanced/expression-matrix-format>`_
- `STOmics bin aggregation
  <https://github.com/STOmics/geftools/blob/91998d84dd7a2f311304aca7f44122512bce8eae/bin_task.cpp#L11-L76>`_
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
from scipy.sparse import csc_array

from spatialdata_io.readers._utils.errors import ReaderErrorContext
from spatialdata_io.readers._utils.table.counts import count_accumulation_dtype, finalize_count_arrays
from spatialdata_io.readers._utils.table.sparse import as_csr_array
from spatialdata_io.readers.stereoseq import _schemas
from spatialdata_io.readers.stereoseq._metadata import open_gef
from spatialdata_io.readers.stereoseq._tables import count_table, feature_annotations

if TYPE_CHECKING:
    import anndata as ad
    import h5py
    import numpy.typing as npt
    from scipy.sparse import csr_array

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.stereoseq._metadata import SquareSource, StoredBin


@dataclass(frozen=True, slots=True)
class SquareCounts:
    """One table at a stored bin size and the corresponding native grid sites."""

    source: SquareSource
    bin_size: int
    table: ad.AnnData
    coordinates: npt.NDArray[np.int64]


def _aggregate_counts(
    values: npt.NDArray[np.unsignedinteger],
    observation_indices: npt.NDArray[np.int64],
    feature_indptr: npt.NDArray[np.int64],
    observations: int,
    path: ArtifactFile,
) -> csr_array:
    """Use floating addition only when every nonnegative partial sum is exact.

    Repeated site-feature records contribute to a single count. If the
    largest feature span and record value cannot establish a safe floating
    dtype, retain integers until the completed sums are known.
    """
    # Native GEF records are grouped by gene, so CSC directly expresses their
    # spans without allocating a feature index for every expression record.
    maximum_records = int(np.diff(feature_indptr).max(initial=0))
    bound = int(values.max(initial=0)) * maximum_records
    shape = (observations, len(feature_indptr) - 1)
    dtype = count_accumulation_dtype(bound)
    if dtype is not None:
        return as_csr_array(
            csc_array((values.astype(dtype, copy=False), observation_indices, feature_indptr), shape=shape)
        )

    # Exceptional wide inputs retain exact integers until completed coordinate
    # sums are known. The shared fallback never rounds source integers first.
    try:
        return as_csr_array(csc_array((values, observation_indices, feature_indptr), shape=shape))
    except ValueError as error:
        raise _schemas.schema_error(
            path, "square count aggregation", found=str(error), expected="lossless completed sums"
        ) from error


def _coordinate_rows(coordinates: npt.NDArray[np.int64]) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Assign first-occurrence IDs with a lossless fixed-width coordinate key."""
    # Each source axis was validated as one int32 or uint32 dtype. Reducing
    # that axis modulo 2**32 is therefore injective, including negative int32
    # and uint32 boundary coordinates. Return the original int64 coordinates.
    keys = coordinates[:, 0].astype(np.uint64)
    keys <<= 32
    keys |= coordinates[:, 1].astype(np.uint32)

    # Unsorted factorization numbers keys in order of first appearance, so a
    # record starts a new row exactly where the running maximum code grows.
    codes, _ = pd.factorize(keys, sort=False)
    first = np.flatnonzero(np.diff(np.maximum.accumulate(codes), prepend=-1))
    return coordinates[first], codes.astype(np.int64, copy=False)


def _read_records(
    expression: h5py.Dataset,
    exons: h5py.Dataset | None,
) -> tuple[
    npt.NDArray[np.int64],
    npt.NDArray[np.unsignedinteger],
    npt.NDArray[np.unsignedinteger] | None,
]:
    """Read square records in byte-bounded slices into numerical buffers."""
    coordinates = np.empty((len(expression), 2), dtype=np.int64)
    # The exact-integer fallback also reaches SciPy, which needs native byte
    # order. Convert source slices into native destinations without a full copy.
    counts = np.empty(len(expression), dtype=expression.dtype["count"].newbyteorder("="))
    exon_counts = None if exons is None else np.empty(len(expression), dtype=exons.dtype.newbyteorder("="))

    record_bytes = expression.dtype.itemsize + (0 if exons is None else exons.dtype.itemsize)
    records_per_slice = max(1, _schemas.EXPRESSION_BUFFER_BYTES // record_bytes)
    for start in range(0, len(expression), records_per_slice):
        stop = min(start + records_per_slice, len(expression))
        block = expression[start:stop]
        coordinates[start:stop, 0] = block["x"]
        coordinates[start:stop, 1] = block["y"]
        counts[start:stop] = block["count"]

        if exons is not None and exon_counts is not None:
            exon_counts[start:stop] = exons[start:stop]

    return coordinates, counts, exon_counts


def _read_bin(group: h5py.Group, source: SquareSource, stored: StoredBin) -> SquareCounts:
    """Decode only this validated bin in source feature order."""
    path = source.file
    schema = stored.features
    genes = _schemas.require_dataset(group, "gene", path)
    expression = _schemas.require_dataset(group, "expression", path)
    # h5py returns unparameterized arrays; the validated compound dtype supplies
    # the named structured-array contract used below.
    features = cast("npt.NDArray[np.void]", genes[:])
    indptr = _schemas.validate_spans(features["offset"], features[schema.count], len(expression), path, genes.name)
    annotations = feature_annotations(features, schema, path)
    exons = _schemas.optional_counts(group, "exon", len(expression), path)

    coordinates, counts, exon_counts = _read_records(expression, exons)

    coordinates, observation_indices = _coordinate_rows(coordinates)
    matrix = _aggregate_counts(counts, observation_indices, indptr, len(coordinates), path)
    matrices = (matrix,)
    if exon_counts is not None:
        matrices += (_aggregate_counts(exon_counts, observation_indices, indptr, len(coordinates), path),)
    completed = finalize_count_arrays(
        matrices, context=ReaderErrorContext("stereoseq", f"square bin{stored.size} counts", source.version), path=path
    )

    obs = pd.DataFrame(index=pd.Index([str(row) for row in range(len(coordinates))]))
    table = count_table(obs, annotations, completed[0], completed[1] if exon_counts is not None else None, source.grid)
    return SquareCounts(source, stored.size, table, coordinates)


def read_square(source: SquareSource) -> tuple[SquareCounts, ...]:
    """Read only stored bin sizes and return independent populations in ascending size order."""
    with open_gef(source) as (handle, _):
        group = _schemas.require_group(handle, "geneExp", source.file)
        return tuple(
            _read_bin(_schemas.require_group(group, stored.group, source.file), source, stored)
            for stored in source.bins
        )
