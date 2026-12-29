"""Read the stored CSC buffers and aligned annotations of standalone 10x HDF5 matrices.

Full reads own the sparse buffers and validate feature annotations before
reader-specific selection and column naming. An axes-only read opens just the
feature names and barcodes. Both paths reject embedded NULs in the text they
decode and close the source before returning.

References
----------
- `10x Genomics, Space Ranger HDF5 matrix loader
  <https://github.com/10XGenomics/spaceranger/blob/main/lib/python/cellranger/matrix.py#L1239-L1270>`_
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from scipy.sparse import csr_array

from spatialdata_io.readers._utils.errors import ReaderFormatError, warn_user
from spatialdata_io.readers._utils.table.annotations import contains_nul
from spatialdata_io.readers._utils.table.counts import finalize_count_arrays

if TYPE_CHECKING:
    from collections.abc import Generator

    from pandas.api.extensions import ExtensionArray

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile


# Reserve all three names even on matrices without separate probe IDs.
FEATURE_ID_COLUMNS = ("gene_ids", "probe_ids", "feature_types")
_TEXT_BATCH_SIZE = 262_144
_MODERN_VERSION = 2


def decode_matrix_version(value: object, /) -> int:
    """Decode a declared 10x count matrix schema version independently of the producer release."""
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or value <= 0:
        message = f"Expected a positive integer matrix format version. Found version={value!r}."
        raise ReaderFormatError(message)
    return int(value)


def _local_item(parent: h5py.Group, key: str) -> h5py.Group | h5py.Dataset:
    """Open a child through a hard link in the same HDF5 file."""
    link = parent.get(key, getlink=True)
    if link is None:
        message = f"missing required HDF5 entry {parent.name.rstrip('/')}/{key}"
        raise ValueError(message)
    if not isinstance(link, h5py.HardLink):
        message = f"{parent.name}/{key} must be stored in this HDF5 file"
        raise TypeError(message)
    return parent[key]


def _group(parent: h5py.Group, key: str) -> h5py.Group:
    """Require a locally stored HDF5 group at the named child."""
    group = _local_item(parent, key)
    if not isinstance(group, h5py.Group):
        message = f"{group.name} must be an HDF5 group"
        raise TypeError(message)
    return group


def _vector(item: h5py.Group | h5py.Dataset, *, length: int | None = None) -> h5py.Dataset:
    """Require a self-contained one-dimensional dataset of the expected length."""
    if not isinstance(item, h5py.Dataset) or item.ndim != 1:
        message = f"{item.name} must be a one-dimensional HDF5 dataset"
        raise ValueError(message)
    if length is not None and len(item) != length:
        message = f"10x matrix shape requires {length} entries in {item.name}, found {len(item)}"
        raise ValueError(message)
    if item.is_virtual or item.external:
        message = f"{item.name} must store its data within the count file"
        raise ValueError(message)
    return item


def _text(dataset: h5py.Dataset) -> ExtensionArray:
    """Decode an owned Arrow-backed string vector in bounded batches.

    Remove only trailing fixed-width padding. H5AD variable-length strings
    cannot store an embedded NUL. Empty strings remain valid here because
    readers decide which fields require nonempty identifiers.
    """
    if h5py.check_string_dtype(dataset.dtype) is None:
        message = f"{dataset.name} must contain HDF5 strings"
        raise ValueError(message)

    # Keep only a batch of the original bytes and fixed-width padding alongside
    # the final UTF-8 buffers, even on slides with millions of barcodes.
    chunks = []
    for start in range(0, len(dataset), _TEXT_BATCH_SIZE):
        strings = pa.array(dataset[start : start + _TEXT_BATCH_SIZE], type=pa.large_string())
        if dataset.dtype.kind == "S":
            strings = pc.call_function("utf8_rtrim", [strings], options=pc.TrimOptions("\0"))

        if contains_nul(strings):
            message = f"{dataset.name} contains an embedded NUL"
            raise ValueError(message)

        chunks.append(strings)

    return pd.array(pa.chunked_array(chunks, type=pa.large_string()), dtype=pd.StringDtype(storage="pyarrow"))


def _matrix_group(handle: h5py.File) -> tuple[h5py.Group, bool, int | None]:
    """Select the matrix or legacy genome and check its declared format, if present."""
    declared = handle.attrs.get("version")
    version = None if declared is None else decode_matrix_version(declared)
    modern = "matrix" in handle
    if version in (1, _MODERN_VERSION) and modern != (version == _MODERN_VERSION):
        expected = "a /matrix group" if version == _MODERN_VERSION else "a legacy genome group"
        message = f"10x matrix format version {version} requires {expected}."
        raise ReaderFormatError(message)
    if modern:
        return _group(handle, "matrix"), True, version
    if len(handle) != 1:
        message = "Legacy 10x HDF5 file is empty or contains more than one genome."
        raise ValueError(message)
    return _group(handle, next(iter(handle))), False, version


@contextmanager
def _matrix(path: ArtifactFile) -> Generator[tuple[h5py.Group, bool, int | None]]:
    """Own the HDF5 handle through parsing and report malformed input."""
    try:
        # A sequential pass does not reuse HDF5 chunks between vectors.
        with h5py.File(path, "r", rdcc_nbytes=0) as handle:
            group, modern, version = _matrix_group(handle)
            yield group, modern, version
            if version is not None and version > _MODERN_VERSION:
                layout = "modern" if modern else "legacy single-genome"
                warn_user(f"{path} declares unfamiliar 10x matrix format version {version}. Used the {layout} layout.")
    except ReaderFormatError:
        raise
    except (KeyError, TypeError, ValueError) as error:
        message = f"Expected a well-formed 10x count matrix and aligned annotations. Found {error!s}."
        raise ReaderFormatError(message) from error


def _text_vector(group: h5py.Group, key: str, *, length: int | None = None) -> ExtensionArray:
    """Read a local string dataset aligned to the expected matrix axis length."""
    return _text(_vector(_local_item(group, key), length=length))


def read_10x_h5_axes(path: ArtifactFile, /) -> tuple[pd.Index[str], pd.Index[str], int | None]:
    """Read feature names, barcodes and the declared version without opening expression datasets."""
    with _matrix(path) as (matrix, modern, version):
        names = _text_vector(_group(matrix, "features"), "name") if modern else _text_vector(matrix, "gene_names")
        return pd.Index(names), pd.Index(_text_vector(matrix, "barcodes")), version


def _features(matrix: h5py.Group, *, modern: bool, length: int) -> pd.DataFrame:
    """Read annotations in matrix column order, indexed by source feature name.

    Legacy files store gene IDs separately from names. In a modern probe
    matrix, ``id`` identifies the probe and ``gene_id`` its target. Preserve
    both columns so probes for the same gene remain distinguishable. An
    additional dataset cannot supply or override either identity.
    """
    if not modern:
        return pd.DataFrame(
            {"gene_ids": _text_vector(matrix, "genes", length=length)},
            index=_text_vector(matrix, "gene_names", length=length),
        )

    features = _group(matrix, "features")
    names = _text_vector(features, "name", length=length)
    ids = _text_vector(features, "id", length=length)
    fields: dict[str, ExtensionArray | np.ndarray]
    if "gene_id" in features:
        gene_ids = _text_vector(features, "gene_id", length=length)
        fields = {"gene_ids": gene_ids, "probe_ids": ids}
    else:
        fields = {"gene_ids": ids}
    fields["feature_types"] = _text_vector(features, "feature_type", length=length)

    for name in features:
        if name in {"id", "name", "gene_id", "feature_type", "_all_tag_keys"}:
            continue
        item = _local_item(features, name)
        if not isinstance(item, h5py.Dataset):
            continue
        if name in FEATURE_ID_COLUMNS:
            message = f"feature annotation {name!r} conflicts with a 10x identifier column"
            raise ValueError(message)

        dataset = _vector(item, length=length)
        if h5py.check_string_dtype(dataset.dtype) is not None:
            fields[name] = _text(dataset)
        elif dataset.dtype.kind in "biuf":
            values = dataset[:]
            fields[name] = values if values.dtype.kind == "b" else values.astype(str)
        else:
            message = f"{dataset.name} must store text, boolean or numeric feature annotations"
            raise ValueError(message)

    return pd.DataFrame(fields, index=names, copy=False)


def _h5_counts(source: csr_array) -> csr_array:
    """Sort owned, structurally validated CSR and reject repeated HDF5 entries."""
    source.sort_indices()
    if not source.has_canonical_format:
        message = (
            "Expected at most one stored count per barcode and feature. Found repeated (barcode, feature) entries."
        )
        raise ReaderFormatError(message)
    return finalize_count_arrays((source,))[0]


def read_10x_h5(path: ArtifactFile, /) -> tuple[csr_array, pd.DataFrame, pd.DataFrame, int | None]:
    """Read a modern feature/probe or single-genome legacy matrix.

    Return owned observation-by-feature CSR counts, barcode annotations and
    feature annotations in matrix order and the optional schema version.
    Counts retain source integer precision
    and the source closes before return.
    """
    with _matrix(path) as (matrix, modern, version):
        shape = _vector(_local_item(matrix, "shape"))
        if shape.shape != (2,) or shape.dtype.kind not in "iu":
            message = "10x matrix shape must contain integer feature and barcode counts"
            raise ValueError(message)
        n_features, n_barcodes = map(int, shape[:])

        data, indices, pointers = (_vector(_local_item(matrix, key)) for key in ("data", "indices", "indptr"))
        if data.dtype.kind not in "biuf":
            message = "10x counts require a boolean, integer or real floating dtype."
            raise ValueError(message)
        if indices.dtype.kind not in "iu" or pointers.dtype.kind not in "iu":
            message = "10x matrix indices and pointers must be integers"
            raise ValueError(message)
        if len(pointers) != n_barcodes + 1 or len(indices) != len(data):
            message = "10x matrix sparse buffer lengths disagree with its shape"
            raise ValueError(message)

        var = _features(matrix, modern=modern, length=n_features)
        barcodes = _text_vector(matrix, "barcodes", length=n_barcodes)
        flags = {}
        if "filtered_barcodes" in matrix:
            values = _vector(_local_item(matrix, "filtered_barcodes"), length=n_barcodes)[:]
            if values.dtype.kind not in "bui" or values.min(initial=0) < 0 or values.max(initial=0) > 1:
                message = "filtered_barcodes must contain boolean flags or integer zeros and ones"
                raise ValueError(message)
            flags["filtered_barcodes"] = values.astype(bool, copy=False)
        obs = pd.DataFrame(flags, index=barcodes, copy=False)

        indptr = pointers[:]
        if int(indptr[-1]) != len(data):
            message = "10x matrix pointers must span exactly the stored counts and indices"
            raise ValueError(message)
        if indptr[0] != 0 or np.any(indptr[1:] < indptr[:-1]):
            message = "10x matrix pointers must be nondecreasing from zero"
            raise ValueError(message)

        feature_indices = indices[:]
        if feature_indices.size and (feature_indices.min() < 0 or feature_indices.max() >= n_features):
            message = "10x matrix contains a feature index outside its shape"
            raise ValueError(message)

        # Feature-by-barcode CSC is observation-by-feature CSR. HDF5 converts
        # byte order during the read, including for big-endian source values.
        values = data.astype(data.dtype.newbyteorder("="))[:]
        expression = csr_array((values, feature_indices, indptr), shape=(len(obs), len(var)))
        return _h5_counts(expression), obs, var, version
