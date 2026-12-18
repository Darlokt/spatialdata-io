"""Decode one selected Space Ranger HD count matrix and check its role.

A filtered feature matrix describes tissue-associated bins. Raw features
may include background. Raw probes use probe IDs as the feature axis and
retain both filtering flags. The matrix role follows the selected artifact.
A raw native matrix can supply both a bin table and nucleus aggregation.
Keep its components together until all consumers have read them. Preserve
the original genome column on both sides of the aggregation comparison,
even when another tag differs only in case.

References
----------
- `10x Genomics, Space Ranger feature-barcode matrices
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/space-ranger-feature-barcode-matrices>`_
- `10x Genomics, Space Ranger segmented outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/segmented-outputs>`_
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from spatialdata_io.readers._utils.counts.h5 import FEATURE_ID_COLUMNS, read_10x_h5
from spatialdata_io.readers._utils.errors import ReaderErrorContext
from spatialdata_io.readers._utils.names import sanitize_column_names
from spatialdata_io.readers.visium_hd._schemas import NUCLEUS_FEATURE_COLUMNS, validate_features

if TYPE_CHECKING:
    from scipy.sparse import csr_array

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.visium_hd._layout import BinCounts, BinMatrix


@dataclass(frozen=True, slots=True)
class Counts:
    """Owned CSR and eager axes in original matrix order."""

    path: ArtifactFile
    X: csr_array
    obs: pd.DataFrame
    var: pd.DataFrame


def read_counts(path: ArtifactFile, *, version: str | None, role: BinCounts | Literal["cell"] = "cell") -> Counts:
    """Read nonempty counts with unique barcodes, indexing raw probes by their stable IDs.

    Check source names and flags before repairing extra tags. Only nucleus
    aggregation requires a genome, but its inputs can also be returned as tables.
    """
    probe_counts = role == "raw_probe"
    context = ReaderErrorContext("visium_hd", "raw probe count matrix" if probe_counts else "count matrix", version)
    counts, obs, var = read_10x_h5(path, context=context)
    if not len(obs) or not len(var):
        raise context.error(
            path, found=f"matrix dimensions {counts.shape}", expected="positive observation and feature dimensions"
        )
    # Strict bytewise order proves uniqueness on raw grids without a Python
    # string hash table. Unordered populations still get exact duplicate checks.
    names = obs.index
    if not (names[1:] > names[:-1]).all() and not names.is_unique:
        raise context.error(path, found="duplicate barcodes", expected="unique barcodes")

    validate_features(obs, var, path, context=context, probes=probe_counts)
    reserved: tuple[str, ...] = FEATURE_ID_COLUMNS
    if probe_counts:
        var["probe_name"] = var.index
        var.index = pd.Index(var["probe_ids"].array)
        reserved += ("probe_name", "filtered_probes")
    elif role in {"cell", "raw"}:
        reserved += ("genome",)

    var.columns = sanitize_column_names(list(var.columns), source="visium_hd: feature annotations", reserved=reserved)
    return Counts(path, counts, obs, var)


def validate_population(positions: pd.DataFrame, source: BinMatrix, path: ArtifactFile, *, version: str | None) -> None:
    """Reject off-tissue bins in a filtered population."""
    if source.role == "filtered":
        outside = positions["in_tissue"] == 0
        if outside.any():
            raise ReaderErrorContext("visium_hd", "filtered bin counts", version).error(
                source.path,
                found=f"off-tissue barcodes {positions.index[outside][:5].tolist()} in {path}",
                expected="in_tissue=1 for every filtered feature barcode",
            )


def validate_nucleus_features(population: Counts, raw: Counts, *, version: str | None) -> None:
    """Compare ordered feature identities before geometry selection or table annotation."""
    context = ReaderErrorContext("visium_hd", "nucleus aggregation", version)
    # All count matrices already have gene IDs and feature types. Only aggregation needs a genome.
    for source in (population, raw):
        if "genome" not in source.var:
            raise context.error(
                source.path, found="missing feature columns ('genome',)", expected=repr(NUCLEUS_FEATURE_COLUMNS)
            )
    if any(
        not np.array_equal(raw.var[name].to_numpy(), population.var[name].to_numpy())
        for name in NUCLEUS_FEATURE_COLUMNS
    ):
        raise context.error(
            raw.path, found="different feature IDs/order", expected="the same features in raw bins and cell counts"
        )
