"""Validate Seeker's decoded H5AD and the supported analysis fields.

The reader treats bead and feature IDs as literal strings. It preserves
the defining-feature report as text because its relationship to the H5AD
feature axis is unknown. Of the four reports, only Moran statistics are
parsed as numbers. Metrics and cluster labels keep their original spelling.

References
----------
https://knowledgebase.curiobioscience.com/wp-content/uploads/2025/05/Cloud-Analysis-of-Seeker-and-Trekker-Data-User-Manual-050525cb.pdf#page=13
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.compute as pc
from spatialdata.models import TableModel

from spatialdata_io._positions import POSITIONS_KEY
from spatialdata_io.readers._utils.errors import ReaderFormatError, add_source_note, reading
from spatialdata_io.readers.curio._layout import CLUSTER_FEATURES, CLUSTERS, H5AD, METRICS, MORAN

if TYPE_CHECKING:
    import anndata as ad
    import pandas as pd

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

CLUSTER_TYPES = pa.schema([("bead_id", pa.string()), ("cluster", pa.string())])
METRIC_COLUMNS = ("Metric", "Value", "Category")
METRICS_KEY = "curio_metrics"
FEATURES_KEY = "curio_cluster_features"
LINK_COLUMNS = ("region", "bead_id")
LINK_METADATA = (POSITIONS_KEY, TableModel.ATTRS_KEY)


def validate_h5ad(table: ad.AnnData, path: ArtifactFile) -> None:
    """Require nonempty expression, unique string IDs and keys distinct from Zarr metadata."""
    with reading(H5AD, path):
        if table.X is None or not table.n_obs or not table.n_vars:
            message = (
                f"Expected nonempty bead-by-feature X. Found shape {table.shape}, X present: {table.X is not None}."
            )
            raise ReaderFormatError(message)
        for slot, frame in (("obs", table.obs), ("var", table.var)):
            ids = frame.index
            if ids.inferred_type != "string" or not ids.is_unique or ids.hasnans or "" in ids:
                message = f"Expected unique nonempty string IDs. Found invalid {slot} index."
                raise ReaderFormatError(message)
            if not frame.columns.is_unique or frame.columns.hasnans:
                message = f"Expected unique non-null annotation names. Found invalid {slot} columns."
                raise ReaderFormatError(message)
            if ids.name == "zarr.json" or "zarr.json" in frame.columns:
                message = f"Expected names distinct from Zarr group metadata. Found zarr.json in {slot}."
                raise ReaderFormatError(message)

        for slot in ("uns", "obsm", "varm", "obsp", "varp", "layers"):
            if "zarr.json" in getattr(table, slot):
                message = f"Expected keys distinct from Zarr group metadata. Found zarr.json in {slot}."
                raise ReaderFormatError(message)


def validate_destinations(
    table: ad.AnnData, obs_keys: tuple[str, ...], uns_keys: tuple[str, ...], path: ArtifactFile
) -> None:
    """Reject exact overwrites before shared sanitization handles case variants.

    The index may itself be named ``bead_id`` because the new column will
    contain exactly those same values. Other reserved names must be free,
    including the report destinations when analysis is enabled.
    """
    conflicts = set(obs_keys).intersection(table.obs.columns) | set(uns_keys).intersection(table.uns)
    if table.obs_names.name in obs_keys and table.obs_names.name != "bead_id":
        conflicts.add(table.obs_names.name)

    if conflicts:
        message = f"Expected free reader-owned fields. Found occupied destinations {sorted(conflicts)}."
        failure = ReaderFormatError(message)
        add_source_note(failure, H5AD, path)
        raise failure


def validate_index_name(frame: pd.DataFrame, names: list[str], slot: str, path: ArtifactFile) -> None:
    """Prevent a repaired annotation from taking the H5AD index's storage key."""
    if frame.index.name in names and frame.index.name not in frame.columns:
        message = f"Expected a column distinct from the index. Found {slot} name repaired to {frame.index.name!r}."
        failure = ReaderFormatError(message)
        add_source_note(failure, H5AD, path)
        raise failure


def _check_header(columns: tuple[str, ...]) -> None:
    """Reject empty names and NUL characters in named report columns."""
    if not columns or not all(columns) or any("\x00" in name for name in columns):
        message = f"Expected nonempty named fields without NUL. Found invalid header {columns!r}."
        raise ReaderFormatError(message)


def metric_types(columns: tuple[str, ...], path: ArtifactFile) -> pa.Schema:
    """Read every field as text, even when only three will be stored."""
    with reading(METRICS, path):
        _check_header(columns)
        if not set(METRIC_COLUMNS).issubset(columns):
            message = f"Expected named columns {METRIC_COLUMNS!r}. Found columns {columns!r}."
            raise ReaderFormatError(message)
    return pa.schema([(name, pa.string()) for name in columns])


def cluster_feature_types(columns: tuple[str, ...], path: ArtifactFile) -> pa.Schema:
    """Retain the complete text report with its original storage keys."""
    with reading(CLUSTER_FEATURES, path):
        _check_header(columns)
        for name in columns:
            if name in {"_index", ".", "..", "zarr.json"} or "/" in name:
                message = f"Expected storable AnnData report headers. Found unsafe column {name!r}."
                raise ReaderFormatError(message)
    return pa.schema([(name, pa.string()) for name in columns])


def moran_types(columns: tuple[str, ...], path: ArtifactFile) -> pa.Schema:
    """Treat the first field as feature IDs even when unnamed."""
    with reading(MORAN, path):
        _check_header(columns[1:])
        if "\x00" in columns[0]:
            message = "Expected text without NUL characters. Found NUL in feature ID header."
            raise ReaderFormatError(message)
        if "zarr.json" in columns[1:]:
            message = "Expected statistics distinct from Zarr group metadata. Found zarr.json."
            raise ReaderFormatError(message)
    return pa.schema([(columns[0], pa.string()), *((name, pa.float64()) for name in columns[1:])])


def validate_fields(data: pa.Table) -> None:
    """Validate all supplied text and numeric values before projection or alignment."""
    for name, column in zip(data.column_names, data.columns, strict=True):
        if pa.types.is_string(column.type):
            matches = pc.call_function("match_substring", [column], options=pc.MatchSubstringOptions("\x00"))
            if pc.call_function("any", [matches]).as_py():
                message = f"Expected text without NUL characters. Found NUL in {name!r}."
                raise ReaderFormatError(message)
        elif column.null_count or pc.call_function("all", [pc.call_function("is_finite", [column])]).as_py() is False:
            message = f"Expected finite float64 Moran statistics. Found nonfinite statistic {name!r}."
            raise ReaderFormatError(message)


def validate_clusters(ids: pd.Index, labels: pd.Series, path: ArtifactFile) -> None:
    """Check headerless assignment fields before looking up the H5AD population."""
    if not ids.is_unique or "" in ids or labels.eq("").any():
        message = "Expected unique bead IDs and nonempty cluster labels. Found empty field or duplicate bead ID."
        failure = ReaderFormatError(message)
        add_source_note(failure, CLUSTERS, path)
        raise failure


def validate_metrics(frame: pd.DataFrame, path: ArtifactFile) -> None:
    """Require one value per category and metric, permitting an empty value."""
    keys = ["Category", "Metric"]
    if frame.empty or frame[keys].isin([""]).any(axis=None) or frame.duplicated(keys).any():
        message = "Expected at least one nonempty unique category/metric pair. Found missing or repeated metric keys."
        failure = ReaderFormatError(message)
        add_source_note(failure, METRICS, path)
        raise failure
