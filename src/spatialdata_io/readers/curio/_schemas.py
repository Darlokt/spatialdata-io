"""Validate Seeker's decoded H5AD and the supported analysis fields.

Bead IDs, feature IDs and cluster labels are literal strings. Metrics
and defining features retain text values. Only Moran statistics are
numeric. The report schemas describe the layout tested by this reader.

References
----------
https://spatialomics.umn.edu/analysis/data-deliverables
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from spatialdata.models import TableModel

from spatialdata_io._positions import POSITIONS_KEY
from spatialdata_io.readers._utils.errors import ReaderFormatError

if TYPE_CHECKING:
    import anndata as ad


CLUSTER_TYPES = pa.schema([("bead_id", pa.string()), ("cluster", pa.string())])
METRIC_COLUMNS = ("Metric", "Value", "Category")
METRICS_KEY = "curio_metrics"
FEATURES_KEY = "curio_cluster_features"
LINK_COLUMNS = ("region", "bead_id")
LINK_METADATA = (POSITIONS_KEY, TableModel.ATTRS_KEY)


def validate_ids(ids: pd.Index, role: str) -> None:
    """Require literal, unique identifiers before any alignment."""
    if ids.inferred_type != "string" or not ids.is_unique or ids.hasnans or "" in ids:
        message = f"Expected unique nonempty string IDs. Found invalid {role}."
        raise ReaderFormatError(message)


def validate_h5ad(table: ad.AnnData) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Require nonempty expression, unique string IDs and keys distinct from Zarr metadata."""
    if table.X is None or not table.n_obs or not table.n_vars:
        message = f"Expected nonempty bead-by-feature X. Found shape {table.shape}, X present: {table.X is not None}."
        raise ReaderFormatError(message)
    if not isinstance(table.obs, pd.DataFrame) or not isinstance(table.var, pd.DataFrame):
        message = "Curio requires eager H5AD annotation frames."
        raise TypeError(message)
    for slot, frame in (("obs", table.obs), ("var", table.var)):
        validate_ids(frame.index, f"{slot} index")
        if not frame.columns.is_unique or frame.columns.hasnans:
            message = f"Expected unique non-null annotation names. Found invalid {slot} columns."
            raise ReaderFormatError(message)
        if frame.index.name == "zarr.json" or "zarr.json" in frame.columns:
            message = f"Expected names distinct from Zarr group metadata. Found zarr.json in {slot}."
            raise ReaderFormatError(message)

    for slot in ("uns", "obsm", "varm", "obsp", "varp", "layers"):
        if "zarr.json" in getattr(table, slot):
            message = f"Expected keys distinct from Zarr group metadata. Found zarr.json in {slot}."
            raise ReaderFormatError(message)
    return table.obs, table.var


def validate_destinations(table: ad.AnnData, obs_keys: tuple[str, ...], uns_keys: tuple[str, ...]) -> None:
    """Only the bead_id index can share a destination, since it supplies that column."""
    conflicts = set(obs_keys).intersection(table.obs.columns) | set(uns_keys).intersection(table.uns)
    if table.obs_names.name in obs_keys and table.obs_names.name != "bead_id":
        conflicts.add(table.obs_names.name)

    if conflicts:
        message = f"Expected free reader-owned fields. Found occupied destinations {sorted(conflicts)}."
        raise ReaderFormatError(message)


def _check_header(columns: tuple[str, ...]) -> None:
    """Require nonempty names without NUL in named report fields."""
    if not columns or any(not name or "\x00" in name for name in columns):
        message = f"Expected nonempty named fields without NUL. Found invalid header {columns[:10]!r}."
        raise ReaderFormatError(message)


def metric_types(columns: tuple[str, ...]) -> pa.Schema:
    """Validate the three named roles and read all supplied fields as text."""
    _check_header(columns)
    if not set(METRIC_COLUMNS).issubset(columns):
        message = f"Expected named columns {METRIC_COLUMNS!r}. Found columns {columns[:10]!r}."
        raise ReaderFormatError(message)
    return pa.schema([(name, pa.string()) for name in columns])


def cluster_feature_types(columns: tuple[str, ...]) -> pa.Schema:
    """Retain the complete text report with its original storage keys."""
    _check_header(columns)
    for name in columns:
        if name in {"_index", ".", "..", "zarr.json"} or "/" in name:
            message = f"Expected storable AnnData report headers. Found unsafe column {name!r}."
            raise ReaderFormatError(message)
    return pa.schema([(name, pa.string()) for name in columns])


def moran_types(columns: tuple[str, ...]) -> pa.Schema:
    """Read the first field as feature IDs even when its header is blank."""
    _check_header(columns[1:])
    if "\x00" in columns[0] or "zarr.json" in columns[1:]:
        message = f"Expected storable Moran fields. Found invalid header {columns[:10]!r}."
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
        else:
            finite = pc.call_function("is_finite", [column])
            if column.null_count or pc.call_function("all", [finite]).as_py() is False:
                message = f"Expected finite float64 Moran statistics. Found invalid statistic {name!r}."
                raise ReaderFormatError(message)


def validate_clusters(ids: pd.Index, labels: pd.Series) -> None:
    """Check headerless assignment fields before looking up the H5AD population."""
    validate_ids(ids, "bead IDs")
    if labels.eq("").any():
        message = "Expected one nonempty cluster label per bead. Found an empty label."
        raise ReaderFormatError(message)


def validate_metrics(frame: pd.DataFrame) -> None:
    """Require one value per category and metric, permitting an empty value."""
    keys = ["Category", "Metric"]
    if frame.empty or frame[keys].isin([""]).any(axis=None) or frame.duplicated(keys).any():
        message = "Expected at least one nonempty unique category/metric pair. Found missing or repeated metric keys."
        raise ReaderFormatError(message)
