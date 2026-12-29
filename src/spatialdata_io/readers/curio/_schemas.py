"""Validate Seeker's decoded H5AD and the supported analysis fields.

The public pipeline scripts use R row names for metrics and both
feature reports. The named-column layout is a separate reader convention.
Treat IDs and marker annotations as literal text in both layouts.

References
----------
https://github.com/wzheng0520/curio_pipeline/blob/252c9a2bd3ec7334068f6d26f2065dd1228d6da5/bin/genmetrics.R#L85-L139
https://github.com/wzheng0520/curio_pipeline/blob/252c9a2bd3ec7334068f6d26f2065dd1228d6da5/bin/analysis.R#L148-L158
https://stat.ethz.ch/R-manual/R-devel/library/utils/html/write.table.html
https://github.com/satijalab/seurat/blob/v4.3.0/R/preprocessing.R#L3820-L3829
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


def _check_header(columns: tuple[str, ...], *, required: tuple[str, ...] = ()) -> None:
    """Require named roles while allowing extra fields in any order."""
    if not columns or any(not name or "\x00" in name for name in columns):
        message = f"Expected nonempty named fields without NUL. Found invalid header {columns[:10]!r}."
        raise ReaderFormatError(message)
    if not set(required).issubset(columns):
        message = f"Expected named columns {required!r}. Found columns {columns[:10]!r}."
        raise ReaderFormatError(message)


def metric_types(columns: tuple[str, ...]) -> tuple[pa.Schema, bool]:
    """Normalize write.csv row names and Values without guessing unnamed fields."""
    r_row_names = columns[:1] == ("",) and "Values" in columns and not {"Metric", "Value"}.intersection(columns)
    if r_row_names:
        columns = ("Metric", *("Value" if field == "Values" else field for field in columns[1:]))
    _check_header(columns, required=METRIC_COLUMNS)
    return pa.schema([(name, pa.string()) for name in columns]), r_row_names


def cluster_feature_types(columns: tuple[str, ...], *, r_row_names: bool = False) -> pa.Schema:
    """Retain the complete text report with its original storage keys."""
    _check_header(columns, required=("gene", "cluster") if r_row_names else ())
    for name in columns:
        if name in {"_index", ".", "..", "zarr.json"} or "/" in name:
            message = f"Expected storable AnnData report headers. Found unsafe column {name!r}."
            raise ReaderFormatError(message)
    if r_row_names:
        columns = ("", *columns)
    return pa.schema([(name, pa.string()) for name in columns])


def moran_types(columns: tuple[str, ...], *, r_row_names: bool = False) -> pa.Schema:
    """R omits the row-name header, while named exports include a feature ID field."""
    if r_row_names:
        columns = ("", *columns)
    _check_header(columns[1:], required=("MoransI_observed",) if r_row_names else ())
    if "\x00" in columns[0] or "zarr.json" in columns[1:]:
        message = f"Expected storable Moran fields. Found invalid header {columns[:10]!r}."
        raise ReaderFormatError(message)
    fields = [
        (name, pa.bool_() if r_row_names and name == "moransi.spatially.variable" else pa.float64())
        for name in columns[1:]
    ]
    return pa.schema([(columns[0], pa.string()), *fields])


def validate_fields(data: pa.Table) -> None:
    """Validate all supplied text and numeric values before projection or alignment."""
    for name, column in zip(data.column_names, data.columns, strict=True):
        if pa.types.is_string(column.type):
            matches = pc.call_function("match_substring", [column], options=pc.MatchSubstringOptions("\x00"))
            if pc.call_function("any", [matches]).as_py():
                message = f"Expected text without NUL characters. Found NUL in {name!r}."
                raise ReaderFormatError(message)
        elif pa.types.is_floating(column.type):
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
