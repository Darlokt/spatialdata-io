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
from spatialdata_io.readers.curio._layout import CLUSTER_FEATURES, CLUSTERS, H5AD, METRICS, MORAN

if TYPE_CHECKING:
    import anndata as ad
    import pandas as pd

    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

CLUSTER_TYPES = pa.schema([("bead_id", pa.string()), ("cluster", pa.string())])
METRIC_COLUMNS = ("Metric", "Value", "Category")
METRICS_KEY = "curio_metrics"
FEATURES_KEY = "curio_cluster_features"
LINK_COLUMNS = ("region", "bead_id")
LINK_METADATA = (POSITIONS_KEY, TableModel.ATTRS_KEY)


def validate_h5ad(table: ad.AnnData, path: ArtifactFile) -> None:
    """Require nonempty expression, unique string IDs and keys distinct from Zarr metadata."""
    if table.X is None or not table.n_obs or not table.n_vars:
        raise H5AD.error(
            path, found=f"shape {table.shape}, X present: {table.X is not None}", expected="nonempty bead-by-feature X"
        )
    for slot, frame in (("obs", table.obs), ("var", table.var)):
        ids = frame.index
        if ids.inferred_type != "string" or not ids.is_unique or ids.hasnans or "" in ids:
            raise H5AD.error(path, found=f"invalid {slot} index", expected="unique nonempty string IDs")
        if not frame.columns.is_unique or frame.columns.hasnans:
            raise H5AD.error(path, found=f"invalid {slot} columns", expected="unique non-null annotation names")
        if ids.name == "zarr.json" or "zarr.json" in frame.columns:
            raise H5AD.error(path, found=f"zarr.json in {slot}", expected="names distinct from Zarr group metadata")

    for slot in ("uns", "obsm", "varm", "obsp", "varp", "layers"):
        if "zarr.json" in getattr(table, slot):
            raise H5AD.error(path, found=f"zarr.json in {slot}", expected="keys distinct from Zarr group metadata")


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
        raise H5AD.error(path, found=f"occupied destinations {sorted(conflicts)}", expected="free reader-owned fields")


def validate_index_name(frame: pd.DataFrame, names: list[str], slot: str, path: ArtifactFile) -> None:
    """Prevent a repaired annotation from taking the H5AD index's storage key."""
    if frame.index.name in names and frame.index.name not in frame.columns:
        raise H5AD.error(
            path, found=f"{slot} name repaired to {frame.index.name!r}", expected="a column distinct from the index"
        )


def _check_header(columns: tuple[str, ...], context: ReaderErrorContext, path: ArtifactFile) -> None:
    """Reject empty names and NUL characters in named report columns."""
    if not columns or not all(columns) or any("\x00" in name for name in columns):
        raise context.error(path, found=f"invalid header {columns!r}", expected="nonempty named fields without NUL")


def metric_types(columns: tuple[str, ...], path: ArtifactFile) -> pa.Schema:
    """Read every field as text, even when only three will be stored."""
    _check_header(columns, METRICS, path)
    if not set(METRIC_COLUMNS).issubset(columns):
        raise METRICS.error(path, found=f"columns {columns!r}", expected=f"named columns {METRIC_COLUMNS!r}")
    return pa.schema([(name, pa.string()) for name in columns])


def cluster_feature_types(columns: tuple[str, ...], path: ArtifactFile) -> pa.Schema:
    """Retain the complete text report with its original storage keys."""
    _check_header(columns, CLUSTER_FEATURES, path)
    for name in columns:
        if name in {"_index", ".", "..", "zarr.json"} or "/" in name:
            raise CLUSTER_FEATURES.error(
                path, found=f"unsafe column {name!r}", expected="storable AnnData report headers"
            )
    return pa.schema([(name, pa.string()) for name in columns])


def moran_types(columns: tuple[str, ...], path: ArtifactFile) -> pa.Schema:
    """Treat the first field as feature IDs even when unnamed."""
    _check_header(columns[1:], MORAN, path)
    if "\x00" in columns[0]:
        raise MORAN.error(path, found="NUL in feature ID header", expected="text without NUL characters")
    if "zarr.json" in columns[1:]:
        raise MORAN.error(path, found="zarr.json", expected="statistics distinct from Zarr group metadata")
    return pa.schema([(columns[0], pa.string()), *((name, pa.float64()) for name in columns[1:])])


def validate_fields(data: pa.Table, context: ReaderErrorContext, path: ArtifactFile) -> None:
    """Validate all supplied text and numeric values before projection or alignment."""
    for name, column in zip(data.column_names, data.columns, strict=True):
        if pa.types.is_string(column.type):
            matches = pc.call_function("match_substring", [column], options=pc.MatchSubstringOptions("\x00"))
            if pc.call_function("any", [matches]).as_py():
                raise context.error(path, found=f"NUL in {name!r}", expected="text without NUL characters")
        elif column.null_count or pc.call_function("all", [pc.call_function("is_finite", [column])]).as_py() is False:
            raise context.error(path, found=f"nonfinite statistic {name!r}", expected="finite float64 Moran statistics")


def validate_clusters(ids: pd.Index, labels: pd.Series, path: ArtifactFile) -> None:
    """Check headerless assignment fields before looking up the H5AD population."""
    if not ids.is_unique or "" in ids or labels.eq("").any():
        raise CLUSTERS.error(
            path, found="empty field or duplicate bead ID", expected="unique bead IDs and nonempty cluster labels"
        )


def validate_metrics(frame: pd.DataFrame, path: ArtifactFile) -> None:
    """Require one value per category and metric, permitting an empty value."""
    keys = ["Category", "Metric"]
    if frame.empty or frame[keys].isin([""]).any(axis=None) or frame.duplicated(keys).any():
        raise METRICS.error(
            path, found="missing or repeated metric keys", expected="at least one nonempty unique category/metric pair"
        )
