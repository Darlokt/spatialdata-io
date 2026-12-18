"""Build the owned Seeker table and its linked circles in H5AD order.

Read expression and selected analysis eagerly. Cluster assignments enumerate
the entire bead axis. Moran rows describe a subset of feature IDs. Metrics
and defining features retain report order independently. Only the completed
table is normalized and linked to its materialized circle index.

References
----------
https://knowledgebase.curiobioscience.com/wp-content/uploads/2025/05/Cloud-Analysis-of-Seeker-and-Trekker-Data-User-Manual-050525cb.pdf#page=13
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, cast

import anndata as ad
import pandas as pd
import pyarrow.csv as pacsv

from spatialdata_io.readers._utils.csv.header import csv_header
from spatialdata_io.readers._utils.csv.streams import open_csv_stream
from spatialdata_io.readers._utils.errors import ReaderFormatError, reading
from spatialdata_io.readers._utils.names import sanitize_column_names, sanitize_uns_keys
from spatialdata_io.readers._utils.table.annotations import constant_categorical, prepare_anndata_dataframe
from spatialdata_io.readers._utils.table.h5ad import CategoricalPalettes
from spatialdata_io.readers._utils.table.linkage import parse_linked_table
from spatialdata_io.readers._utils.table.membership import TableLinkage
from spatialdata_io.readers._utils.table.owned import SparseDuplicateSummary, normalize_owned_anndata
from spatialdata_io.readers.curio._geometry import CIRCLES, make_circles, prepare_positions
from spatialdata_io.readers.curio._layout import CLUSTER_FEATURES, CLUSTERS, H5AD, METRICS, MORAN
from spatialdata_io.readers.curio._schemas import (
    CLUSTER_TYPES,
    FEATURES_KEY,
    LINK_COLUMNS,
    LINK_METADATA,
    METRIC_COLUMNS,
    METRICS_KEY,
    cluster_feature_types,
    metric_types,
    moran_types,
    validate_clusters,
    validate_destinations,
    validate_fields,
    validate_h5ad,
    validate_index_name,
    validate_metrics,
)

if TYPE_CHECKING:
    import pyarrow as pa
    from geopandas import GeoDataFrame

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.curio._layout import CurioLayout


def _read_report(
    path: ArtifactFile,
    schema: pa.Schema,
    *,
    dialect: Literal["csv", "tsv", "headerless_tsv"] = "tsv",
    nullable: bool = False,
) -> pa.Table:
    """Decode and validate every supplied field before any projection."""
    with open_csv_stream(path) as source:
        data = pacsv.read_csv(
            source,
            read_options=pacsv.ReadOptions(
                column_names=schema.names if dialect == "headerless_tsv" else None, use_threads=False
            ),
            parse_options=pacsv.ParseOptions(delimiter="," if dialect == "csv" else "\t", newlines_in_values=True),
            convert_options=pacsv.ConvertOptions(
                column_types=schema,
                include_columns=schema.names,
                null_values=[""] if nullable else [],
                strings_can_be_null=nullable,
            ),
        )
    validate_fields(data)
    return data


def _read_metrics(path: ArtifactFile) -> pd.DataFrame:
    """Keep the three named metric columns in report order, including empty values."""
    with reading(METRICS, path):
        columns = csv_header(path)
        data = _read_report(path, metric_types(columns, path), dialect="csv")
    frame = data.select(METRIC_COLUMNS).to_pandas(types_mapper=pd.ArrowDtype)
    validate_metrics(frame, path)
    return frame


def _read_cluster_features(path: ArtifactFile) -> pd.DataFrame:
    """Keep all report columns as text and interpret empty fields as missing."""
    with reading(CLUSTER_FEATURES, path):
        columns = csv_header(path, delimiter="\t")
        data = _read_report(path, cluster_feature_types(columns, path), nullable=True)
    return data.to_pandas(types_mapper=pd.ArrowDtype)


def _cluster_labels(beads: pd.Index, path: ArtifactFile) -> pd.Categorical:
    """Require one assignment per bead and order the categories by first use in the H5AD."""
    with reading(CLUSTERS, path):
        data = _read_report(path, CLUSTER_TYPES, dialect="headerless_tsv")
        frame = data.to_pandas(types_mapper=pd.ArrowDtype)
        ids = pd.Index(frame["bead_id"])
        validate_clusters(ids, frame["cluster"], path)

        order = ids.get_indexer(beads)
        if len(ids) != len(beads) or (order < 0).any():
            message = (
                f"Expected one assignment for each of the {len(beads)} H5AD beads. "
                f"Found {len(ids)} assignments, missing IDs {beads[order < 0][:5].tolist()}."
            )
            raise ReaderFormatError(message)

    labels = frame["cluster"].array.take(order)
    return pd.Categorical(labels, categories=labels.unique())


def _add_moran(var: pd.DataFrame, original_columns: pd.Index, path: ArtifactFile) -> None:
    """Attach statistics by exact feature ID without replacing imported variable annotations.

    Each report row must identify a unique H5AD feature. Leave missing
    values for features absent from the report. Check statistic names
    against both original and repaired annotations before adding columns
    to the owned frame.
    """
    with reading(MORAN, path):
        columns = csv_header(path, delimiter="\t")
        data = _read_report(path, moran_types(columns, path))
        report = data.to_pandas(types_mapper=pd.ArrowDtype)
        stats = report.set_index(report.columns[0])
        ids = stats.index
        if not ids.is_unique or "" in ids or not ids.isin(var.index).all():
            message = "Expected a unique subset of H5AD var_names. Found duplicate, empty or unknown feature IDs."
            raise ReaderFormatError(message)

        # The shared sanitizer preserves exact reserved names. Check both spellings first.
        conflicts = set(stats.columns).intersection(original_columns.union(var.columns, sort=False))
        if conflicts:
            message = (
                f"Expected statistics distinct from original and sanitized annotations. "
                f"Found overlapping H5AD var fields {sorted(conflicts)}."
            )
            raise ReaderFormatError(message)
        names = sanitize_column_names(list(stats.columns), source="curio: Moran statistics", reserved=list(var.columns))
        if var.index.name in names:
            message = (
                f"Expected a statistic distinct from the H5AD index name. "
                f"Found statistic matches var index {var.index.name!r}."
            )
            raise ReaderFormatError(message)

    aligned = stats.reindex(var.index)
    for name, column in zip(names, aligned.columns, strict=True):
        var[name] = aligned[column].array


def build_beads(layout: CurioLayout) -> tuple[ad.AnnData, GeoDataFrame, list[SparseDuplicateSummary]]:
    """Link every bead to its circle and return any duplicate expression summaries.

    The H5AD supplies the authoritative row and feature order. Reserve
    destinations before repairing names so analysis cannot overwrite an
    imported annotation. Normalize expression only after aligning reports
    and constructing the complete circle index.
    """
    path = layout.h5ad
    with reading(H5AD, path):
        table = ad.read_h5ad(path)
    validate_h5ad(table, path)
    reports = layout.analysis
    obs_keys = (*LINK_COLUMNS, "cluster") if reports else LINK_COLUMNS
    uns_keys = (*LINK_METADATA, METRICS_KEY, FEATURES_KEY) if reports else LINK_METADATA
    validate_destinations(table, obs_keys, uns_keys, path)

    # Eager read_h5ad excludes the backed Dataset2D alternative in AnnData's annotations.
    obs, var = cast("pd.DataFrame", table.obs), cast("pd.DataFrame", table.var)
    palettes = CategoricalPalettes.capture(table)
    original_columns = var.columns
    for slot, frame, reserved in (("obs", obs, obs_keys), ("var", var, ())):
        names = sanitize_column_names(list(frame.columns), source=f"curio: H5AD {slot}", reserved=reserved)
        validate_index_name(frame, names, slot, path)
        frame.columns = names
    sanitize_uns_keys(table, source="curio: H5AD uns", reserved=uns_keys)
    xy = prepare_positions(table, path)

    if reports:
        obs["cluster"] = _cluster_labels(table.obs_names, reports.clusters)
        metrics = _read_metrics(reports.metrics)
        with reading(METRICS):
            table.uns[METRICS_KEY] = prepare_anndata_dataframe(metrics)
        features = _read_cluster_features(reports.cluster_features)
        with reading(CLUSTER_FEATURES):
            table.uns[FEATURES_KEY] = prepare_anndata_dataframe(features)
        _add_moran(var, original_columns, reports.moran)

    circles = make_circles(xy, table.obs_names)
    obs["region"] = constant_categorical(CIRCLES, table.n_obs)
    # AnnData requires dtype-sensitive equality when the index is itself named bead_id.
    obs["bead_id"] = table.obs_names

    with reading(H5AD, path):
        palettes.validate(table)
    with reading(H5AD):
        prepare_anndata_dataframe(obs)
        prepare_anndata_dataframe(var, allow_float_nulls=reports is not None)

    duplicates: list[SparseDuplicateSummary] = []
    with reading(H5AD, path):
        normalize_owned_anndata(table, duplicate_sums=duplicates)

    with reading(H5AD, path):
        linked = parse_linked_table(
            table,
            TableLinkage((CIRCLES,), *LINK_COLUMNS),
            expected_instance_ids={CIRCLES: circles.index},
        )
    return linked, circles, duplicates
