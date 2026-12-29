"""Build the owned Seeker table and its linked circles in H5AD order.

Read expression and selected analysis eagerly. Cluster assignments enumerate
the entire bead axis. Moran rows describe a subset of feature IDs. Metrics
and defining features retain report order independently. Only the completed
table is normalized and linked to its materialized circle index.

References
----------
https://spatialomics.umn.edu/analysis/data-deliverables
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import anndata as ad
import h5py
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
from spatialdata_io.readers.curio import _schemas
from spatialdata_io.readers.curio._geometry import CIRCLES, make_circles, prepare_positions
from spatialdata_io.readers.curio._layout import CLUSTER_FEATURES, CLUSTERS, H5AD, METRICS, MORAN
from spatialdata_io.readers.curio._schemas import FEATURES_KEY, LINK_COLUMNS, LINK_METADATA, METRICS_KEY

if TYPE_CHECKING:
    import io

    import pyarrow as pa
    from geopandas import GeoDataFrame

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.curio._layout import CurioLayout


def _read_report(
    source: io.BufferedIOBase,
    schema: pa.Schema,
    *,
    dialect: Literal["csv", "tsv", "headerless_tsv"] = "tsv",
    nullable: bool = False,
) -> pd.DataFrame:
    """Decode and validate every supplied field before any projection."""
    # Rewind the same plain stream so Arrow sees header-only reports and
    # strips a BOM only at the start of the file, never from a feature ID.
    has_header = dialect != "headerless_tsv"
    if has_header:
        source.seek(0)
    data = pacsv.read_csv(
        source,
        read_options=pacsv.ReadOptions(column_names=schema.names, skip_rows=int(has_header), use_threads=False),
        parse_options=pacsv.ParseOptions(delimiter="," if dialect == "csv" else "\t", newlines_in_values=True),
        convert_options=pacsv.ConvertOptions(
            column_types=schema,
            include_columns=schema.names,
            null_values=[""] if nullable else [],
            strings_can_be_null=nullable,
            true_values=["TRUE"],
            false_values=["FALSE"],
        ),
    )
    _schemas.validate_fields(data)
    return data.to_pandas(types_mapper=pd.ArrowDtype)


def _read_metrics(path: ArtifactFile) -> tuple[pd.DataFrame, bool]:
    """Return metrics in standard column order and the matching TSV row convention."""
    with reading(METRICS, path), open_csv_stream(path) as source:
        schema, r_row_names = _schemas.metric_types(csv_header(source))
        frame = _read_report(source, schema, dialect="csv")
        metrics = frame[list(_schemas.METRIC_COLUMNS)]
        _schemas.validate_metrics(metrics)
        return prepare_anndata_dataframe(metrics), r_row_names


def _read_cluster_features(path: ArtifactFile, *, r_row_names: bool = False) -> pd.DataFrame:
    """Keep Seurat row names separate from gene symbols, which may repeat."""
    with reading(CLUSTER_FEATURES, path), open_csv_stream(path) as source:
        columns = csv_header(source, delimiter="\t")
        frame = _read_report(source, _schemas.cluster_feature_types(columns, r_row_names=r_row_names), nullable=True)
        if r_row_names:
            frame = frame.set_index("").rename_axis(None)
            _schemas.validate_ids(frame.index, "Seurat marker row names")
        return prepare_anndata_dataframe(frame)


def _cluster_labels(beads: pd.Index, path: ArtifactFile) -> pd.Categorical:
    """Require one assignment per bead and order the categories by first use in the H5AD."""
    with reading(CLUSTERS, path), open_csv_stream(path) as source:
        frame = _read_report(source, _schemas.CLUSTER_TYPES, dialect="headerless_tsv")
        ids = pd.Index(frame["bead_id"])
        _schemas.validate_clusters(ids, frame["cluster"])
        order = ids.get_indexer(beads)
        if len(ids) != len(beads) or (order < 0).any():
            message = (
                f"Expected one assignment for each of the {len(beads)} H5AD beads. "
                f"Found {len(ids)} assignments, missing IDs {beads[order < 0][:5].tolist()}."
            )
            raise ReaderFormatError(message)

    labels = frame["cluster"].array.take(order)
    return pd.Categorical(labels, categories=labels.unique())


def _add_moran(var: pd.DataFrame, original_columns: pd.Index, path: ArtifactFile, *, r_row_names: bool = False) -> None:
    """Match a unique subset of features and leave unlisted statistics missing."""
    with reading(MORAN, path), open_csv_stream(path) as source:
        columns = csv_header(source, delimiter="\t")
        report = _read_report(source, _schemas.moran_types(columns, r_row_names=r_row_names))
        stats = report.set_index(report.columns[0])
        ids = stats.index
        _schemas.validate_ids(ids, "Moran feature IDs")
        unknown = ids[~ids.isin(var.index)]
        if len(unknown):
            message = f"Expected a subset of H5AD var_names. Found unknown feature IDs {unknown[:5].tolist()}."
            raise ReaderFormatError(message)

        # The shared sanitizer preserves exact reserved names. Check both spellings first.
        conflicts = set(stats.columns) & (set(original_columns) | set(var.columns))
        if conflicts:
            message = f"Moran statistics overlap original or repaired H5AD var fields {sorted(conflicts)[:5]}."
            raise ReaderFormatError(message)
        names = sanitize_column_names(list(stats.columns), source="curio: Moran statistics", reserved=list(var.columns))
        if var.index.name in names:
            message = f"Moran statistic conflicts with the H5AD var index name {var.index.name!r}."
            raise ReaderFormatError(message)

        var[names] = stats.reindex(var.index)


def _read_h5ad(path: ArtifactFile) -> ad.AnnData:
    """Check for stored axes before AnnData can synthesize positional IDs."""
    with h5py.File(path, "r") as source:
        for axis in ("obs", "var"):
            if axis not in source:
                message = f"Missing required H5AD {axis} axis."
                raise ReaderFormatError(message)
    return ad.read_h5ad(path)


def build_beads(layout: CurioLayout) -> tuple[ad.AnnData, GeoDataFrame, list[SparseDuplicateSummary]]:
    """Import the owned H5AD, add selected reports and link once in bead order."""
    reports = layout.analysis
    obs_keys = (*LINK_COLUMNS, "cluster") if reports else LINK_COLUMNS
    uns_keys = (*LINK_METADATA, METRICS_KEY, FEATURES_KEY) if reports else LINK_METADATA
    with reading(H5AD, layout.h5ad):
        table = _read_h5ad(layout.h5ad)
        obs, var = _schemas.validate_h5ad(table)
        _schemas.validate_destinations(table, obs_keys, uns_keys)
        palettes = CategoricalPalettes.capture(table)
        original_columns = var.columns
        for slot, frame, reserved in (("obs", obs, obs_keys), ("var", var, ())):
            names = sanitize_column_names(list(frame.columns), source=f"curio: H5AD {slot}", reserved=reserved)
            if frame.index.name in names and frame.index.name not in frame.columns:
                message = f"Repaired {slot} column conflicts with index {frame.index.name!r}."
                raise ReaderFormatError(message)
            frame.columns = names
        sanitize_uns_keys(table, source="curio: H5AD uns", reserved=uns_keys)
        xy = prepare_positions(table)

    if reports:
        obs["cluster"] = _cluster_labels(table.obs_names, reports.clusters)
        table.uns[METRICS_KEY], r_row_names = _read_metrics(reports.metrics)
        table.uns[FEATURES_KEY] = _read_cluster_features(reports.cluster_features, r_row_names=r_row_names)
        _add_moran(var, original_columns, reports.moran, r_row_names=r_row_names)

    circles = make_circles(xy, table.obs_names)
    obs["region"] = constant_categorical(CIRCLES, table.n_obs)
    # AnnData requires dtype-sensitive equality when the index is itself named bead_id.
    obs["bead_id"] = table.obs_names

    with reading(H5AD, layout.h5ad):
        palettes.validate(table)
        prepare_anndata_dataframe(obs)
        prepare_anndata_dataframe(var, allow_float_nulls=reports is not None)

        duplicates: list[SparseDuplicateSummary] = []
        normalize_owned_anndata(table, duplicate_sums=duplicates)

        linked = parse_linked_table(
            table,
            TableLinkage((CIRCLES,), *LINK_COLUMNS),
            expected_instance_ids={CIRCLES: circles.index},
        )
    return linked, circles, duplicates
