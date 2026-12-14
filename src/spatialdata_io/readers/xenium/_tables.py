"""Reconcile Xenium cell identities and assemble the observation-by-feature table.

The cells file, matrix barcodes and native segmentation each describe a
complete population in the same order. Check that order before using any
positional selection. Simplified boundary files can omit cells and therefore
cannot establish the population. Secondary analysis may cover a subset and
is aligned against the original barcodes before applying the cell filter.

Only the surviving rows enter AnnData. The final target supplies an independent
index for linkage, including mask labels obtained without decoding any pixels.

References
----------
- `10x Genomics, Understanding Xenium outputs
  <https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/xoa-output-understanding-outputs>`_
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

import anndata as ad
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv

from spatialdata_io._positions import POSITIONS_KEY
from spatialdata_io.readers._utils.csv.header import csv_errors, csv_header
from spatialdata_io.readers._utils.csv.streams import open_csv_stream
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.names import sanitize_column_names
from spatialdata_io.readers._utils.table.annotations import prepare_anndata_dataframe
from spatialdata_io.readers._utils.table.linkage import parse_linked_table
from spatialdata_io.readers._utils.table.membership import TableLinkage
from spatialdata_io.readers.xenium._analysis import read_analysis
from spatialdata_io.readers.xenium._parquet import open_parquet
from spatialdata_io.readers.xenium._schemas import (
    CELL_COLUMNS,
    CELL_ID,
    CELL_REQUIRED,
    CIRCLE_COLUMNS,
    READER_OBS,
    STRING_DTYPE,
    header_types,
    integer_ids,
    normalize_cell_table,
    validate_header,
    validate_parquet_types,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from geopandas import GeoDataFrame
    from numpy.typing import NDArray

    from spatialdata_io._positions import PositionsMetadata
    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers.xenium._analysis import Analysis
    from spatialdata_io.readers.xenium._cells import CellStore
    from spatialdata_io.readers.xenium._counts import Counts, FeatureIndex
    from spatialdata_io.readers.xenium._layout import AnalysisSource, TableTarget, TabularSource
    from spatialdata_io.readers.xenium._metadata import Experiment


@dataclass(frozen=True, slots=True)
class Cells:
    """Validated ``cells`` annotations in file order and their cell IDs."""

    frame: pd.DataFrame
    ids: pd.Index
    path: Path


def read_cells(source: TabularSource, *, context: ReaderErrorContext, circles_only: bool = False) -> Cells:
    """Read ``cells.parquet`` or its CSV twin as validated, Arrow-backed annotations.

    CSV fields use the declared types, with extra columns kept as text.
    Empty numeric fields are missing, while empty strings stay literal.
    Circle-only reads project just the cell ID, centroids and area.

    Raises
    ------
    ReaderFormatError
        If columns are missing or repeated, the CSV is malformed, identifiers
        are missing or repeated, centroids or ``cell_area`` are not finite,
        areas or counts are negative, or ``nucleus_area`` is infinite (NaN
        marks cells without a nucleus).
    """
    path = source.file
    required = CIRCLE_COLUMNS if circles_only else CELL_REQUIRED
    types = pa.schema([source.types.field(name) for name in required]) if circles_only else source.types
    if source.kind == "parquet":
        with open_parquet(path, context=context) as parquet:
            schema = parquet.schema_arrow
            validate_header(schema.names, required, path=path, context=context)
            validate_parquet_types(schema, types, path=path, context=context)
            table = parquet.read(columns=list(required) if circles_only else None)
    else:
        header = csv_header(path, context=context, compressed=source.kind == "csv_gz")
        validate_header(header, required, path=path, context=context)
        with (
            open_csv_stream(path, context=context, compressed=source.kind == "csv_gz") as stream,
            csv_errors(context=context, path=path),
        ):
            table = pacsv.read_csv(
                stream,
                convert_options=pacsv.ConvertOptions(
                    column_types=header_types(required if circles_only else header, types),
                    include_columns=list(required if circles_only else header),
                    null_values=[""],
                    strings_can_be_null=False,
                ),
            )

    table, ids = normalize_cell_table(table, types, required=required, path=path, context=context)
    return Cells(table.to_pandas(types_mapper=pd.ArrowDtype), ids, path)


def reconcile_cells(
    cells: Cells | None,
    axes: FeatureIndex | None,
    store: CellStore | None,
    *,
    experiment: Experiment,
) -> pd.Index | None:
    """Require identical cell IDs in order across available sources and compare shared nucleus counts.

    Use the count barcodes as the reference when available, otherwise
    use the cells table or native store. Return the complete ordered IDs
    before geometry filtering, or ``None`` without a population source.
    """
    if axes is not None:
        context = experiment.context("cell-feature matrix")
        path = axes.barcode_path
        population = (
            integer_ids(axes.barcodes, path=path, context=context)
            if experiment.family == "integer_ids"
            else axes.barcodes
        )
        if cells is not None and (len(cells.ids) != len(population) or not (cells.ids == population).all()):
            raise ReaderFormatError(
                context=experiment.context("cells table"),
                path=cells.path,
                found="cell IDs differing from the count barcodes",
                expected="identical IDs in order",
            )
    elif cells is not None:
        context = experiment.context("cells table")
        path = cells.path
        population = cells.ids
    else:
        return store.cell_ids if store is not None else None

    if store is None:
        return population
    if len(store.cell_ids) != len(population) or not (store.cell_ids == population).all():
        raise ReaderFormatError(
            context=context,
            path=path,
            found="cell IDs differing from cells.zarr.zip",
            expected="identical IDs in order",
        )
    if (
        cells is not None
        and store.nucleus_counts is not None
        and "nucleus_count" in cells.frame
        and (cells.frame["nucleus_count"] != store.nucleus_counts).any()
    ):
        raise ReaderFormatError(
            context=experiment.context("cells table"),
            path=cells.path,
            found="nucleus_count differing from cells.zarr.zip",
            expected="equal nonmissing nucleus counts",
        )
    return population


@dataclass(frozen=True, slots=True)
class TableData:
    """Ordered inputs retained until the geometry policy determines which rows survive."""

    cells: Cells
    counts: Counts
    analysis: AnalysisSource | None

    def assemble(
        self,
        experiment: Experiment,
        store: CellStore | None,
        keep: NDArray[np.bool_] | None,
        *,
        target: TableTarget | None,
        shapes: Mapping[str, GeoDataFrame],
    ) -> ad.AnnData:
        """Align analysis to all barcodes before filtering rows and checking any requested target."""
        context = experiment.context
        analysis = self.analysis
        extra = (
            read_analysis(analysis, self.counts.axes.barcodes, self.counts.feature_ids, context=context("analysis"))
            if analysis is not None
            else None
        )
        table = build_table(self.cells, self.counts, store, extra, context=context("cells table"), keep=keep)

        expected = None
        if target == "cell_labels" and store is not None:
            labels = store.cell_labels
            expected = pd.Index(labels if keep is None else labels[keep])
        elif target is not None:
            expected = shapes[target].index
        return link_table(table, target, expected, context=context("table"))


def _merge_z_level(
    obs: pd.DataFrame, levels: NDArray[np.float64] | None, *, path: Path, context: ReaderErrorContext
) -> None:
    """Compare every supplied value and fill missing entries before geometry filtering."""
    if levels is not None:
        if "z_level" in obs and (obs["z_level"] != levels).any():
            raise ReaderFormatError(
                context=context,
                path=path,
                found="z_level differing from cells.zarr.zip",
                expected="equal nonmissing cell Z levels",
            )
        obs["z_level"] = pd.arrays.ArrowExtensionArray(pa.array(levels))
    elif "z_level" in obs and obs["z_level"].isna().any():
        raise ReaderFormatError(
            context=context,
            path=path,
            found="missing z_level",
            expected="complete cell Z levels or a native summary supplying them",
        )


def build_table(  # noqa: PLR0913 - Ordered sources and the common row filter.
    cells: Cells,
    counts: Counts,
    store: CellStore | None,
    analysis: Analysis | None,
    *,
    context: ReaderErrorContext,
    keep: NDArray[np.bool_] | None = None,
) -> ad.AnnData:
    """Construct AnnData once from aligned data, filtering all rows together.

    Reconcile any segmentation annotations against the complete cells
    table. Apply the geometry filter to expression, observations and
    analysis with the same row order. Store XY centroids in micrometres.
    """
    path = cells.path

    def error(*, found: str, expected: str) -> ReaderFormatError:
        """Tie count and annotation disagreements to the cells-table artifact."""
        return ReaderFormatError(context=context, path=path, found=found, expected=expected)

    barcodes = counts.axes.barcodes
    conflicts = [name for name in READER_OBS if name in cells.frame]
    if conflicts:
        raise error(found=f"reserved columns {conflicts!r}", expected="no reader-owned names")

    obs = cells.frame.set_axis(barcodes)
    obs.columns = sanitize_column_names(
        list(obs.columns), source="xenium: the cells table header", reserved=(*CELL_COLUMNS, *READER_OBS)
    )

    if store is not None and store.nucleus_centroids is not None:
        # Arrow-backed like the cells columns; pa.array keeps NaN centroids as NaN, not null.
        obs["label_id"] = pd.arrays.ArrowExtensionArray(pa.array(store.cell_labels))
        obs["nucleus_centroid_x"] = pd.arrays.ArrowExtensionArray(pa.array(store.nucleus_centroids[:, 0]))
        obs["nucleus_centroid_y"] = pd.arrays.ArrowExtensionArray(pa.array(store.nucleus_centroids[:, 1]))
        if "nucleus_count" not in obs and store.nucleus_counts is not None:
            obs["nucleus_count"] = pd.arrays.ArrowExtensionArray(pa.array(store.nucleus_counts))
        if store.cell_methods is not None:
            if "segmentation_method" in obs and not np.array_equal(
                obs["segmentation_method"].to_numpy(dtype=np.str_), store.cell_methods
            ):
                raise error(found="segmentation_method differing from cells.zarr.zip", expected="equal methods")
            obs["segmentation_method"] = pd.Series(store.cell_methods, index=obs.index, dtype=STRING_DTYPE)

    _merge_z_level(obs, store.z_level if store is not None else None, path=path, context=context)

    matrix = counts.matrix
    if keep is not None:
        matrix = matrix[keep]
        obs = obs.iloc[keep]

    table = ad.AnnData(X=matrix, obs=obs, var=counts.var)
    table.obsm["spatial"] = obs[["x_centroid", "y_centroid"]].to_numpy(dtype=np.float64)
    positions: PositionsMetadata = {
        "schema_version": 1,
        "coordinates": {
            "spatial": {
                "axes": ["x", "y"],
                "units": "micrometer",
                "frame": "global",
                "position": "vendor cell centroid",
                "calibration": {"global": "Xenium cells x_centroid/y_centroid in micrometres"},
            }
        },
    }
    table.uns[POSITIONS_KEY] = positions

    if analysis is not None:
        _add_analysis(table, analysis, path, context, keep)
    return table


def _add_analysis(
    table: ad.AnnData, analysis: Analysis, path: Path, context: ReaderErrorContext, keep: NDArray[np.bool_] | None
) -> None:
    """Add clusterings as ``obs`` columns and projections as ``obsm`` arrays."""
    obs = cast("pd.DataFrame", table.obs)
    shadowed = [method for method in analysis.clusters if method in obs]
    if shadowed:
        raise ReaderFormatError(
            context=replace(context, artifact="analysis"),
            path=path,
            found=f"clusterings {shadowed!r} named like cell annotations",
            expected="distinct analysis and annotation names",
        )
    methods = sanitize_column_names(
        list(analysis.clusters), source="xenium: the analysis clustering methods", reserved=(*obs.columns, "region")
    )
    for name, values in zip(methods, analysis.clusters.values(), strict=True):
        obs[name] = values if keep is None else values[keep]
    if analysis.diffexp:
        table.uns["diffexp"] = analysis.diffexp
    for name, values in analysis.projections.items():
        table.obsm[name] = values if keep is None else values[keep]


def link_table(
    table: ad.AnnData, target: TableTarget | None, expected: pd.Index | None, *, context: ReaderErrorContext
) -> ad.AnnData:
    """Prepare annotations in place and link by mask label or shape cell ID when requested."""
    obs = cast("pd.DataFrame", table.obs)
    if target is not None:
        region: str = target
        obs["region"] = pd.Categorical.from_codes(np.zeros(len(obs), dtype=np.int8), categories=pd.Index([region]))

    prepare_anndata_dataframe(obs, context=context)
    prepare_anndata_dataframe(cast("pd.DataFrame", table.var), context=context)
    if target is None:
        return table
    return parse_linked_table(
        table,
        TableLinkage((target,), "region", "label_id" if target == "cell_labels" else CELL_ID),
        context=context,
        expected_instance_ids=None if expected is None else {target: expected},
    )
