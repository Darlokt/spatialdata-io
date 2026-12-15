"""Build the cell table from ``cell_by_gene.csv`` and ``cell_metadata.csv``.

Rows and features follow count file order. Metadata is aligned to those rows
by exact cell identity. Both files must describe the same cells.

``Blank-<nonnegative integer>`` controls move from ``X`` to CSR ``obsm["blank"]``
with their names in ``uns["blank_names"]``. Expression and controls share one
dtype, float32 through 2**24 and float64 through 2**53.
Centroids ``center_x``/``center_y`` become ``obsm["spatial"]`` (float64
micrometres, ``global`` frame). Metadata column names that a SpatialData table
does not accept are sanitized with one warning.

The table links to cell footprints through ``cells_region`` and ``EntityID``
when they are returned. Cells dropped by the footprint geometry policy are
removed from the table first. With only plane shapes, the table is unlinked.

References
----------
https://vizgen.github.io/vizgen-postprocessing/output_data_formats/entity_metadata_format.html
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import anndata as ad
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
from scipy import sparse

from spatialdata_io._positions import POSITIONS_KEY, PositionsMetadata
from spatialdata_io.readers._utils.csv.header import csv_errors, csv_header
from spatialdata_io.readers._utils.csv.streams import open_csv_stream
from spatialdata_io.readers._utils.errors import ReaderErrorContext
from spatialdata_io.readers._utils.names import sanitize_column_names
from spatialdata_io.readers._utils.table.annotations import constant_categorical, prepare_anndata_dataframe
from spatialdata_io.readers._utils.table.counts import finalize_count_arrays
from spatialdata_io.readers._utils.table.linkage import parse_linked_table
from spatialdata_io.readers._utils.table.membership import TableLinkage
from spatialdata_io.readers.merscope._counts import read_count_schema, read_counts
from spatialdata_io.readers.merscope._schemas import (
    METADATA,
    OUTPUT_ANNOTATIONS,
    STRING_DTYPE,
    blank_columns,
    metadata_types,
    normalize_metadata,
    schema_error,
    validate_output_annotations,
)

if TYPE_CHECKING:
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.merscope._geometry import CellFootprints
    from spatialdata_io.readers.merscope._layout import Acquisition, TableFiles

_METADATA_CONTEXT = ReaderErrorContext("merscope", METADATA)
_TABLE_CONTEXT = ReaderErrorContext("merscope", "cell table")
# Columns whose names the reader relies on or generates; source columns that
# equal one ignoring case are renamed rather than these.
_READER_OBS_COLUMNS = ("EntityID", "center_x", "center_y", *OUTPUT_ANNOTATIONS)


@dataclass(frozen=True, slots=True)
class Cells:
    """Original, aligned cells before any footprint drops or separation of controls."""

    expression: sparse.csr_array
    observations: pd.DataFrame
    features: tuple[str, ...]
    annotations: dict[str, str]
    metadata_path: ArtifactFile


def _read_metadata(path: ArtifactFile, types: dict[str, pa.DataType]) -> pd.DataFrame:
    """Read typed eager annotations, preserving additional source fields literally."""
    with (
        open_csv_stream(path, context=_METADATA_CONTEXT, compressed=False) as handle,
        csv_errors(context=_METADATA_CONTEXT, path=path),
    ):
        source = pacsv.read_csv(
            handle,
            parse_options=pacsv.ParseOptions(newlines_in_values=True),
            convert_options=pacsv.ConvertOptions(
                column_types=types, include_columns=list(types), null_values=[""], strings_can_be_null=False
            ),
        )

    return normalize_metadata(source.to_pandas(types_mapper=pd.ArrowDtype), path)


def read_cells(
    files: TableFiles, acquisition: Acquisition, *, linked: bool, shared_counts: pa.Schema | None = None
) -> Cells:
    """Align metadata to count rows and reject conflicting acquisition or region annotations.

    A shared count schema is valid only for transcripts from this same
    segmentation. Check the original population and reserved columns
    before any geometry policy can hide a conflicting cell.
    """
    counts = shared_counts if shared_counts is not None else read_count_schema(files.counts)
    types = metadata_types(csv_header(files.metadata, context=_METADATA_CONTEXT), files.metadata)

    expression, identities = read_counts(files.counts, counts)
    observations = _read_metadata(files.metadata, types)

    if not observations.index.equals(identities):
        positions = observations.index.get_indexer(identities)
        if len(observations) != len(identities) or (positions < 0).any():
            raise schema_error(
                files.metadata,
                METADATA,
                found="different cell populations",
                expected="identical count and metadata IDs",
            )
        observations = observations.iloc[positions]

    observations.columns = sanitize_column_names(
        list(observations.columns), source="merscope: the cell_metadata.csv header", reserved=_READER_OBS_COLUMNS
    )
    annotations = {
        key: value
        for key, value in (
            ("region", acquisition.region_id),
            ("slide", acquisition.slide_id),
            ("dataset_id", acquisition.dataset_id),
        )
        if value is not None
    }
    if linked:
        annotations["cells_region"] = "cell_boundaries"
    validate_output_annotations(observations, annotations, path=files.metadata)
    return Cells(expression, observations, tuple(counts.names[1:]), annotations, files.metadata)


def build_table(cells: Cells, footprints: CellFootprints | None) -> ad.AnnData:
    """Remove dropped footprint owners before separating controls and linking retained cells.

    The retained rows determine the common precision of expression and
    blank controls. Both partitions keep their original feature order.
    An empty partition still has one row per retained cell. Only a
    whole-cell footprint can serve as the table target.
    """
    observations = cells.observations
    expression = cells.expression
    features = cells.features

    if footprints is not None and len(footprints.source_ids) != len(footprints.shapes):
        keep = observations.index.isin(footprints.shapes.index)
        observations = observations.loc[keep]
        # Dropped rows may have held the only counts that needed float64.
        (expression,) = finalize_count_arrays((expression[keep],), context=_TABLE_CONTEXT, path=cells.metadata_path)

    is_blank = np.asarray(blank_columns(features), dtype=np.bool_)
    genes = [name for name, blank in zip(features, is_blank, strict=True) if not blank]
    blanks = [name for name, blank in zip(features, is_blank, strict=True) if blank]
    if not is_blank.any():
        gene_counts = expression
        blank_counts = sparse.csr_array((len(observations), 0), dtype=expression.dtype)
    elif is_blank.all():
        gene_counts = sparse.csr_array((len(observations), 0), dtype=expression.dtype)
        blank_counts = expression
    else:
        gene_counts = expression[:, ~is_blank]
        blank_counts = expression[:, is_blank]

    positions: PositionsMetadata = {
        "schema_version": 1,
        "coordinates": {
            "spatial": {
                "axes": ["x", "y"],
                "units": "micrometer",
                "frame": "global",
                "position": "vendor cell centroid",
                "calibration": {"global": "Vizgen cell_metadata center_x/center_y in micrometres"},
            }
        },
    }

    spatial = observations[["center_x", "center_y"]].to_numpy(dtype=np.float64)
    for name, value in cells.annotations.items():
        observations[name] = constant_categorical(value, len(observations))
    observations["EntityID"] = pd.Series(observations.index, index=observations.index, dtype=STRING_DTYPE)

    table = ad.AnnData(
        X=gene_counts,
        obs=prepare_anndata_dataframe(observations, context=_TABLE_CONTEXT),
        var=prepare_anndata_dataframe(pd.DataFrame(index=pd.Index(genes)), context=_TABLE_CONTEXT),
        uns={POSITIONS_KEY: positions, "blank_names": blanks},
    )
    table.obsm["blank"] = blank_counts
    table.obsm["spatial"] = spatial

    if footprints is None:
        return table
    target = cells.annotations["cells_region"]
    return parse_linked_table(
        table,
        TableLinkage((target,), "cells_region", "EntityID"),
        expected_instance_ids={target: footprints.shapes.index},
        context=_TABLE_CONTEXT,
        path=cells.metadata_path,
    )
