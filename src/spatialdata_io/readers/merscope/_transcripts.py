"""Build lazy transcript points from ``detected_transcripts.csv``.

The CSV is split into newline-aligned byte blocks; each partition decodes only
the projected columns with Arrow types (``_schemas.transcript_types``) and
normalizes them on compute, so building the points reads only the header.
Every record must fit one physical line: quoted commas and quotes are allowed,
quoted newlines are not. Records must have the full header width, even in
columns that are not read.

``global_x``/``global_y`` become float64 ``x``/``y`` in micrometres, in the
``global`` frame (identity). ``global_z`` is a float64 z-stack position and
stays the annotation ``z_raw``. ``gene`` is categorical in the order of the paired count
header, which includes controls and features without counts; an unknown gene
fails when its partition is computed. Assignments to current cells are
``cell_id`` (the instance key, checked against the current cell population when
a table or footprints establish it). Original instrument events read beside VPT cells keep
their assignments as ``original_cell_id``, which refers to no returned element.

References
----------
https://vizgen.github.io/vizgen-postprocessing/output_data_formats/detected_transcripts_format.html
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
from dask.dataframe.utils import make_meta
from spatialdata.models import PointsModel
from spatialdata.transformations import Identity

from spatialdata_io.readers._utils.csv.blocks import read_csv_blocks
from spatialdata_io.readers._utils.csv.header import csv_header
from spatialdata_io.readers._utils.errors import ReaderErrorContext
from spatialdata_io.readers._utils.points import (
    categorize_features,
    require_known_categories,
    suppress_points_index_warning,
)
from spatialdata_io.readers.merscope._schemas import (
    COUNTS,
    STRING_DTYPE,
    TRANSCRIPTS,
    schema_error,
    transcript_types,
    validate_transcript_fields,
)

if TYPE_CHECKING:
    import dask.dataframe as dd

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.merscope._layout import TranscriptSource

_CONTEXT = ReaderErrorContext("merscope", TRANSCRIPTS)


def normalize_transcript_partition(
    frame: pd.DataFrame,
    *,
    features: pd.Index,
    path: ArtifactFile,
    assignment: Literal["current", "original"],
    cell_population: pd.Index | None = None,
) -> pd.DataFrame:
    """Validate one owned partition and name its assignments by their provenance.

    ``cell_population`` is the unique Arrow-string index of current cells;
    assigned events must belong to it. ``None`` skips the check.
    """
    validate_transcript_fields(frame, path)
    categories = categorize_features(frame["gene"], features)
    if categories is None:
        raise schema_error(
            path, TRANSCRIPTS, found="unknown gene names", expected="the complete source feature vocabulary"
        )
    frame["gene"] = categories
    for column, axis in (("global_x", "x"), ("global_y", "y")):
        # PointsModel requires native NumPy coordinate columns.
        frame[axis] = frame.pop(column).to_numpy(dtype=np.float64)
    for column in ("global_z", "fov", "barcode_id"):
        if column in frame:
            frame["z_raw" if column == "global_z" else column] = frame.pop(column)
    if "cell_id" in frame:
        identifiers = frame.pop("cell_id")
        if assignment == "current" and cell_population is not None:
            _validate_assignments(identifiers, cell_population, path)
        frame["original_cell_id" if assignment == "original" else "cell_id"] = identifiers
    return frame


def _validate_assignments(identifiers: pd.Series, cell_population: pd.Index, path: ArtifactFile) -> None:
    """Require every assigned event to name a cell of the current population."""
    # An Arrow-string population index builds its hash table once for all partitions.
    assigned = pd.Index(identifiers[identifiers.ne("-1")])
    if (cell_population.get_indexer(assigned) < 0).any():
        raise schema_error(
            path,
            TRANSCRIPTS,
            found="unknown assigned cells",
            expected="current cell IDs or the -1 unassigned sentinel",
        )


def project_transcripts(path: ArtifactFile) -> dd.DataFrame:
    """Bind the event projection without reading transcript records."""
    names = csv_header(path, context=_CONTEXT)
    schema = pa.schema(transcript_types(names, path))
    return read_csv_blocks(path, header=names, schema=schema, context=_CONTEXT)


def build_transcripts(
    source: TranscriptSource,
    dataframe: dd.DataFrame,
    *,
    features: tuple[str, ...],
    cell_population: pd.Index | None,
) -> dd.DataFrame:
    """Use the event vocabulary and check current assignments only when owners are known.

    The feature panel comes from the count file paired with these events.
    Only current assignments can provide the points instance key. Original
    instrument IDs alongside VPT cells remain independent annotations.
    """
    path = source.path
    vocabulary = pd.Index(features)
    population = None if cell_population is None else pd.Index(cell_population, dtype=STRING_DTYPE)

    meta = normalize_transcript_partition(
        make_meta(dataframe).copy(),
        features=vocabulary,
        path=path,
        assignment=source.assignment,
        cell_population=population,
    )

    normalized = dataframe.map_partitions(
        normalize_transcript_partition,
        features=vocabulary,
        path=path,
        assignment=source.assignment,
        cell_population=population,
        meta=meta,
    )

    require_known_categories(normalized["gene"], context=ReaderErrorContext("merscope", COUNTS), path=source.vocabulary)

    # Unsorted independent partitions are intentional. Known feature categories
    # and sort=False avoid the public model's eager category/index scans.
    with suppress_points_index_warning():
        return PointsModel.parse(
            normalized,
            coordinates={"x": "x", "y": "y"},
            feature_key="gene",
            instance_key="cell_id" if source.assignment == "current" and "cell_id" in dataframe.columns else None,
            transformations={"global": Identity()},
            sort=False,
        )
