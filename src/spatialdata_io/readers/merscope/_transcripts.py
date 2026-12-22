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

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
from dask.dataframe.utils import make_meta
from spatialdata.transformations import Identity

from spatialdata_io.readers._utils.csv.blocks import read_csv_blocks
from spatialdata_io.readers._utils.csv.header import csv_header
from spatialdata_io.readers._utils.errors import ReaderFormatError, reading
from spatialdata_io.readers._utils.points import categorize_features, parse_transcript_points
from spatialdata_io.readers.merscope._counts import read_count_schema
from spatialdata_io.readers.merscope._layout import COUNTS, TRANSCRIPTS
from spatialdata_io.readers.merscope._schemas import transcript_types, validate_transcript_fields

if TYPE_CHECKING:
    import dask.dataframe as dd

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.merscope._layout import TranscriptSource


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
    with reading(TRANSCRIPTS, path):
        validate_transcript_fields(frame)
        frame["gene"] = categorize_features(frame["gene"], features)
        # PointsModel requires native NumPy coordinate columns.
        for axis in ("global_x", "global_y"):
            frame[axis] = frame[axis].to_numpy(dtype=np.float64)
        names = {"global_x": "x", "global_y": "y", "global_z": "z_raw"}
        if assignment == "original":
            names["cell_id"] = "original_cell_id"
        elif cell_population is not None:
            _validate_assignments(frame["cell_id"], cell_population)
        return frame.rename(columns=names)


def _validate_assignments(identifiers: pd.Series, cell_population: pd.Index) -> None:
    """Require every assigned event to name a cell of the current population."""
    # An Arrow-string population index builds its hash table once for all partitions.
    assigned = pd.Index(identifiers[identifiers.ne("-1")])
    if (cell_population.get_indexer(assigned) < 0).any():
        message = "Expected current cell IDs or the -1 unassigned sentinel. Found unknown assigned cells."
        raise ReaderFormatError(message)


@dataclass(frozen=True, slots=True)
class TranscriptProjection:
    """Keep the lazy events paired with their validated vocabulary until cell owners are known."""

    source: TranscriptSource
    counts: pa.Schema
    frame: dd.DataFrame


def project_transcripts(source: TranscriptSource) -> TranscriptProjection:
    """Check both headers before reading cell data or decoding any events."""
    counts = read_count_schema(source.vocabulary)
    with reading(TRANSCRIPTS, source.path):
        names = csv_header(source.path)
        schema = pa.schema(transcript_types(names))
    frame = read_csv_blocks(source.path, header=names, schema=schema, identity=TRANSCRIPTS)
    return TranscriptProjection(source, counts, frame)


def build_transcripts(events: TranscriptProjection, cell_population: pd.Index | None = None) -> dd.DataFrame:
    """Use the event vocabulary and check current assignments only when owners are known.

    The feature panel comes from the count file paired with these events.
    Only current assignments can provide the points instance key. Original
    instrument IDs alongside VPT cells remain independent annotations.
    """
    source = events.source
    linked = source.assignment == "current" and "cell_id" in events.frame.columns
    normalize = partial(
        normalize_transcript_partition,
        features=pd.Index(events.counts.names[1:]),
        path=source.path,
        assignment=source.assignment,
        cell_population=cell_population if linked else None,
    )
    normalized = events.frame.map_partitions(normalize, meta=normalize(make_meta(events.frame).copy()))

    with reading(COUNTS, source.vocabulary):
        return parse_transcript_points(
            normalized,
            axes="xy",
            feature_key="gene",
            instance_key="cell_id" if linked else None,
            transformations={"global": Identity()},
        )
