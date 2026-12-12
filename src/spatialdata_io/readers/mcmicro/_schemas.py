"""Assign channel, measurement and annotation roles before numeric conversion.

The original labsyspharm ``markers.csv`` requires ``marker_name``. nf-core
requires unique names and cycle/channel pairs. Its prelude report stores
one field per row, keyed by ``row_id`` and ``variable_name``. Backsub
0.4.1 keeps source channels while 0.5.1 renumbers the reduced panel.

For MCQuant, suffix all occurrences of repeated marker names in input
order. A morphology or generated property can overwrite a channel mean
before CSV export. Reject ambiguous roles even if only one field survived.

Read ``CellID`` as positive uint64 within the target dtype range. Check
zero-based XY centroids against the label extent, with X bounded by width.
Only optional morphology permits empty numeric fields. Preserve additional
annotations as literal strings.

References
----------
- `nf-core/mcmicro 2.0.0 marker validation
  <https://github.com/nf-core/mcmicro/blob/2.0.0/subworkflows/local/utils_nfcore_mcmicro_pipeline/main.nf#L191-L218>`_
- `Backsub 0.4.1 retained markers
  <https://github.com/SchapiroLabor/background_subtraction/blob/v0.4.1/background_sub.py#L412-L421>`_
- `Backsub 0.5.1 channel numbering
  <https://github.com/SchapiroLabor/background_subtraction/blob/v0.5.1/backsub/background_sub.py#L377-L387>`_
- `MCQuant 1.6.0 mask and intensity columns
  <https://github.com/labsyspharm/quantification/blob/1.6.0/mcquant/SingleCellDataExtraction.py>`_
- `scikit-image region properties
  <https://scikit-image.org/docs/stable/api/skimage.measure.html#skimage.measure.regionprops>`_
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

PanelFormat = Literal["markers", "nf_core", "prelude", "nf_core_backsub"]

STRING_DTYPE = pd.ArrowDtype(pa.string())

MARKER_NAME = "marker_name"
CELL_ID = "CellID"
REGION_KEY = "region"
CENTROIDS = ("X_centroid", "Y_centroid")
# MCQuant's regionprops columns at revision 61a1f539665864d7a2896c6754d90de404c16759.
MORPHOLOGY = frozenset(
    {
        *CENTROIDS,
        "column_centroid",
        "row_centroid",
        "Area",
        "MajorAxisLength",
        "MinorAxisLength",
        "Eccentricity",
        "Solidity",
        "Extent",
        "Orientation",
    }
)

MARKERS_CONTEXT = ReaderErrorContext("mcmicro", "markers")
QUANTIFICATION_CONTEXT = ReaderErrorContext("mcmicro", "quantification")


def validate_columns(columns: Sequence[str], path: ArtifactFile, *, context: ReaderErrorContext) -> None:
    """Reject empty and NUL-containing field names after duplicate checks."""
    if not columns or any(not name or "\x00" in name for name in columns):
        raise ReaderFormatError(
            context=context, path=path, found=f"header {list(columns)!r}", expected="nonempty field names"
        )


def marker_types(columns: Sequence[str], path: ArtifactFile) -> pa.Schema:
    """Require the marker-name field and preserve every panel column as exact text."""
    validate_columns(columns, path, context=MARKERS_CONTEXT)
    if MARKER_NAME not in columns:
        raise ReaderFormatError(
            context=MARKERS_CONTEXT, path=path, found=f"columns {list(columns)!r}", expected=f"a {MARKER_NAME!r} column"
        )
    return pa.schema([(name, pa.string()) for name in columns])


@dataclass(frozen=True, slots=True)
class MarkerPanel:
    """Own canonical MCQuant feature IDs and the complete marker annotations."""

    features: tuple[str, ...]
    var: pd.DataFrame


def canonical_markers(names: Sequence[str]) -> tuple[str, ...]:
    """Suffix every occurrence of a repeated marker exactly as MCQuant does."""
    counts = Counter(names)
    occurrences: Counter[str] = Counter()
    features: list[str] = []
    for name in names:
        occurrences[name] += 1
        features.append(f"{name}_{occurrences[name]}" if counts[name] > 1 else name)
    return tuple(features)


def _panel_error(path: ArtifactFile, found: str, expected: str) -> ReaderFormatError:
    """Report the offending marker declaration in its source file."""
    return ReaderFormatError(context=MARKERS_CONTEXT, path=path, found=found, expected=expected)


def report_panel(frame: pd.DataFrame, path: ArtifactFile) -> pd.DataFrame:
    """Reconstruct only channel identity and removal fields in input row order."""
    keys = ["marker_name", "cycle_number", "channel_number", "remove"]
    rows = frame.loc[frame["variable_name"].isin(keys)]
    if rows.duplicated(["row_id", "variable_name"]).any():
        raise _panel_error(path, "duplicate row and variable", "one value per marker field")
    wide = rows.pivot(  # noqa: PD010, RUF100 - No aggregation of literal fields.
        index="row_id", columns="variable_name", values="value"
    ).sort_index()
    if (
        wide.index.tolist() != list(range(1, len(wide) + 1))
        or not set(keys[:3]).issubset(wide.columns)
        or wide[keys[:3]].isna().any().any()
    ):
        raise _panel_error(
            path, "incomplete marker report", "contiguous row_id from 1 with marker, cycle and channel or markers_file"
        )
    if wide[MARKER_NAME].isin(["nan", "NaT", "None", "<NA>"]).any():
        raise _panel_error(path, "ambiguous report marker", "explicit original names via markers_file")
    wide.columns.name = None
    return wide.loc[:, [k for k in keys if k in wide]]


def _numbers(frame: pd.DataFrame, key: str, path: ArtifactFile) -> list[int]:
    """Parse positive decimal panel identifiers without accepting leading zeros."""
    if key not in frame or not frame[key].str.fullmatch("[1-9][0-9]{0,18}").all():
        raise _panel_error(path, f"missing or invalid {key}", "positive decimal channel and cycle identifiers")
    return [int(value) for value in frame[key]]


def validate_reduction(
    original: MarkerPanel | None, reduced: MarkerPanel, path: ArtifactFile, *, nf_core: bool
) -> None:
    """Check the corrected marker panel against Backsub's numbering convention.

    Labsyspharm exports renumber the surviving channels. The supported
    nf-core workflow preserves source channel and cycle identifiers.
    An available original panel also fixes the retained marker order.
    """
    numbers = _numbers(reduced.var, "channel_number", path)
    if not nf_core and numbers != list(range(1, len(numbers) + 1)):
        raise _panel_error(path, f"channel numbers {numbers}", "renumbered Backsub channels 1 through N")
    if original is None:
        return

    frame = original.var
    if "remove" in frame:
        flags = frame["remove"].fillna("").str.lower()
        if not flags.isin(["true", "false", "1", "0", "nan", ""]).all():
            raise _panel_error(path, "invalid remove value", "boolean remove flags")
        frame = frame.loc[~flags.isin(["true", "1"])]
    elif frame[MARKER_NAME].is_unique:
        frame = frame.loc[frame[MARKER_NAME].isin(reduced.var[MARKER_NAME])]

    if frame[MARKER_NAME].tolist() != reduced.var[MARKER_NAME].tolist():
        raise _panel_error(path, "inconsistent reduced markers", "the original surviving markers in plane order")
    if nf_core and (
        _numbers(frame, "channel_number", path) != numbers
        or frame["cycle_number"].tolist() != reduced.var["cycle_number"].tolist()
    ):
        raise _panel_error(path, "renumbered nf-core channels", "original surviving cycle and channel numbers")


def normalize_markers(frame: pd.DataFrame, path: ArtifactFile, *, panel_format: PanelFormat = "markers") -> MarkerPanel:
    """Index the owned marker panel in place with unique MCQuant feature IDs.

    Repeated names receive suffixes in the original markers format.
    nf-core panels require unique names and cycle/channel pairs. Background
    subtraction can leave gaps in the original numbering.
    """
    if frame.empty:
        raise ReaderFormatError(
            context=MARKERS_CONTEXT, path=path, found="no markers", expected="one row per registered image channel"
        )

    names = frame[MARKER_NAME]
    if names.eq("").any() or names.str.contains("\x00", regex=False).any():
        raise ReaderFormatError(
            context=MARKERS_CONTEXT,
            path=path,
            found="empty or NUL-containing marker names",
            expected="nonempty marker names",
        )

    if panel_format != "markers":
        channels = _numbers(frame, "channel_number", path)
        cycles = _numbers(frame, "cycle_number", path)
        if panel_format != "nf_core_backsub" and (
            channels[0] != 1 or any(b - a not in {0, 1} for values in (channels, cycles) for a, b in pairwise(values))
        ):
            raise _panel_error(
                path, "out-of-order nf-core markers", "channels starting at one and consecutive channels and cycles"
            )
        if not names.is_unique or len(set(zip(cycles, channels, strict=True))) != len(frame):
            raise _panel_error(path, "duplicate nf-core marker or cycle/channel", "unique markers and plane identities")

    features = canonical_markers(names.tolist())
    if len(set(features)) != len(features):
        raise ReaderFormatError(
            context=MARKERS_CONTEXT,
            path=path,
            found=f"MCQuant feature IDs {list(features)!r} with generated collisions",
            expected="unique IDs after suffixing repeated marker names",
        )

    # Preserve the source text of channel numbers and annotations through linkage.
    frame.index = pd.Index(features, dtype=STRING_DTYPE)
    return MarkerPanel(features, frame)


@dataclass(frozen=True, slots=True)
class QuantificationColumns:
    """Partition one MCQuant header by declared role, in source order."""

    types: pa.Schema
    features: tuple[str, ...]
    morphology: tuple[str, ...]
    text: tuple[str, ...]


def _property_names(options: str, features: tuple[str, ...], path: ArtifactFile) -> set[str]:
    """Expand generated property names to detect collisions with marker means before import."""
    names = set(MORPHOLOGY) | {CELL_ID}
    for match in re.finditer(r"--(mask|intensity)_props(.*?)(?=\s+-|$)", options):
        kind, raw = match.groups()
        values = raw.removeprefix("=").split()
        allowed = {"perimeter", "bbox"} if kind == "mask" else {"intensity_max"}
        if not values or set(values) - allowed:
            raise ReaderFormatError(
                context=QUANTIFICATION_CONTEXT,
                path=path,
                found=f"unsupported {kind} properties",
                expected=f"literal properties from {sorted(allowed)}",
            )
    # A report may omit custom flags. Reserve ambiguous generated names even
    # when the surviving CSV has no duplicate header.
    names.update(("perimeter", *(f"bbox-{i}" for i in range(4))))
    names.update(f"{name}_intensity_max" for name in features)
    return names


def quantification_columns(
    columns: Sequence[str], features: tuple[str, ...], path: ArtifactFile, options: str = ""
) -> QuantificationColumns:
    """Assign each MCQuant header field to expression, morphology or annotation.

    The marker panel fixes feature order. Reject marker names that could
    have been overwritten by generated properties, even if the CSV header
    contains only one occurrence of the name.
    """
    validate_columns(columns, path, context=QUANTIFICATION_CONTEXT)
    feature_set = set(features)
    conflicts = sorted(feature_set.intersection(_property_names(options, features, path)))
    if conflicts:
        raise ReaderFormatError(
            context=QUANTIFICATION_CONTEXT,
            path=path,
            found=f"canonical marker IDs {conflicts!r} overlap required quantification fields",
            expected="marker IDs distinct from identity, morphology and generated property fields",
        )

    missing = [name for name in (CELL_ID, *features, *CENTROIDS) if name not in columns]
    if missing:
        raise ReaderFormatError(
            context=QUANTIFICATION_CONTEXT,
            path=path,
            found=f"missing columns {missing!r}",
            expected=f"{CELL_ID!r}, every canonical marker and both centroids",
        )
    if REGION_KEY in columns:
        raise ReaderFormatError(
            context=QUANTIFICATION_CONTEXT,
            path=path,
            found=f"a source {REGION_KEY!r} column",
            expected="no reader-owned linkage column",
        )

    # The panel defines the expression columns. Other numeric fields describe morphology.
    numeric_types = dict.fromkeys(feature_set | MORPHOLOGY, pa.float64())
    numeric_types[CELL_ID] = pa.uint64()
    schema = pa.schema([(name, numeric_types.get(name, pa.string())) for name in columns])
    annotations = [name for name in columns if name != CELL_ID and name not in feature_set]
    return QuantificationColumns(
        schema,
        features,
        tuple(name for name in annotations if name in MORPHOLOGY),
        tuple(name for name in annotations if name not in MORPHOLOGY),
    )


def validate_measurements(
    batch: pa.RecordBatch,
    columns: QuantificationColumns,
    label_dtype: np.dtype[np.integer],
    path: ArtifactFile,
    shape: tuple[int, int],
) -> None:
    """Validate required values, positive label IDs and finite nullable morphology."""
    for name in (CELL_ID, *columns.features, *CENTROIDS):
        if batch.column(name).null_count:
            raise ReaderFormatError(
                context=QUANTIFICATION_CONTEXT,
                path=path,
                found=f"missing {name!r} values",
                expected=f"nonempty required {name!r} fields",
            )

    identifiers = batch.column(CELL_ID)
    if pc.call_function("min", [identifiers]).as_py() == 0:
        raise ReaderFormatError(
            context=QUANTIFICATION_CONTEXT,
            path=path,
            found="zero CellID",
            expected="positive integer label IDs; zero is background",
        )
    maximum = pc.call_function("max", [identifiers]).as_py()
    limit = np.iinfo(label_dtype).max
    if maximum is not None and maximum > limit:
        raise ReaderFormatError(
            context=QUANTIFICATION_CONTEXT,
            path=path,
            found=f"{CELL_ID!r} value {maximum} above {limit}",
            expected=f"positive integer {CELL_ID!r} values representable as {label_dtype}",
        )

    _validate_morphology(batch, columns, path, shape)


def _validate_morphology(
    batch: pa.RecordBatch, columns: QuantificationColumns, path: ArtifactFile, shape: tuple[int, int]
) -> None:
    """Validate region properties in the original mask grid.

    Centroids are zero-based pixel indices, so X ends at width minus one
    and Y at height minus one. Optional morphology can be entirely absent
    in a batch, in which case there are no extrema to check.
    """
    height, width = shape
    bounds = {
        "X_centroid": (0, width - 1),
        "Y_centroid": (0, height - 1),
        "column_centroid": (0, width - 1),
        "row_centroid": (0, height - 1),
        "MajorAxisLength": (0, math.inf),
        "MinorAxisLength": (0, math.inf),
        "Eccentricity": (0, 1),
        "Extent": (0, 1),
        "Solidity": (0, 1),
        "Orientation": (-math.pi / 2, math.pi / 2),
        "Area": (1, height * width),
    }

    for name in columns.morphology:
        # Arrow reductions skip nulls; optional empty morphology fields remain missing.
        if pc.call_function("all", [pc.call_function("is_finite", [batch.column(name)])]).as_py() is False:
            raise ReaderFormatError(
                context=QUANTIFICATION_CONTEXT,
                path=path,
                found=f"nonfinite {name!r} values",
                expected="finite morphology and centroids; only optional morphology may be empty",
            )

        low, high = bounds[name]
        limits = pc.call_function("min_max", [batch.column(name)]).as_py()
        if limits["min"] is not None and (limits["min"] < low or limits["max"] > high):
            raise ReaderFormatError(
                context=QUANTIFICATION_CONTEXT,
                path=path,
                found=f"{name} range {limits}",
                expected=f"{name} in [{low}, {high}] on YX {shape}",
            )


def validate_position_columns(columns: QuantificationColumns, *, multiple: bool, path: ArtifactFile) -> None:
    """Reject imported fields that would collide with generated per-row frames."""
    if multiple and {"spatial_frame", "spatial_pixel_frame"}.intersection(columns.types.names):
        raise ReaderFormatError(
            context=QUANTIFICATION_CONTEXT,
            path=path,
            found="existing spatial_frame or spatial_pixel_frame column",
            expected="unoccupied generated position frame columns",
        )
