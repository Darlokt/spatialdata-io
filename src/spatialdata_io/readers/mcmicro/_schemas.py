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

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity

if TYPE_CHECKING:
    from collections.abc import Sequence


PanelFormat = Literal["markers", "nf_core", "prelude", "nf_core_backsub"]

STRING_DTYPE = pd.ArrowDtype(pa.string())
_REPORT_SCHEMA = pa.schema([("row_id", pa.uint64()), ("variable_name", pa.string()), ("value", pa.string())])

MARKER_NAME = "marker_name"
CELL_ID = "CellID"
REGION_KEY = "region"
CENTROIDS = ("X_centroid", "Y_centroid")
# MCQuant's regionprops columns at revision 61a1f539665864d7a2896c6754d90de404c16759.
_X_CENTROIDS = (CENTROIDS[0], "column_centroid")
_Y_CENTROIDS = (CENTROIDS[1], "row_centroid")
_FIXED_BOUNDS = {
    "MajorAxisLength": (0, math.inf),
    "MinorAxisLength": (0, math.inf),
    "Eccentricity": (0, 1),
    "Extent": (0, 1),
    "Solidity": (0, 1),
    "Orientation": (-math.pi / 2, math.pi / 2),
}
MORPHOLOGY = frozenset({*_FIXED_BOUNDS, *_X_CENTROIDS, *_Y_CENTROIDS, "Area"})

MARKERS_CONTEXT = SourceIdentity("mcmicro", "markers")
QUANTIFICATION_CONTEXT = SourceIdentity("mcmicro", "quantification")


def validate_columns(columns: Sequence[str]) -> None:
    """Reject empty and NUL-containing field names after duplicate checks."""
    if not columns or any(not name or "\x00" in name for name in columns):
        message = f"Expected nonempty field names. Found header {list(columns)!r}."
        raise ReaderFormatError(message)


def marker_types(columns: Sequence[str], *, report: bool = False) -> pa.Schema:
    """Project the long nf-core report or retain every wide panel field as text."""
    if not report:
        validate_columns(columns)
    required = _REPORT_SCHEMA.names if report else [MARKER_NAME]
    if missing := [key for key in required if key not in columns]:
        message = f"Expected marker fields {required}. Found missing columns {missing}."
        raise ReaderFormatError(message)
    return _REPORT_SCHEMA if report else pa.schema([(name, pa.string()) for name in columns])


@dataclass(frozen=True, slots=True)
class MarkerPanel:
    """Own canonical MCQuant feature IDs and the complete marker annotations."""

    features: tuple[str, ...]
    var: pd.DataFrame


def canonical_markers(names: Sequence[str]) -> tuple[str, ...]:
    """Suffix every occurrence of a repeated marker exactly as MCQuant does."""
    counts = Counter(names)
    if len(counts) == len(names):
        return tuple(names)

    occurrences: Counter[str] = Counter()
    features: list[str] = []
    for name in names:
        occurrences[name] += 1
        features.append(f"{name}_{occurrences[name]}" if counts[name] > 1 else name)

    if len(set(features)) != len(features):
        message = "Expected unique MCQuant feature IDs. Found generated collisions after suffixing repeated markers."
        raise ReaderFormatError(message)
    return tuple(features)


def report_panel(frame: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct only channel identity and removal fields in input row order."""
    keys = ["marker_name", "cycle_number", "channel_number", "remove"]
    rows = frame.loc[frame["variable_name"].isin(keys)]
    if rows.duplicated(["row_id", "variable_name"]).any():
        message = "Expected one value per marker field. Found duplicate row and variable."
        raise ReaderFormatError(message)
    wide = rows.pivot(  # noqa: PD010, RUF100 - No aggregation of literal fields.
        index="row_id", columns="variable_name", values="value"
    ).sort_index()
    if (
        wide.index.tolist() != list(range(1, len(wide) + 1))
        or not set(keys[:3]).issubset(wide.columns)
        or wide[keys[:3]].isna().any().any()
    ):
        message = (
            "Expected contiguous row_id from 1 with marker, cycle and channel or markers_file. "
            "Found incomplete marker report."
        )
        raise ReaderFormatError(message)
    if wide[MARKER_NAME].isin(["nan", "NaT", "None", "<NA>"]).any():
        message = "Expected explicit original names via markers_file. Found ambiguous report marker."
        raise ReaderFormatError(message)
    wide.columns.name = None
    return wide.loc[:, [k for k in keys if k in wide]]


def _numbers(frame: pd.DataFrame, key: str) -> list[int]:
    """Parse positive decimal panel identifiers without accepting leading zeros."""
    if key not in frame or not frame[key].str.fullmatch("[1-9][0-9]{0,18}").all():
        message = f"Expected positive decimal channel and cycle identifiers. Found missing or invalid {key}."
        raise ReaderFormatError(message)
    return [int(value) for value in frame[key]]


def validate_reduction(original: MarkerPanel | None, reduced: MarkerPanel, *, nf_core: bool) -> None:
    """Check the corrected marker panel against Backsub's numbering convention.

    Labsyspharm exports renumber the surviving channels. The supported
    nf-core workflow preserves source channel and cycle identifiers.
    An available original panel also fixes the retained marker order.
    """
    if not nf_core:
        numbers = _numbers(reduced.var, "channel_number")
        if numbers != list(range(1, len(numbers) + 1)):
            message = f"Expected renumbered Backsub channels 1 through N. Found channel numbers {numbers}."
            raise ReaderFormatError(message)
    if original is None:
        return

    frame = original.var
    if "remove" in frame:
        flags = frame["remove"].fillna("").str.lower()
        if not flags.isin(["true", "false", "1", "0", "nan", ""]).all():
            message = "Expected boolean remove flags. Found invalid remove value."
            raise ReaderFormatError(message)
        frame = frame.loc[~flags.isin(["true", "1"])]
    elif frame[MARKER_NAME].is_unique:
        frame = frame.loc[frame[MARKER_NAME].isin(reduced.var[MARKER_NAME])]

    if frame[MARKER_NAME].tolist() != reduced.var[MARKER_NAME].tolist():
        message = "Expected the original surviving markers in plane order. Found inconsistent reduced markers."
        raise ReaderFormatError(message)
    # Both nf-core panels already have canonical positive decimal plane identifiers.
    if nf_core and any(frame[key].tolist() != reduced.var[key].tolist() for key in ("channel_number", "cycle_number")):
        message = "Expected original surviving cycle and channel numbers. Found renumbered nf-core channels."
        raise ReaderFormatError(message)


def normalize_markers(frame: pd.DataFrame, *, panel_format: PanelFormat = "markers") -> MarkerPanel:
    """Index the owned marker panel in place with unique MCQuant feature IDs.

    Repeated names receive suffixes in the original markers format.
    nf-core panels require unique names and cycle/channel pairs. Background
    subtraction can leave gaps in the original numbering.
    """
    if frame.empty:
        message = "Expected one row per registered image channel. Found no markers."
        raise ReaderFormatError(message)

    names = frame[MARKER_NAME]
    if names.eq("").any() or names.str.contains("\x00", regex=False).any():
        message = "Expected nonempty marker names. Found empty or NUL-containing marker names."
        raise ReaderFormatError(message)

    # Marker names become public channel labels. Internal slashes occur in names such as Na/K ATPase.
    if names.str.match(r"\s*(?:/|[A-Za-z]:[\\/]|\\\\|[A-Za-z][A-Za-z0-9+.-]*://)").any():
        message = "Expected a marker_name label. Found an absolute path or URL."
        raise ReaderFormatError(message)

    if panel_format == "markers":
        features = canonical_markers(names.tolist())
    else:
        channels = _numbers(frame, "channel_number")
        cycles = _numbers(frame, "cycle_number")
        # Removing planes can leave gaps, including at the beginning, but cannot reverse their order.
        reduced = panel_format == "nf_core_backsub"
        if (not reduced and channels[0] != 1) or any(
            b < a or (not reduced and b > a + 1) for values in (channels, cycles) for a, b in pairwise(values)
        ):
            message = (
                "Found out-of-order nf-core markers. Expected nondecreasing channels and cycles. "
                "Original panels must start at channel one and have no gaps."
            )
            raise ReaderFormatError(message)
        features = tuple(names)
        if len(set(features)) != len(frame) or len(set(zip(cycles, channels, strict=True))) != len(frame):
            message = "Expected unique markers and plane identities. Found duplicate nf-core marker or cycle/channel."
            raise ReaderFormatError(message)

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


def _property_names(options: str, features: tuple[str, ...]) -> set[str]:
    """Expand generated property names to detect collisions with marker means before import."""
    names = set(MORPHOLOGY) | {CELL_ID}
    for match in re.finditer(r"--(mask|intensity)_props(.*?)(?=\s+-|$)", options):
        kind, raw = match.groups()
        values = raw.removeprefix("=").split()
        allowed = {"perimeter", "bbox"} if kind == "mask" else {"intensity_max"}
        if not values or set(values) - allowed:
            message = f"Expected literal properties from {sorted(allowed)}. Found unsupported {kind} properties."
            raise ReaderFormatError(message)
    # A report may omit custom flags. Reserve ambiguous generated names even
    # when the surviving CSV has no duplicate header.
    names.update(("perimeter", *(f"bbox-{i}" for i in range(4))))
    names.update(f"{name}_intensity_max" for name in features)
    return names


def quantification_columns(
    columns: Sequence[str], features: tuple[str, ...], options: str = ""
) -> QuantificationColumns:
    """Assign each MCQuant header field to expression, morphology or annotation.

    The marker panel fixes feature order. Reject marker names that could
    have been overwritten by generated properties, even if the CSV header
    contains only one occurrence of the name.
    """
    validate_columns(columns)
    feature_set = set(features)
    conflicts = sorted(feature_set.intersection(_property_names(options, features)))
    if conflicts:
        message = (
            f"Expected marker IDs distinct from identity, morphology and generated property fields. "
            f"Found canonical marker IDs {conflicts!r} overlap required quantification fields."
        )
        raise ReaderFormatError(message)

    missing = sorted({CELL_ID, *features, *CENTROIDS}.difference(columns))
    if missing:
        message = f"Expected {CELL_ID!r}, every canonical marker and both centroids. Found missing columns {missing!r}."
        raise ReaderFormatError(message)
    if REGION_KEY in columns:
        message = f"Expected no reader-owned linkage column. Found a source {REGION_KEY!r} column."
        raise ReaderFormatError(message)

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
    shape: tuple[int, int],
) -> None:
    """Validate required values, positive label IDs and finite nullable morphology."""
    for name in (CELL_ID, *columns.features, *CENTROIDS):
        if batch.column(name).null_count:
            message = f"Expected nonempty required {name!r} fields. Found missing {name!r} values."
            raise ReaderFormatError(message)

    identifiers = batch.column(CELL_ID)
    limits = pc.call_function("min_max", [identifiers]).as_py()
    if limits["min"] == 0:
        message = "Expected positive integer label IDs; zero is background. Found zero CellID."
        raise ReaderFormatError(message)
    maximum = limits["max"]
    limit = np.iinfo(label_dtype).max
    if maximum is not None and maximum > limit:
        message = (
            f"Expected positive integer {CELL_ID!r} values representable as {label_dtype}. "
            f"Found {CELL_ID!r} value {maximum} above {limit}."
        )
        raise ReaderFormatError(message)

    _validate_morphology(batch, columns, shape)


def _validate_morphology(batch: pa.RecordBatch, columns: QuantificationColumns, shape: tuple[int, int]) -> None:
    """Validate region properties in the original mask grid.

    Centroids are zero-based pixel indices, so X ends at width minus one
    and Y at height minus one. Optional morphology can be entirely absent
    in a batch, in which case there are no extrema to check.
    """
    height, width = shape
    bounds = {
        **_FIXED_BOUNDS,
        **dict.fromkeys(_X_CENTROIDS, (0, width - 1)),
        **dict.fromkeys(_Y_CENTROIDS, (0, height - 1)),
        "Area": (1, height * width),
    }

    for name in columns.morphology:
        # Arrow reductions skip nulls; optional empty morphology fields remain missing.
        values = batch.column(name)
        if pc.call_function("all", [pc.call_function("is_finite", [values])]).as_py() is False:
            message = (
                f"Expected finite morphology and centroids; only optional morphology may be empty. "
                f"Found nonfinite {name!r} values."
            )
            raise ReaderFormatError(message)

        low, high = bounds[name]
        limits = pc.call_function("min_max", [values]).as_py()
        if limits["min"] is not None and (limits["min"] < low or limits["max"] > high):
            message = f"Expected {name} in [{low}, {high}] on YX {shape}. Found {name} range {limits}."
            raise ReaderFormatError(message)


def validate_position_columns(columns: QuantificationColumns, *, multiple: bool) -> None:
    """Reject imported fields that would collide with generated per-row frames."""
    if multiple and {"spatial_frame", "spatial_pixel_frame"}.intersection(columns.types.names):
        message = (
            "Expected unoccupied generated position frame columns. "
            "Found existing spatial_frame or spatial_pixel_frame column."
        )
        raise ReaderFormatError(message)
