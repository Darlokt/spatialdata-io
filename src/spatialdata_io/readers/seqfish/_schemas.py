"""Arrow types and field contracts of the Spatial Genomics ROI tables, transcripts and boundaries.

Every artifact is named ``<ROI>_<artifact>`` (see :mod:`._layout`). The tabular
artifacts are UTF-8 CSV files with one header record, read by Arrow with the
types declared here:

- ``CellxGene.csv``: the first field is the positional cell ID (its header is
  empty or ``label``); every further, nonempty header is a feature, in source
  order, holding a count. Cell IDs are positive ``uint64``, counts ``uint64``.
- ``CellCoordinates.csv``: named fields ``label`` (cell ID, positive
  ``uint64``), ``area`` (µm², finite and nonnegative ``float64``), ``center_x``
  and ``center_y`` (cell centroid in µm, finite ``float64``), in any order;
  additional columns are ignored.
- ``TranscriptList.csv``: named fields ``name`` (a feature of the CellxGene
  header), ``x`` and ``y`` (µm, finite ``float64``), optional ``z`` (a
  nonnegative ``uint64`` image-plane index, not a physical distance) and
  optional ``cell`` (the assigned cell ID as ``uint64``, ``0`` when
  unassigned); additional columns are ignored.

Projected numeric fields must be nonempty. Arrow trims surrounding spaces
and accepts hexadecimal integers (``0x10``), while ``2.0`` and ``+1`` fail
integer parsing. Float64 rounding can turn ``1e-400`` into zero.
Header names must be unique; CellxGene feature names must also be nonempty and
free of NUL characters, because they name the table's features.

``Boundaries.geojson`` is a nonempty GeoJSON ``FeatureCollection`` of Polygon or
MultiPolygon features in DAPI pixel coordinates. Each feature's top-level
``id`` (string or integer) is its cell ID, cast by Arrow to the cell-ID type;
``properties`` are independent annotations, so ``properties.id`` need not match
it.

The leading count header and scalar-only property restrictions are reader
policies. They prevent accidental feature loss and lossy serialization.

References
----------
Example export, https://exampledata.scverse.org/spatialdata/raw_data/seqfish-2-test-dataset.zip
GeoJSON features, https://datatracker.ietf.org/doc/html/rfc7946#section-3.2
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, TypedDict, cast

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np
    from numpy.typing import NDArray


COUNTS_CONTEXT = SourceIdentity("seqfish", "CellxGene")
CELLS_CONTEXT = SourceIdentity("seqfish", "CellCoordinates")
TRANSCRIPTS_CONTEXT = SourceIdentity("seqfish", "TranscriptList")
BOUNDARIES_CONTEXT = SourceIdentity("seqfish", "Boundaries")

CELL_ID = pa.uint64()
COUNT = pa.uint64()
CELL_TYPES = {"label": CELL_ID, "area": pa.float64(), "center_x": pa.float64(), "center_y": pa.float64()}
TRANSCRIPT_TYPES = {"name": pa.string(), "x": pa.float64(), "y": pa.float64(), "z": pa.uint64(), "cell": pa.uint64()}
_TRANSCRIPT_REQUIRED = ("name", "x", "y")


def count_types(header: Sequence[str]) -> pa.Schema:
    """Return the Arrow types of a CellxGene header: the positional cell ID, then one count per feature."""
    features = header[1:]
    if not features:
        message = "Expected a cell-ID field and at least one count feature. Found no feature columns."
        raise ReaderFormatError(message)

    if header[0] not in ("", "label"):
        message = f"Expected an empty cell-ID header or label. Found first header {header[0]!r}."
        raise ReaderFormatError(message)
    # Feature names become the table's var names; Arrow keeps empty and NUL names.
    if any(not name or "\x00" in name for name in features):
        message = "Expected nonempty feature names without NUL. Found empty or NUL-containing feature names."
        raise ReaderFormatError(message)
    return pa.schema([(header[0], CELL_ID), *((name, COUNT) for name in features)])


def validate_cell_columns(header: Sequence[str]) -> None:
    """Require the projected cell fields; any column order and extra annotations are accepted."""
    if not set(CELL_TYPES).issubset(header):
        message = f"Expected cell fields {tuple(CELL_TYPES)!r}. Found columns {list(header)!r}."
        raise ReaderFormatError(message)


def validate_cell_values(source: pa.Table) -> None:
    """Validate physical metadata directly in its typed Arrow columns."""
    for name in ("area", "center_x", "center_y"):
        if pc.call_function("all", [pc.call_function("is_finite", [source[name]])]).as_py() is False:
            message = f"Expected finite {name!r} values. Found nonfinite {name!r} values."
            raise ReaderFormatError(message)
    minimum_area = pc.call_function("min", [source["area"]]).as_py()
    if minimum_area is not None and minimum_area < 0:
        message = "Expected nonnegative cell areas. Found negative cell area."
        raise ReaderFormatError(message)


def transcript_types(header: Sequence[str]) -> dict[str, pa.DataType]:
    """Return the projected transcript fields and their types; additional vendor annotations are ignored."""
    if not set(_TRANSCRIPT_REQUIRED).issubset(header):
        message = f"Expected transcript fields name, x and y. Found columns {list(header)!r}."
        raise ReaderFormatError(message)
    return {name: kind for name, kind in TRANSCRIPT_TYPES.items() if name in header}


class BoundaryFeature(TypedDict):
    """Retain one source feature with authoritative top-level identity.

    ``geometry`` is validated and constructed by the shared GeoJSON polygon boundary.
    """

    type: Literal["Feature"]
    id: str | int
    geometry: object
    properties: dict[str, object] | None


def validate_cell_ids(ids: pa.Array | pa.ChunkedArray) -> pd.Index:
    """Return positive unique typed cell IDs as an Arrow-backed index."""
    index = pd.Index(pd.arrays.ArrowExtensionArray(ids))
    if len(index) and index.min() == 0:
        message = "Expected positive cell IDs. Found nonpositive cell IDs."
        raise ReaderFormatError(message)
    if not index.is_unique:
        message = "Expected unique cell IDs. Found duplicate cell IDs."
        raise ReaderFormatError(message)
    return index


def cell_order(index: pd.Index, expected: pd.Index | None, *, align: bool) -> NDArray[np.intp] | None:
    """Match complete unique populations, even when only checking transcript owners.

    An ID projection supplies membership alone. Only an emitted table or
    circle layer sets the order for subsequent products.
    """
    if expected is None or index.equals(expected):
        return None
    positions = index.get_indexer(expected)
    if len(index) != len(expected) or (positions < 0).any():
        message = (
            "Expected identical unique cell populations. Found cell ID disagreement. "
            f"Missing {expected[positions < 0][:3].tolist()!r}, "
            f"extra {index.difference(expected, sort=False)[:3].tolist()!r}."
        )
        raise ReaderFormatError(message)
    return positions if align else None


def boundary_features(document: dict[str, object]) -> tuple[list[BoundaryFeature], pd.Index]:
    """Validate the Feature schema and cast the independent top-level feature IDs to the cell-ID type.

    The top-level ``id`` establishes identity, even when ``properties.id``
    has a different value. Normalize absent properties to ``None`` in the
    owned document. Check IDs after conversion so numerically equivalent
    spellings cannot identify two cells.
    """
    features = document.get("features")
    if document.get("type") != "FeatureCollection" or not isinstance(features, list) or not features:
        message = "Expected a nonempty FeatureCollection. Found empty or malformed boundary collection."
        raise ReaderFormatError(message)

    raw_ids: list[str] = []
    for feature in features:
        if not isinstance(feature, dict) or feature.get("type") != "Feature":
            message = "Expected GeoJSON Features with explicit id. Found malformed boundary feature."
            raise ReaderFormatError(message)

        identifier = feature.get("id")
        if isinstance(identifier, bool) or not isinstance(identifier, str | int):
            message = "Expected an explicit positive string or integer id. Found missing or nonintegral feature id."
            raise ReaderFormatError(message)
        raw_ids.append(str(identifier))

        if "geometry" not in feature:
            message = "Expected a geometry field for every boundary feature. Found missing Feature.geometry."
            raise ReaderFormatError(message)

        # Treat absent or null properties as a feature without annotations.
        properties = feature.get("properties")
        if properties is not None and not isinstance(properties, dict):
            message = "Expected an object or null properties. Found malformed feature properties."
            raise ReaderFormatError(message)
        if properties is not None and "geometry" in properties:
            message = "Expected geometry only in Feature.geometry. Found reserved properties.geometry."
            raise ReaderFormatError(message)
        feature["properties"] = properties

    try:
        identifiers = pc.cast(pa.array(raw_ids, pa.string()), CELL_ID)
    except (pa.ArrowInvalid, UnicodeEncodeError) as error:
        message = f"Expected positive uint64 feature ids. Found invalid feature ids ({error})."
        raise ReaderFormatError(message) from error

    index = validate_cell_ids(identifiers)
    # The schema above validates feature identity and properties. Geometry
    # structure belongs to the shared GeoJSON polygon constructor.
    return cast("list[BoundaryFeature]", features), index


def boundary_properties(features: list[BoundaryFeature]) -> dict[str, pd.arrays.ArrowExtensionArray]:
    """Preserve nullable integer properties without rounding through floating point.

    Infer one type per property across the original features. Missing
    keys stay null and a geometry drop cannot hide an incompatible value.
    """
    rows = [feature["properties"] or {} for feature in features]
    columns = {}
    for name in dict.fromkeys(key for row in rows for key in row):
        values = [row.get(name) for row in rows]
        try:
            name.encode("utf-8")
            dtype = _property_type(values)
            columns[name] = pd.arrays.ArrowExtensionArray(pa.array(values, type=dtype))
        except (ValueError, OverflowError, pa.ArrowTypeError) as error:
            message = (
                f"Expected one nullable scalar type per property (UTF-8, boolean, uint64, int64 or finite float64). "
                f"Found property {name!r} ({error})."
            )
            raise ReaderFormatError(message) from error
    return columns


def _property_type(values: list[object]) -> pa.DataType:
    """Choose one lossless scalar type for all non-null source values."""
    kinds = {type(value) for value in values if value is not None}
    if not kinds or kinds == {str}:
        return pa.string()
    if kinds == {bool}:
        return pa.bool_()
    if kinds == {int}:
        return pa.int64() if any(isinstance(v, int) and v < 0 for v in values) else pa.uint64()
    if kinds == {float}:
        return pa.float64()
    message = f"types {sorted(kind.__name__ for kind in kinds)}"
    raise ValueError(message)
