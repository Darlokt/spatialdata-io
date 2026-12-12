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

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

COUNTS_CONTEXT = ReaderErrorContext("seqfish", "CellxGene")
CELLS_CONTEXT = ReaderErrorContext("seqfish", "CellCoordinates")
TRANSCRIPTS_CONTEXT = ReaderErrorContext("seqfish", "TranscriptList")
BOUNDARIES_CONTEXT = ReaderErrorContext("seqfish", "Boundaries")

CELL_ID = pa.uint64()
COUNT = pa.uint64()
CELL_TYPES = {"label": CELL_ID, "area": pa.float64(), "center_x": pa.float64(), "center_y": pa.float64()}
TRANSCRIPT_TYPES = {"name": pa.string(), "x": pa.float64(), "y": pa.float64(), "z": pa.uint64(), "cell": pa.uint64()}
_TRANSCRIPT_REQUIRED = ("name", "x", "y")


def count_types(header: Sequence[str], path: ArtifactFile) -> pa.Schema:
    """Return the Arrow types of a CellxGene header: the positional cell ID, then one count per feature."""
    features = header[1:]
    if not features:
        raise ReaderFormatError(
            context=COUNTS_CONTEXT,
            path=path,
            found="no feature columns",
            expected="a cell-ID field and at least one count feature",
        )

    if header[0] not in ("", "label"):
        raise ReaderFormatError(
            context=COUNTS_CONTEXT,
            path=path,
            found=f"first header {header[0]!r}",
            expected="an empty cell-ID header or label",
        )
    # Feature names become the table's var names; Arrow keeps empty and NUL names.
    if any(not name or "\x00" in name for name in features):
        raise ReaderFormatError(
            context=COUNTS_CONTEXT,
            path=path,
            found="empty or NUL-containing feature names",
            expected="nonempty feature names without NUL",
        )
    return pa.schema([(header[0], CELL_ID), *((name, COUNT) for name in features)])


def validate_cell_columns(header: Sequence[str], path: ArtifactFile) -> None:
    """Require the projected cell fields; any column order and extra annotations are accepted."""
    if not set(CELL_TYPES).issubset(header):
        raise ReaderFormatError(
            context=CELLS_CONTEXT,
            path=path,
            found=f"columns {list(header)!r}",
            expected=f"cell fields {tuple(CELL_TYPES)!r}",
        )


def validate_cell_values(source: pa.Table, path: ArtifactFile) -> None:
    """Validate physical metadata directly in its typed Arrow columns."""
    for name in ("area", "center_x", "center_y"):
        if pc.call_function("all", [pc.call_function("is_finite", [source[name]])]).as_py() is False:
            raise ReaderFormatError(
                context=CELLS_CONTEXT, path=path, found=f"nonfinite {name!r} values", expected=f"finite {name!r} values"
            )
    minimum_area = pc.call_function("min", [source["area"]]).as_py()
    if minimum_area is not None and minimum_area < 0:
        raise ReaderFormatError(
            context=CELLS_CONTEXT, path=path, found="negative cell area", expected="nonnegative cell areas"
        )


def transcript_types(header: Sequence[str], path: ArtifactFile) -> dict[str, pa.DataType]:
    """Return the projected transcript fields and their types; additional vendor annotations are ignored."""
    if not set(_TRANSCRIPT_REQUIRED).issubset(header):
        raise ReaderFormatError(
            context=TRANSCRIPTS_CONTEXT,
            path=path,
            found=f"columns {list(header)!r}",
            expected="transcript fields name, x and y",
        )
    return {name: kind for name, kind in TRANSCRIPT_TYPES.items() if name in header}


class BoundaryFeature(TypedDict):
    """Retain one source feature with authoritative top-level identity.

    ``geometry`` is validated and constructed by the shared GeoJSON polygon boundary.
    """

    type: Literal["Feature"]
    id: str | int
    geometry: object
    properties: dict[str, object] | None


def validate_cell_ids(ids: pa.Array | pa.ChunkedArray, *, context: ReaderErrorContext, path: ArtifactFile) -> pd.Index:
    """Return positive unique typed cell IDs as an Arrow-backed index."""
    index = pd.Index(pd.arrays.ArrowExtensionArray(ids))
    if len(index) and index.min() == 0:
        raise ReaderFormatError(context=context, path=path, found="nonpositive cell IDs", expected="positive cell IDs")
    if not index.is_unique:
        raise ReaderFormatError(context=context, path=path, found="duplicate cell IDs", expected="unique cell IDs")
    return index


def boundary_features(document: dict[str, object], path: ArtifactFile) -> tuple[list[BoundaryFeature], pd.Index]:
    """Validate the Feature schema and cast the independent top-level feature IDs to the cell-ID type.

    The top-level ``id`` establishes identity, even when ``properties.id``
    has a different value. Normalize absent properties to ``None`` in the
    owned document. Check IDs after conversion so numerically equivalent
    spellings cannot identify two cells.
    """
    features = document.get("features")
    if document.get("type") != "FeatureCollection" or not isinstance(features, list) or not features:
        raise ReaderFormatError(
            context=BOUNDARIES_CONTEXT,
            path=path,
            found="empty or malformed boundary collection",
            expected="a nonempty FeatureCollection",
        )

    raw_ids: list[str] = []
    for feature in features:
        if not isinstance(feature, dict) or feature.get("type") != "Feature":
            raise ReaderFormatError(
                context=BOUNDARIES_CONTEXT,
                path=path,
                found="malformed boundary feature",
                expected="GeoJSON Features with explicit id",
            )

        identifier = feature.get("id")
        if isinstance(identifier, bool) or not isinstance(identifier, str | int):
            raise ReaderFormatError(
                context=BOUNDARIES_CONTEXT,
                path=path,
                found="missing or nonintegral feature id",
                expected="an explicit positive string or integer id",
            )
        raw_ids.append(str(identifier))

        if "geometry" not in feature:
            raise ReaderFormatError(
                context=BOUNDARIES_CONTEXT,
                path=path,
                found="missing Feature.geometry",
                expected="a geometry field for every boundary feature",
            )

        # Treat absent or null properties as a feature without annotations.
        properties = feature.get("properties")
        if properties is not None and not isinstance(properties, dict):
            raise ReaderFormatError(
                context=BOUNDARIES_CONTEXT,
                path=path,
                found="malformed feature properties",
                expected="an object or null properties",
            )
        if properties is not None and "geometry" in properties:
            raise ReaderFormatError(
                context=BOUNDARIES_CONTEXT,
                path=path,
                found="reserved properties.geometry",
                expected="geometry only in Feature.geometry",
            )
        feature["properties"] = properties

    expected = "unique positive uint64 feature ids"
    try:
        identifiers = pc.cast(pa.array(raw_ids, pa.string()), CELL_ID)
    except pa.ArrowInvalid as error:
        raise ReaderFormatError(
            context=BOUNDARIES_CONTEXT,
            path=path,
            found=f"feature ids that are not integers ({error})",
            expected=expected,
        ) from error

    index = validate_cell_ids(identifiers, context=BOUNDARIES_CONTEXT, path=path)
    # The schema above validates feature identity and properties. Geometry
    # structure belongs to the shared GeoJSON polygon constructor.
    return cast("list[BoundaryFeature]", features), index


def boundary_properties(
    features: list[BoundaryFeature], path: ArtifactFile
) -> dict[str, pd.arrays.ArrowExtensionArray]:
    """Preserve nullable integer properties without rounding through floating point.

    Infer one type per property across the original features. Missing
    keys stay null and a geometry drop cannot hide an incompatible value.
    """
    rows = [feature["properties"] or {} for feature in features]
    columns = {}
    for name in dict.fromkeys(key for row in rows for key in row):
        values = [row.get(name) for row in rows]
        kinds = {type(value) for value in values if value is not None}
        try:
            name.encode("utf-8")
            dtype = _property_type(kinds, values)
            columns[name] = pd.arrays.ArrowExtensionArray(pa.array(values, type=dtype))
        except (ValueError, OverflowError, pa.ArrowTypeError) as error:
            raise ReaderFormatError(
                context=BOUNDARIES_CONTEXT,
                path=path,
                found=f"property {name!r} ({error})",
                expected="one nullable scalar type per property (UTF-8, boolean, uint64, int64 or finite float64)",
            ) from error
    return columns


def _property_type(kinds: set[type], values: list[object]) -> pa.DataType:
    """Choose one lossless scalar type for all non-null source values."""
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
