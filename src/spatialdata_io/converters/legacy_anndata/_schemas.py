"""Validate eager AnnData inputs and explicit coordinate descriptions.

Borrow aligned arrays during validation. Rebuild the versioned position
declarations independently so the converter can move them with their XY.
Validate region membership and IDs on the original population. Normalize
physical coordinates only on an owned table.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import sparse
from spatialdata.models import get_table_keys

from spatialdata_io._positions import POSITIONS_KEY, FixedFrame, PositionsMetadata, RowFrames
from spatialdata_io.readers._utils.table.membership import TableLinkage
from spatialdata_io.readers._utils.table.owned import is_numpy_array

if TYPE_CHECKING:
    from anndata import AnnData, Raw


_XY_AXES = ("x", "y")


# Compatibility TODO (AnnData)
# Use raw.varm directly and remove this protocol and raw_varm when the minimum
# AnnData version types Raw as a valid descriptor owner (fixed in 0.14).
class _RawAnnotations(Protocol):
    @property
    def varm(self) -> Mapping[str, object]:
        """Return the raw feature-aligned annotations by key."""
        ...


def raw_varm(raw: Raw) -> Mapping[str, object]:
    """Borrow raw feature annotations across AnnData versions."""
    # AnnData 0.13 types the shared descriptor owner as AnnData alone.
    return cast("_RawAnnotations", raw).varm


def validate_in_memory(table: AnnData) -> None:
    """Reject backed or lazy slots before taking an owned AnnData copy."""
    if table.isbacked:
        msg = "Legacy AnnData conversion requires an in-memory AnnData, not a backed object."
        raise ValueError(msg)
    if not isinstance(table.obs, pd.DataFrame) or not isinstance(table.var, pd.DataFrame):
        msg = "Legacy AnnData conversion requires eager pandas DataFrame observation and feature metadata."
        raise TypeError(msg)
    _eager_array(table.X, label="X", allow_none=True)
    for slot, values in (
        ("layers", table.layers),
        ("obsm", table.obsm),
        ("varm", table.varm),
        ("obsp", table.obsp),
        ("varp", table.varp),
    ):
        for key, value in values.items():
            _eager_array(value, label=f"{slot}[{key!r}]")
    if table.raw is not None:
        if not isinstance(table.raw.var, pd.DataFrame):
            msg = "Legacy AnnData conversion requires eager pandas DataFrame raw feature metadata."
            raise TypeError(msg)
        _eager_array(table.raw.X, label="raw.X", allow_none=True)
        for key, value in raw_varm(table.raw).items():
            _eager_array(value, label=f"raw.varm[{key!r}]")


def _eager_array(value: object, *, label: str, allow_none: bool = False) -> None:
    """Reject storage that would read data while copying an aligned slot."""
    if value is None and allow_none:
        return
    if not isinstance(value, (np.ndarray, pd.DataFrame, sparse.sparray, sparse.spmatrix)):
        msg = f"Legacy AnnData conversion requires eager NumPy, pandas or SciPy data in {label}."
        raise TypeError(msg)


def coordinate_array(table: AnnData, key: str) -> npt.NDArray[np.number]:
    """Validate and borrow one declared finite numerical XY embedding."""
    if key not in table.obsm:
        msg = f"Coordinate declaration references missing obsm[{key!r}]."
        raise ValueError(msg)
    values = table.obsm[key]
    if not is_numpy_array(values) or values.dtype.kind not in "iuf":
        msg = f"obsm[{key!r}] must be an eager real numerical NumPy array."
        raise TypeError(msg)
    if values.shape != (table.n_obs, 2):
        msg = f"obsm[{key!r}] has shape {values.shape}; expected ({table.n_obs}, 2) XY coordinates."
        raise ValueError(msg)
    if np.ma.isMaskedArray(values) or not np.isfinite(values).all():
        msg = f"obsm[{key!r}] contains nonfinite coordinates or a masked array."
        raise ValueError(msg)
    # The numerical dtype kind has been established at this external boundary.
    return cast("npt.NDArray[np.number]", values)


def parse_positions(table: AnnData) -> PositionsMetadata:
    """Validate external coordinate metadata and return an owned typed description."""
    if POSITIONS_KEY not in table.uns:
        return {"schema_version": 1, "coordinates": {}}
    metadata = _mapping(table.uns[POSITIONS_KEY], label=POSITIONS_KEY)
    _fields(metadata, required={"schema_version", "coordinates"}, optional=set(), label=POSITIONS_KEY)
    version = metadata["schema_version"]
    if isinstance(version, (bool, np.bool_)) or not isinstance(version, (int, np.integer)) or version != 1:
        msg = f"{POSITIONS_KEY} requires schema_version 1; found {version!r}."
        raise ValueError(msg)
    coordinates = _mapping(metadata["coordinates"], label=f"{POSITIONS_KEY}.coordinates")
    result: PositionsMetadata = {"schema_version": 1, "coordinates": {}}
    for key, value in coordinates.items():
        if not key:
            msg = "Coordinate description keys must be nonempty strings."
            raise ValueError(msg)
        description = _description(table, value, key=key)
        coordinate_array(table, key)
        if description["units"] == "micrometer":
            frames = observed_frames(table, description)
            calibration = description.get("calibration", {})
            missing = set(frames).difference(calibration)
            if missing:
                msg = f"Physical obsm[{key!r}] requires calibration for frames {sorted(missing)!r}."
                raise ValueError(msg)
        result["coordinates"][key] = description
    return result


def _description(table: AnnData, value: object, *, key: str) -> FixedFrame | RowFrames:
    """Validate the units, XY axes and fixed or observation-specific frame of one snapshot."""
    label = f"{POSITIONS_KEY}.coordinates[{key!r}]"
    description = _mapping(value, label=label)
    _fields(
        description,
        required={"axes", "units", "position"},
        optional={"frame", "frame_key", "calibration"},
        label=label,
    )
    axes = description["axes"]
    if isinstance(axes, np.ndarray) and axes.ndim == 1:
        axes = axes.tolist()
    if (
        not isinstance(axes, list)
        or len(axes) != len(_XY_AXES)
        or not all(isinstance(axis, str) and axis == expected for axis, expected in zip(axes, _XY_AXES, strict=True))
    ):
        msg = f"{label}.axes must be ['x', 'y'] in XY order."
        raise ValueError(msg)
    units = description["units"]
    if not isinstance(units, str) or units not in ("micrometer", "pixel", "grid", "unknown"):
        msg = f"{label}.units must be micrometer, pixel, grid or unknown; found {units!r}."
        raise ValueError(msg)
    position = _string(description["position"], label=f"{label}.position")
    if ("frame" in description) == ("frame_key" in description):
        msg = f"{label} must declare exactly one of frame or frame_key."
        raise ValueError(msg)
    result: FixedFrame | RowFrames
    if "frame" in description:
        result = {
            "axes": ["x", "y"],
            "units": units,
            "position": position,
            "frame": _string(description["frame"], label=f"{label}.frame"),
        }
    else:
        frame_key = _string(description["frame_key"], label=f"{label}.frame_key")
        if not isinstance(table.obs, pd.DataFrame):
            msg = f"{label}.frame_key requires eager pandas observation metadata."
            raise TypeError(msg)
        if frame_key not in table.obs:
            msg = f"{label}.frame_key references missing obs[{frame_key!r}]."
            raise ValueError(msg)
        frames = table.obs[frame_key]
        if (
            not isinstance(frames, pd.Series)
            or not isinstance(frames.dtype, pd.CategoricalDtype)
            or frames.isna().any()
            or any(not isinstance(frame, str) or not frame.strip() for frame in frames.cat.categories)
        ):
            msg = f"obs[{frame_key!r}] must contain nonnull categorical string frame identifiers."
            raise ValueError(msg)
        result = {
            "axes": ["x", "y"],
            "units": units,
            "position": position,
            "frame_key": frame_key,
        }
    if "calibration" in description:
        calibration = _mapping(description["calibration"], label=f"{label}.calibration")
        result["calibration"] = {
            _string(frame, label=f"{label}.calibration frame"): _string(reason, label=f"{label}.calibration[{frame!r}]")
            for frame, reason in calibration.items()
        }
    return result


def observed_frames(table: AnnData, description: FixedFrame | RowFrames) -> tuple[str, ...]:
    """Return declared fixed or observed row frames without allocating a constant column."""
    if "frame" in description:
        # TypedDict key membership does not narrow this structurally overlapping union.
        return (cast("FixedFrame", description)["frame"],)
    # parse_positions establishes eager pandas annotations and categorical strings.
    observations = cast("pd.DataFrame", table.obs)
    return tuple(observations[description["frame_key"]].unique().tolist())


def table_linkage(table: AnnData) -> TableLinkage:
    """Check declared owners and unique region/instance pairs before subsetting."""
    try:
        regions, region_key, instance_key = get_table_keys(table)
    except (KeyError, TypeError) as error:
        message = "Table linkage requires valid spatialdata_attrs with region, region_key and instance_key."
        raise ValueError(message) from error

    if (
        not isinstance(region_key, str)
        or not isinstance(instance_key, str)
        or not region_key
        or not instance_key
        or region_key == instance_key
        or table.obs.columns.tolist().count(region_key) != 1
        or table.obs.columns.tolist().count(instance_key) != 1
    ):
        message = (
            "Table linkage requires distinct existing region and instance observation columns in spatialdata_attrs."
        )
        raise ValueError(message)

    declared = [regions] if isinstance(regions, str) else regions
    if isinstance(declared, np.ndarray) and declared.ndim == 1:
        declared = declared.tolist()
    if (
        not isinstance(declared, list)
        or not declared
        or any(not isinstance(name, str) or not name for name in declared)
        or len(set(declared)) != len(declared)
    ):
        message = "Table linkage requires nonempty string target names in spatialdata_attrs with no duplicates."
        raise ValueError(message)

    # Conversion validates eager pandas annotations before this boundary.
    observations = cast("pd.DataFrame", table.obs)
    region_values = observations[region_key]
    instances = observations[instance_key]
    identifiers = instances.cat.categories if isinstance(instances.dtype, pd.CategoricalDtype) else instances
    if (
        region_values.isna().any()
        or instances.isna().any()
        or not region_values.isin(declared).all()
        or pd.api.types.infer_dtype(identifiers, skipna=False) not in {"integer", "string", "unicode", "empty"}
    ):
        message = (
            "Table linkage requires declared non-null regions and homogeneous integer or string instance identifiers."
        )
        raise ValueError(message)
    unique = (
        instances.is_unique if len(declared) == 1 else pd.MultiIndex.from_arrays([region_values, instances]).is_unique
    )
    if not unique:
        message = "Table linkage requires unique (region, instance) pairs."
        raise ValueError(message)
    return TableLinkage(tuple(declared), region_key, instance_key)


LOCATIONS = TableLinkage(("locations",), "spatialdata_region", "spatialdata_instance_id")


def location_ids(table: AnnData, link: TableLinkage) -> npt.NDArray[np.int64]:
    """Recover the original ordinals only from a complete, validated locations link."""
    if link != LOCATIONS:
        msg = "The reserved location columns are occupied by an unrelated link."
        raise ValueError(msg)

    # table_linkage validated the eager observation columns.
    ids = cast("pd.DataFrame", table.obs)[link.instance_key]
    if not pd.api.types.is_integer_dtype(ids.dtype) or (
        len(ids) and (int(ids.min()) < 0 or int(ids.max()) > np.iinfo(np.int64).max)
    ):
        msg = "Location instance IDs must be nonnegative int64 integers."
        raise ValueError(msg)
    return ids.to_numpy(dtype=np.int64)


def point_coordinates(values: npt.NDArray[np.number]) -> npt.NDArray[np.number]:
    """Widen native XY for PointsModel without changing the table snapshot."""
    if values.dtype == np.int32:
        return values
    if values.dtype.kind in "iu":
        if values.dtype.kind == "u" and values.size and int(values.max()) > np.iinfo(np.int64).max:
            msg = f"Pixel coordinates of dtype {values.dtype} exceed the PointsModel int64 range."
            raise ValueError(msg)
        return values.astype(np.int64, copy=False)
    if values.dtype.itemsize <= np.dtype(np.float32).itemsize:
        return values.astype(np.float32, copy=False)
    return _exact_float64(values, key="spatial")


def _exact_float64(values: npt.NDArray[np.number], *, key: str) -> npt.NDArray[np.float64]:
    """Check exact XY conversion, including integers beyond float64's consecutive range."""
    with np.errstate(over="ignore", invalid="ignore"):
        result = values.astype(np.float64, copy=False)
        if result is values:
            return result
        # Comparing floats with native integers directly can round both operands.
        if not np.isfinite(result).all() or not np.array_equal(result.astype(values.dtype), values):
            msg = f"obsm[{key!r}] of dtype {values.dtype} cannot be represented exactly as finite float64."
            raise ValueError(msg)
    return result


def store_positions(table: AnnData, metadata: PositionsMetadata) -> None:
    """Finalize physical XY precision and declarations on the independent copy."""
    descriptions = metadata["coordinates"]
    for key, description in descriptions.items():
        if description["units"] == "micrometer":
            # The input schema already proved that each declared embedding is numeric XY.
            values = cast("npt.NDArray[np.number]", table.obsm[key])
            table.obsm[key] = _exact_float64(values, key=key)

    if descriptions:
        table.uns[POSITIONS_KEY] = metadata
    else:
        table.uns.pop(POSITIONS_KEY, None)


def _mapping(value: object, *, label: str) -> Mapping[str, object]:
    """Check external mapping keys before reading named fields."""
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        msg = f"{label} must be a mapping with string keys."
        raise TypeError(msg)
    # External mapping keys were validated above; values remain untrusted.
    return cast("Mapping[str, object]", value)


def _fields(values: Mapping[str, object], *, required: set[str], optional: set[str], label: str) -> None:
    """Reject missing and unrecognized fields for this schema version."""
    missing = required.difference(values)
    extra = set(values).difference(required, optional)
    if missing or extra:
        msg = f"{label} has missing fields {sorted(missing)!r} and unsupported fields {sorted(extra)!r}."
        raise ValueError(msg)


def _string(value: object, *, label: str) -> str:
    """Require a nonblank identifier or description, preserving its spelling."""
    if not isinstance(value, str) or not value.strip():
        msg = f"{label} must be a nonempty string."
        raise ValueError(msg)
    return value
