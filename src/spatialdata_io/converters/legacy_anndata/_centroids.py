"""Align linked instance identities and explicitly derive target centres.

Resolve all selected regions and their XY mappings before reading lazy
elements. Match centres to the table by instance within each region.
Points require only XY columns. Labels may require a full raster scan.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
from dask.dataframe import DataFrame as DaskDataFrame
from geopandas import GeoDataFrame
from spatialdata import SpatialData, get_centroids
from spatialdata.models import get_axes_names
from spatialdata.transformations import get_transformation

if TYPE_CHECKING:
    from anndata import AnnData
    from numpy.typing import NDArray
    from spatialdata.transformations import BaseTransformation
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.table.membership import TableLinkage


@dataclass(frozen=True, slots=True)
class LinkedTarget:
    """Associate selected table rows with one existing target element."""

    name: str
    rows: NDArray[np.int64]
    instances: pd.Index
    element: GeoDataFrame | DaskDataFrame | DataArray | DataTree


def _instance_rows(index: pd.Index, instances: pd.Index, *, name: str) -> NDArray[np.intp]:
    """Match the requested IDs to one target, preserving observation order."""
    if index.nlevels != 1 or index.hasnans or not index.is_unique:
        message = f"Export target {name!r} requires unique non-null instance identifiers."
        raise ValueError(message)
    rows = index.get_indexer(instances)
    if (rows < 0).any():
        message = f"Export target {name!r} is missing referenced instance identifiers."
        raise ValueError(message)
    return rows


def linked_targets(sdata: SpatialData, table: AnnData, link: TableLinkage) -> tuple[LinkedTarget, ...]:
    """Validate identities without evaluating lazy target membership."""
    # Conversion has already verified that the observation frame is eager pandas.
    obs = cast("pd.DataFrame", table.obs)
    region_values = obs[link.region_key]
    instances = obs[link.instance_key]

    targets: list[LinkedTarget] = []
    for name in pd.unique(region_values):
        if not isinstance(name, str) or (
            name not in sdata.shapes and name not in sdata.labels and name not in sdata.points
        ):
            message = f"Export target {name!r} is not an available Shapes, Labels or Points element."
            raise ValueError(message)
        rows = np.flatnonzero(region_values.eq(name).to_numpy(dtype=bool))
        ids = pd.Index(instances.iloc[rows])
        if name in sdata.shapes:
            element = sdata.shapes[name]
            _instance_rows(element.index, ids, name=name)
            targets.append(LinkedTarget(name, rows, ids, element))
        elif name in sdata.labels:
            targets.append(LinkedTarget(name, rows, ids, sdata.labels[name]))
        else:
            targets.append(LinkedTarget(name, rows, ids, sdata.points[name]))
    return tuple(targets)


def _point_coordinates(target: LinkedTarget, matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    """Read XY once, align by point ID and apply the requested affine."""
    points = cast("DaskDataFrame", target.element)[["x", "y"]].compute()
    locations = _instance_rows(points.index, target.instances, name=target.name)
    selected = points.iloc[locations]
    coordinates = np.empty((len(locations), 2), dtype=np.float64)
    for axis, key in enumerate(("x", "y")):
        values = selected[key].to_numpy()
        if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
            message = f"Export target {target.name!r} requires finite real numerical {key!r} coordinates."
            raise ValueError(message)
        coordinates[:, axis] = values

    transformed = coordinates @ matrix[:2, :2].T
    transformed += matrix[:2, 2]
    return transformed


def _target_affine(target: LinkedTarget, frame: str) -> NDArray[np.float64]:
    """Resolve a finite invertible XY transform before reading any lazy target."""
    axes = get_axes_names(target.element)
    if set(axes) != {"x", "y"}:
        message = f"Export target {target.name!r} requires XY axes; found {axes!r}."
        raise ValueError(message)

    # get_all=True is documented to return a mapping; upstream annotations
    # do not discriminate it from the single-transformation return type.
    transformations = cast("dict[str, BaseTransformation]", get_transformation(target.element, get_all=True))
    if frame not in transformations:
        message = f"Export target {target.name!r} has no transformation to frame {frame!r}."
        raise ValueError(message)

    matrix = transformations[frame].to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y"))
    if not np.isfinite(matrix).all() or np.linalg.slogdet(matrix[:2, :2])[0] == 0:
        message = f"Export target {target.name!r} requires a finite invertible XY transformation to {frame!r}."
        raise ValueError(message)
    # SpatialData constructs float64 homogeneous matrices; its return
    # annotation retains the broader floating scalar family.
    return cast("NDArray[np.float64]", matrix)


def _geometry_coordinates(target: LinkedTarget, frame: str) -> NDArray[np.float64]:
    """Calculate centres for referenced shapes or a label grid and restore instance order."""
    try:
        # Only referenced eager geometries need centroid calculation.
        element = target.element.loc[target.instances] if isinstance(target.element, GeoDataFrame) else target.element
        centres = get_centroids(element, coordinate_system=frame).compute()
    except (ValueError, TypeError) as error:
        error.add_note(f"while deriving centres for export target {target.name!r} in frame {frame!r}")
        raise

    locations = _instance_rows(centres.index, target.instances, name=target.name)
    return centres.iloc[locations].loc[:, ["x", "y"]].to_numpy(dtype=np.float64)


def centroid_coordinates(targets: tuple[LinkedTarget, ...], *, frame: str, n_obs: int) -> NDArray[np.float64]:
    """Derive centres in one established XY frame, restoring table row order."""
    # Validate every selected mapping before any lazy source is evaluated.
    prepared = [(target, _target_affine(target, frame)) for target in targets]
    coordinates = np.empty((n_obs, 2), dtype=np.float64)
    for target, matrix in prepared:
        coordinates[target.rows] = (
            _point_coordinates(target, matrix)
            if isinstance(target.element, DaskDataFrame)
            else _geometry_coordinates(target, frame)
        )

    if not np.isfinite(coordinates).all():
        message = f"Derived export centres in frame {frame!r} must be finite float64 XY positions."
        raise ValueError(message)
    return coordinates
