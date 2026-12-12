"""Check and narrow the SpatialData output types shared by Xenium workflows."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
from scipy import sparse
from spatialdata.transformations import BaseTransformation, get_transformation
from xarray import DataArray, DataTree

if TYPE_CHECKING:
    from anndata import AnnData
    from dask.dataframe import DataFrame as DaskDataFrame
    from geopandas import GeoDataFrame


def expression(table: AnnData) -> sparse.csr_array:
    """Narrow AnnData's expression union to the reader's sparse contract."""
    assert isinstance(table.X, sparse.csr_array)
    return table.X


def annotations_frame(frame: object) -> pd.DataFrame:
    """Narrow AnnData's annotation union to the reader's pandas frames."""
    assert isinstance(frame, pd.DataFrame)
    return frame


def single_scale(element: DataArray | DataTree) -> DataArray:
    assert isinstance(element, DataArray)
    return element


def global_transform(element: DataArray | DataTree | GeoDataFrame | DaskDataFrame) -> BaseTransformation:
    transformation = get_transformation(element, to_coordinate_system="global")
    assert isinstance(transformation, BaseTransformation)
    return transformation
