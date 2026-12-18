"""Validate ISS observation identities and H5AD storage keys.

Each row identifies a positive label from a decimal observation name or
an integer annotation. Check the native mask range before converting IDs
to unsigned integers of at least 16 bits. Rows may cover a subset of the
mask. Validate storage keys to avoid overwriting imported annotations.

References
----------
AnnData dataframe encoding, https://anndata.scverse.org/en/stable/fileformat-prose.html#dataframes
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow as pa
from spatialdata.models import TableModel

from spatialdata_io._positions import POSITIONS_KEY
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity

if TYPE_CHECKING:
    import anndata as ad


REGION_KEY = "region"
LABEL_KEY = "label_id"
RESERVED_UNS = (POSITIONS_KEY, TableModel.ATTRS_KEY)
TABLE_CONTEXT = SourceIdentity("iss", "table")


def validate_table(table: ad.AnnData, *, label_id_column: str | None) -> None:
    """Check the input population and reserve the names that ISS will write."""
    if table.X is None or not table.n_obs:
        message = (
            f"Expected expression X with at least one observation. "
            f"Found shape {table.shape}, X present={table.X is not None}."
        )
        raise ReaderFormatError(message)
    if not table.obs.columns.is_unique or not table.var.columns.is_unique:
        message = "Expected unique obs and var column names. Found duplicate annotation columns."
        raise ReaderFormatError(message)
    if not table.obs_names.is_unique or any(
        names.hasnans or "" in names for names in (table.obs_names, table.var_names)
    ):
        message = (
            "Expected unique nonempty observations and nonempty features. "
            "Found duplicate observations or missing identifiers."
        )
        raise ReaderFormatError(message)

    for key in RESERVED_UNS:
        if key in table.uns:
            message = f"Expected a table without prior linkage or position declarations. Found occupied uns[{key!r}]."
            raise ReaderFormatError(message)
    if "spatial" in table.obsm and any(key.casefold() == "spatial_source" for key in table.obsm):
        message = "Expected a free destination for obsm['spatial']. Found occupied obsm['spatial_source']."
        raise ReaderFormatError(message)
    for key in (REGION_KEY, LABEL_KEY):
        if table.obs_names.name == key or (key in table.obs and key != label_id_column):
            message = (
                f"Expected free linkage keys or label_id_column='label_id' for an existing ID column. "
                f"Found occupied obs key {key!r}."
            )
            raise ReaderFormatError(message)


def validate_storage_key(frame: pd.DataFrame, *, slot: str) -> None:
    """Apply AnnData's equality rule when a named index shares a column's storage key."""
    name = frame.index.name
    if name is not None and name in frame and not pd.Series(frame.index, index=frame.index).equals(frame[name]):
        message = (
            f"Expected distinct storage keys or identical annotations. "
            f"Found {slot} index and column sharing {name!r} with different values or dtypes."
        )
        raise ReaderFormatError(message)


def label_ids(obs: pd.DataFrame, *, column: str | None, label_dtype: np.dtype[np.integer]) -> pd.Series:
    """Read positive label IDs in observation order before annotation renaming.

    Parse ASCII decimal observation names or use the caller's literal
    integer column. Check the original mask range before choosing an
    unsigned linkage dtype of at least 16 bits.
    """
    maximum = np.iinfo(label_dtype).max
    expected = f"positive label IDs representable by {label_dtype}, with zero reserved for background"
    if column is None:
        values = []
        digits = len(str(maximum))
        for name in obs.index:
            if not isinstance(name, str) or not name.isascii() or not name.isdigit():
                message = (
                    f"Expected ASCII decimal digits or an explicit label_id_column. Found observation name {name!r}."
                )
                raise ReaderFormatError(message)
            significant = name.lstrip("0")
            if not significant or len(significant) > digits or (value := int(significant)) > maximum:
                message = f"Expected {expected}. Found out-of-range observation name {name!r}."
                raise ReaderFormatError(message)
            values.append(value)
    else:
        if column not in obs:
            message = f"Expected the exact label_id_column spelling. Found missing obs column {column!r}."
            raise ReaderFormatError(message)
        values = obs[column]
        if not pd.api.types.is_integer_dtype(values.dtype) or values.isna().any():
            message = (
                f"Expected non-null integer label IDs. "
                f"Found obs[{column!r}] with dtype {values.dtype} or missing values."
            )
            raise ReaderFormatError(message)
        if int(values.min()) <= 0 or int(values.max()) > maximum:
            message = f"Expected {expected}. Found out-of-range identifiers in obs[{column!r}]."
            raise ReaderFormatError(message)

    # Shared linkage requires at least 16 bits. Avoid uint64 for narrower masks.
    dtype = {1: pa.uint16(), 2: pa.uint16(), 4: pa.uint32(), 8: pa.uint64()}[label_dtype.itemsize]
    return pd.Series(pa.array(values, type=dtype, safe=True), index=obs.index, dtype=pd.ArrowDtype(dtype))
