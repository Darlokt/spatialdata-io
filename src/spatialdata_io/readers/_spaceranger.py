"""Validate Space Ranger fields shared by classic Visium and Visium HD.

Both readers consume single-library HDF5 attributes, positive calibration
numbers and filtered barcodes aligned to tissue positions. Callers own the
open file, the strict JSON document and the aligned rows. Release labels,
grid geometry and calibration units depend on the product.

References
----------
- `10x Genomics, Space Ranger spatial outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs>`_
- `10x Genomics, Space Ranger feature-barcode matrices
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/space-ranger-feature-barcode-matrices>`_
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.metadata.hdf5 import decode_hdf5_text

if TYPE_CHECKING:
    from collections.abc import Mapping

    import h5py
    import pandas as pd

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile


def text_attribute(attributes: h5py.AttributeManager, name: str) -> str | None:
    """Read optional scalar text, accepting a single-library array only for ``library_ids``."""
    raw: object = attributes.get(name)
    if raw is None:
        return None
    if name == "library_ids" and isinstance(raw, np.ndarray):
        if raw.size != 1:
            message = f"Expected exactly one library ID. Found {raw.size} library IDs."
            raise ReaderFormatError(message)
        raw = raw.item()
    text = decode_hdf5_text(raw, attribute=name)
    if "\x00" in text:
        message = f"Expected text without NUL. Found embedded NUL in attribute {name!r}."
        raise ReaderFormatError(message)
    return text


def positive_scale(values: Mapping[str, object], key: str) -> float:
    """Read a positive calibration value from strict JSON, which already ensures finiteness."""
    value = values.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
        message = f"Expected a positive numeric {key!r}. Found {key!r}={value!r}."
        raise ReaderFormatError(message)
    return float(value)


def require_in_tissue(positions: pd.DataFrame, path: ArtifactFile) -> None:
    """Check the aligned rows of a filtered matrix against its binary tissue flags."""
    outside = positions["in_tissue"] == 0
    if outside.any():
        message = (
            f"Expected in_tissue=1 for every filtered count barcode. Found filtered barcodes outside tissue "
            f"{positions.index[outside][:5].tolist()!r} in {path}."
        )
        raise ReaderFormatError(message)
