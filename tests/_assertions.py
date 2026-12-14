"""Check storage types before inspecting reader outputs."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy import sparse

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from spatialdata_io.readers._utils.metadata.json import JsonValue


def json_object(value: JsonValue, *keys: str) -> dict[str, JsonValue]:
    """Require a JSON object at each step of an attribute path."""
    assert isinstance(value, dict)
    for key in keys:
        value = value[key]
        assert isinstance(value, dict), key
    return value


def json_records(value: JsonValue) -> list[dict[str, JsonValue]]:
    """Require an ordered list of JSON objects."""
    assert isinstance(value, list)
    return [json_object(record) for record in value]


def numeric_array(value: object) -> NDArray[np.integer | np.floating]:
    """Require real NumPy storage and return the original array."""
    assert isinstance(value, np.ndarray)
    assert value.dtype.kind in "iuf"
    return value


def require_csr(value: object) -> sparse.csr_array:
    """Require a CSR array without converting the input."""
    assert isinstance(value, sparse.csr_array)
    return value
