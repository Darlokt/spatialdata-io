"""The same syntax serves Xenium bundles and ISS fields with different defaults."""

from __future__ import annotations

import pytest

from spatialdata_io.readers._utils.elements import select_elements

_NAMES = ("cell_labels", "table")


def test_selection_modes() -> None:
    assert select_elements(None, _NAMES) is None
    assert select_elements("all", _NAMES) == "all"
    assert select_elements(["table", "cell_labels"], _NAMES) == frozenset(_NAMES)


@pytest.mark.parametrize("names", [(), ("all",), ("table", "all"), ("table", "table"), ("other",)])
def test_invalid_sequence(names: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match="elements"):
        select_elements(names, _NAMES)


@pytest.mark.parametrize("value", ["table", "ALL", b"all", {"all"}, [1], 1])
def test_invalid_type(value: object) -> None:
    with pytest.raises(TypeError, match="elements"):
        select_elements(value, _NAMES)  # pyrefly: ignore[bad-argument-type] - Exercise untyped callers.
