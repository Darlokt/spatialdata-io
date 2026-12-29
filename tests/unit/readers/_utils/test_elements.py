"""The same syntax serves Xenium bundles and ISS fields with different defaults."""

from __future__ import annotations

import pytest

from spatialdata_io.readers._utils.elements import select_elements, select_feature_types, select_names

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


def test_feature_selections_preserve_exact_names_and_order() -> None:
    assert select_feature_types(None) is None
    assert select_feature_types("all") == "all"
    assert select_feature_types(["Z", " z "]) == ("Z", " z ")
    assert select_names(["all"], "feature_ids") == ("all",)


@pytest.mark.parametrize("names", [(), ("all",), ("Gene Expression", "all"), ("A", "A"), (" ",)])
def test_invalid_feature_types(names: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match="feature_types"):
        select_feature_types(names)


def test_scalar_type_name_is_not_a_sequence() -> None:
    with pytest.raises(TypeError, match="feature_types"):
        select_feature_types("Gene Expression")
