"""Check shared selection syntax independently of reader defaults and index ranges."""

from __future__ import annotations

import pytest

from spatialdata_io.readers._utils.elements import select_elements, select_feature_types, select_indices, select_names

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


def test_indices_preserve_order_and_leave_bounds_to_readers() -> None:
    assert select_indices(None, "cycles") is None
    values = [2**64, 0, -1]
    result = select_indices(values, "cycles")
    values.clear()
    assert result == (2**64, 0, -1)


@pytest.mark.parametrize("value", [1, "12", b"34", {1}, [False], [1, True], [1.0], ["1"]])
def test_invalid_index_types(value: object) -> None:
    with pytest.raises(TypeError, match="core_ids"):
        select_indices(value, "core_ids")  # pyrefly: ignore[bad-argument-type] - Exercise untyped callers.


@pytest.mark.parametrize(("values", "reason"), [([], "empty"), ([2, 0, 2], "distinct")])
def test_empty_or_repeated_indices(values: list[int], reason: str) -> None:
    with pytest.raises(ValueError, match=f"mosaic_z_layers.*{reason}"):
        select_indices(values, "mosaic_z_layers")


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
