"""ISS selection and scientific options fail before touching a missing root."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from spatialdata_io.experimental import iss

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("value", ["table", b"cell_labels", {"cell_labels"}, [1], 1])
def test_invalid_selection_type(tmp_path: Path, value: object) -> None:
    with pytest.raises(TypeError, match="elements"):
        iss(tmp_path / "absent", elements=value)  # pyrefly: ignore[bad-argument-type] - Exercise untyped caller input.


@pytest.mark.parametrize(
    "value", [[], ["cell_labels", "cell_labels"], ["unknown"], ["table"], ["fullres_image", "table"]]
)
def test_invalid_products(tmp_path: Path, value: list[str]) -> None:
    with pytest.raises(ValueError, match="elements"):
        iss(tmp_path / "absent", elements=value)  # pyrefly: ignore[bad-argument-type] - Exercise untyped caller input.


@pytest.mark.parametrize(
    ("name", "value", "error"),
    [
        ("label_id_column", "", ValueError),
        ("label_id_column", "region", ValueError),
        ("label_id_column", 1, TypeError),
        ("make_var_names_unique", 1, TypeError),
        ("data_axes", "XX", ValueError),
        ("scale_factors", [1], ValueError),
        ("chunks", 0, ValueError),
        ("path_policy", "unknown", ValueError),
        ("fullres_image_file", "a.png", ValueError),
        ("cell_labels_file", "a.h5ad", ValueError),
        ("table_file", "a.tif", ValueError),
        ("table_file", 7, TypeError),
    ],
)
def test_invalid_option(tmp_path: Path, name: str, value: object, error: type[Exception]) -> None:
    with pytest.raises(error, match=name):
        iss(tmp_path / "missing", **{name: value})  # pyrefly: ignore[bad-argument-type] - Exercise untyped caller input.


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("fullres_image_file", "x.tif"),
        ("table_file", "x.h5ad"),
        ("data_axes", "XY"),
        ("label_id_column", "id"),
        ("make_var_names_unique", False),
    ],
)
def test_inactive_options(tmp_path: Path, name: str, value: object) -> None:
    with pytest.raises(ValueError, match=name):
        iss(tmp_path / "missing", elements=("cell_labels",), **{name: value})  # pyrefly: ignore[bad-argument-type] - Exercise untyped caller input.
