"""CODEX package exports and public transaction ownership."""

from __future__ import annotations

import importlib
from inspect import signature
from typing import TYPE_CHECKING

import numpy as np
import pytest
from spatialdata.transformations import Affine

if TYPE_CHECKING:
    from pathlib import Path

from spatialdata_io import codex as root_codex
from spatialdata_io.readers.codex import codex


def test_package_and_lazy_root_export() -> None:
    """Retain only the stable reader through both intentional public imports."""
    package = importlib.import_module("spatialdata_io.readers.codex")

    assert package.__all__ == ["codex"]
    assert package.codex is root_codex is codex


@pytest.mark.parametrize(
    "options",
    [
        {"elements": "table"},
        {"elements": []},
        {"elements": ["unknown"]},
        {"elements": ["table", "table"]},
        {"elements": ["table"]},
        {"elements": ["cell_labels"]},
        {"elements": ["cell_labels"], "label_files": {"a": "x"}, "regions": ["a", "b"]},
        {"elements": ["fullres_image"], "cell_table_file": "a"},
        {"elements": ["cell_circles"], "scale_factors": []},
        {"elements": ["cell_circles"], "fullres_image_file": "a"},
        {"label_files": {"reg001": "file"}},
        {"labels_to_image": {}},
        {"elements": ["cell_labels"], "label_files": {"": "file"}},
        {"elements": ["cell_labels"], "label_files": "a"},
        {"label_files": {"r": " "}, "elements": ["cell_labels"]},
        {"labels_to_image": {"a": "x"}},
        {"regions": "abc"},
        {"regions": ["r", "r"]},
        {"regions": []},
        {"regions": ["reg000"]},
        {"regions": ["../sample"]},
        {"regions": ["FLAT"]},
        {"regions": [1]},
        {"regions": ["a", "b"], "cell_table_file": "cells.csv"},
        {"table_target": "other"},
        {"table_target": "cell_labels"},
        {"elements": ["table", "cell_labels"], "table_target": "cell_labels", "label_files": {"x": "file"}},
        {"compensation": "bad"},
        {"compensation": "compensated", "cell_table_file": "cells.csv"},
        {"tiff_series": -1},
        {"data_axes": "ZZ"},
        {"chunks": 0},
        {"scale_factors": [1]},
        {"cell_table_file": 1},
    ],
)
def test_invalid_options_precede_io(tmp_path: Path, options: dict[str, object]) -> None:
    # Bind first so misspelled test keywords cannot count as validation failures.
    call = signature(codex).bind(tmp_path / "missing", **options)
    with pytest.raises((TypeError, ValueError)):
        codex(*call.args, **call.kwargs)


def test_multiple_registered_labels_fail_before_io(tmp_path: Path) -> None:
    xy = ("x", "y")
    with pytest.raises(ValueError, match="one selected region"):
        codex(
            tmp_path / "missing",
            elements=("table", "cell_labels"),
            table_target="cell_labels",
            image_to_table=Affine(np.eye(3), xy, xy),
            label_files={"A": "a", "B": "b"},
        )
