"""Public requests must fail before touching a missing root."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from spatialdata_io import steinbock

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("choices", "error"),
    [({"elements": value}, TypeError) for value in ("table", b"table", 7, {"table"}, [None])]
    + [({"elements": value}, ValueError) for value in ((), ["table", "table"], ["unknown"])]
    + [
        ({"mask_directory": "masks"}, ValueError),
        ({"table_file": "cells.h5ad"}, ValueError),
        ({"mask_directory": "masks", "elements": ["fullres_image"]}, ValueError),
        ({"table_file": "cells.h5ad", "elements": ["cell_labels"]}, ValueError),
        ({"elements": ["cell_labels"], "mask_directory": 42}, TypeError),
        ({"table_file": False}, TypeError),
        ({"table_file": " "}, ValueError),
        ({"chunks": 0}, ValueError),
        ({"scale_factors": [1]}, ValueError),
    ],
)
def test_invalid_request(tmp_path: Path, choices: dict[str, object], error: type[Exception]) -> None:
    with pytest.raises(error):
        steinbock(tmp_path / "absent", **choices)  # pyrefly: ignore[bad-argument-type] - Exercise untyped caller input.
