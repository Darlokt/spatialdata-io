"""CosMx public option validation precedes discovery."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from spatialdata_io import cosmx

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("selection", "error"),
    [
        ("table", TypeError),
        pytest.param(b"table", TypeError, id="bytes"),
        ({"table"}, TypeError),
        ((3,), TypeError),
        ((), ValueError),
        (("table", "table"), ValueError),
        (("labels",), ValueError),
    ],
)
def test_bad_elements(tmp_path: Path, selection: object, error: type[Exception]) -> None:
    with pytest.raises(error, match="elements"):
        cosmx(tmp_path / "missing", elements=selection)  # pyrefly: ignore[bad-argument-type] - Exercise untyped callers.


@pytest.mark.parametrize("size", [0, -1, float("nan"), float("inf"), 10**400])
def test_invalid_scale(tmp_path: Path, size: float) -> None:
    with pytest.raises(ValueError, match="pixel_size_um"):
        cosmx(tmp_path / "missing", pixel_size_um=size)


@pytest.mark.parametrize("size", [True, "0.5"])
def test_wrong_scale_type(tmp_path: Path, size: object) -> None:
    with pytest.raises(TypeError, match="pixel_size_um"):
        cosmx(tmp_path / "missing", pixel_size_um=size)  # pyrefly: ignore[bad-argument-type] - Exercise untyped callers.


def test_raster_options(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="chunks"):
        cosmx(tmp_path / "missing", chunks=0)
    with pytest.raises(ValueError, match="require"):
        cosmx(tmp_path / "missing", elements=("table", "transcripts"), scale_factors=())
