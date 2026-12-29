"""Public product selection and incompatible options fail before discovery."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from spatialdata_io.readers.merscope import merscope

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("elements", "table"),
        ("elements", b"transcripts"),
        ("elements", {"table"}),
        ("elements", [1]),
        ("slide_id", 1),
        ("vpt_directory", 1),
        ("mosaic_z_layers", 2),
        ("mosaic_z_layers", [True]),
        ("mosaic_z_layers", [1.5]),
        ("stains", "DAPI"),
        ("stains", [None]),
    ],
)
def test_wrong_types(tmp_path: Path, field: str, value: object) -> None:
    with pytest.raises(TypeError, match=field):
        merscope(tmp_path / "absent", **{field: value})  # pyrefly: ignore[bad-argument-type] - Exercise untyped public calls.


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("elements", []),
        ("elements", ["table", "table"]),
        ("elements", ["shape"]),
        ("region_id", ""),
        ("region_id", "a/b"),
        ("slide_id", "a\\b"),
        ("slide_id", "a\x00b"),
        ("mosaic_z_layers", []),
        ("mosaic_z_layers", [0, 0]),
        ("mosaic_z_layers", [-1]),
        ("stains", []),
        ("stains", [""]),
        ("stains", ["  "]),
        ("stains", ["DNA", "DNA"]),
        ("invalid_geometries", "repair"),
        ("chunks", (1, 0, 16)),
        ("path_policy", "unsafe"),
    ],
)
def test_invalid_values(tmp_path: Path, field: str, value: object) -> None:
    with pytest.raises(ValueError, match=field):
        merscope(tmp_path / "absent", **{field: value})  # pyrefly: ignore[bad-argument-type] - Exercise untyped public calls.


@pytest.mark.parametrize("planes", [None, (), (1, 1), (-1,), (2**64,)])
def test_slice_planes_required(tmp_path: Path, planes: tuple[int, ...] | None) -> None:
    with pytest.raises(ValueError, match="boundary_z_layers"):
        merscope(tmp_path / "absent", elements=("cell_boundary_slices",), boundary_z_layers=planes)


@pytest.mark.parametrize(
    "options",
    [
        {"boundary_z_layers": (0,)},
        {"invalid_geometries": "drop"},
        {"mosaic_z_layers": (0,)},
        {"stains": ["DAPI"]},
        {"scale_factors": ()},
        {"chunks": 32},
    ],
)
def test_unrelated_options(tmp_path: Path, options: dict[str, object]) -> None:
    with pytest.raises(ValueError, match=r"cell_boundary_slices|mosaics"):
        merscope(tmp_path / "absent", elements=("table",), **options)  # pyrefly: ignore[bad-argument-type] - Mixed option types.


def test_mosaics_have_no_vpt_source(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="vpt_directory"):
        merscope(tmp_path / "absent", elements=("mosaics",), vpt_directory="vpt")
