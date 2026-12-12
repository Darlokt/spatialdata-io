"""Reject invalid choices and dependencies before opening the dataset."""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING

import pytest

from spatialdata_io import dbit

if TYPE_CHECKING:
    from pathlib import Path


def test_grid_defaults() -> None:
    options = inspect.signature(dbit).parameters
    assert options["image_alignment"].default == "unregistered"
    assert options["spot_inset"].default == 0.125


@pytest.mark.parametrize(
    ("options", "error", "parameter"),
    [
        *[({"elements": v}, TypeError, "elements") for v in ("spots", b"", 42, ["spots", [0]])],
        *[({"elements": v}, ValueError, "elements") for v in ((), ["spots", "spots"], ["table"])],
        ({"dataset_id": "bad id"}, ValueError, "dataset_id"),
        ({"dataset_id": 1}, TypeError, "dataset_id"),
        ({"image_alignment": 0}, TypeError, "image_alignment"),
        ({"image_alignment": "auto"}, ValueError, "image_alignment"),
        ({"table_file": 0}, TypeError, "table_file"),
        ({"tissue_image_file": "a.gif"}, ValueError, "tissue_image_file"),
        *[({"spot_inset": v}, TypeError, "spot_inset") for v in (True, "1")],
        *[({"spot_inset": v}, ValueError, "spot_inset") for v in (-0.1, 0.5, float("nan"), float("inf"), 10**500)],
        ({"data_axes": "YYX"}, ValueError, "data_axes"),
        ({"tiff_level": -1}, ValueError, "tiff_level"),
        ({"tiff_series": False}, TypeError, "tiff_series"),
        ({"chunks": 0}, ValueError, "chunks"),
        *[
            (v, ValueError, "TIFF")
            for v in ({"tiff_series": 0}, {"tiff_level": 1}, {"tissue_image_file": "a.png", "data_axes": "YX"})
        ],
        *[
            ({"elements": ["spots"], **v}, ValueError, "tissue_image")
            for v in (
                {"tissue_image_file": "a.png"},
                {"image_alignment": "grid_extent"},
                {"scale_factors": ()},
                {"chunks": 128},
            )
        ],
        *[
            ({"elements": ["tissue_image"], **v}, ValueError, "spots")
            for v in (
                {"table_file": "a.h5ad"},
                {"barcode_positions_file": "b"},
                {"spot_inset": 0},
                {"image_alignment": "grid_extent"},
            )
        ],
    ],
)
def test_invalid_options(tmp_path: Path, options: dict[str, object], error: type[Exception], parameter: str) -> None:
    with pytest.raises(error, match=parameter):
        dbit(tmp_path / "missing", **options)  # pyrefly: ignore[bad-argument-type] - Exercise untrusted public arguments.
