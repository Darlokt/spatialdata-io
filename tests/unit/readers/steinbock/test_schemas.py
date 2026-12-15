"""Steinbock measured channels, compound labels and repeated acquisition declarations."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from spatialdata.models import TableModel

from spatialdata_io._positions import POSITIONS_KEY
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.steinbock._schemas import (
    centroid_xy,
    embedded_metadata,
    instance_identifiers,
    measured_channels,
    validate_table,
)

_TABLE = ArtifactFile(Path("cells.h5ad"))


@pytest.mark.parametrize(
    ("channels", "names"),
    [
        (["a", "a"], ["b", "c"]),
        (["a", "b"], ["c", "c"]),
        (["a_b", "a"], ["c", "b_c"]),
        (["a", ""], ["b", "c"]),
        ([1, 2], ["b", "c"]),
        (["a", None], ["b", "c"]),
    ],
)
def test_invalid_panel(channels: list[str | int | None], names: list[str]) -> None:
    var = pd.DataFrame({"channel": channels, "name": names}, index=names)
    with pytest.raises(ReaderFormatError, match=r"panel|ambiguous"):
        measured_channels(var, _TABLE)


def test_panel_requires_both_and_order() -> None:
    var = pd.DataFrame({"name": ["a", "b"]}, index=["b", "a"])
    with pytest.raises(ReaderFormatError, match=r"partial"):
        measured_channels(var, _TABLE)
    var["channel"] = ["x", "y"]
    with pytest.raises(ReaderFormatError, match=r"feature order"):
        measured_channels(var, _TABLE)


def test_exact_compound_identifiers() -> None:
    name = "a in b.tiff"
    obs = pd.DataFrame({"Image": [name]}, index=["Object " + "0" * 5000 + "17 in " + name])
    assert instance_identifiers(obs, {name: 17}, _TABLE) == [17]
    for label in ("0", "18", "9" * 5000, "-1", "1.0", "1 in wrong"):
        obs.index = pd.Index([f"Object {label} in {name}"])
        with pytest.raises(ReaderFormatError):
            instance_identifiers(obs, {name: 17}, _TABLE)
    obs.index = pd.Index(["0 in " + name])
    with pytest.raises(ReaderFormatError, match=r"--data regionprops"):
        instance_identifiers(obs, {name: 17}, _TABLE)


def test_observed_labels_ignore_unused_categories() -> None:
    obs = pd.DataFrame(
        {"Image": pd.Categorical(["a"], categories=["a", "b"]), "image": pd.Categorical(["a"], categories=["c", "a"])},
        index=["o"],
    )
    a = ad.AnnData(np.zeros((1, 1)), obs=obs)
    validate_table(a, _TABLE)
    a.obs["image"] = ["b"]
    with pytest.raises(ReaderFormatError, match=r"conflicting"):
        validate_table(a, _TABLE)
    assert isinstance(a.obs, pd.DataFrame)
    del a.obs["Image"]
    with pytest.raises(ReaderFormatError, match=r"invalid Image"):
        validate_table(a, _TABLE)


def test_expression_and_axes() -> None:
    a = ad.AnnData(np.zeros((1, 0)))
    with pytest.raises(ReaderFormatError, match=r"zero features"):
        validate_table(a, _TABLE)
    a = ad.AnnData(np.zeros((1, 1)))
    a.var_names = [""]
    with pytest.raises(ReaderFormatError, match=r"identifiers"):
        validate_table(a, _TABLE)


@pytest.mark.parametrize(
    "key",
    [
        "spatial_pixels",
        "SPATIAL_PIXELS",
        "Spatial",
        "spatial_source",
        "Spatial_Source",
        POSITIONS_KEY,
        TableModel.ATTRS_KEY,
    ],
)
def test_occupied_destinations_without_centroids(key: str) -> None:
    a = ad.AnnData(np.zeros((1, 1)))
    a.obs["Image"] = ["a.tiff"]
    if key in (POSITIONS_KEY, TableModel.ATTRS_KEY):
        a.uns[key] = {}
    else:
        a.obsm["spatial"] = np.zeros((1, 2))
        a.obsm[key] = np.ones((1, 2))
    with pytest.raises(ReaderFormatError, match=r"obsm|uns"):
        validate_table(a, _TABLE)


@pytest.mark.parametrize("value", [True, "1", float("inf"), None, 2**53 + 1])
def test_centroid_type_and_precision(value: float | str | None) -> None:
    obs = pd.DataFrame({"centroid-0": [0], "centroid-1": [value]})
    with pytest.raises(ReaderFormatError, match=r"centroid") as caught:
        centroid_xy(obs, _TABLE)
    assert caught.value.context == ReaderErrorContext("steinbock", "cell table")
    assert caught.value.path == _TABLE
    if value == 2**53 + 1:
        assert isinstance(caught.value.__cause__, pa.ArrowInvalid)


def test_nullable_numeric_xy() -> None:
    obs = pd.DataFrame({"centroid-0": pd.array([1], dtype="UInt32"), "centroid-1": pd.array([2.5], dtype="Float32")})
    np.testing.assert_array_equal(centroid_xy(obs, _TABLE), [[2.5, 1]])
    del obs["centroid-1"]
    with pytest.raises(ReaderFormatError, match=r"partial"):
        centroid_xy(obs, _TABLE)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("width_px", 0),
        ("num_channels", True),
        ("height_px", 8.0),
        ("acquisition_height_um", np.nan),
        ("acquisition_width_um", np.inf),
        ("acquisition_width_um", False),
        ("acquisition_width_um", "6"),
    ],
)
def test_invalid_acquisition_fields(key: str, value: str | float) -> None:
    obs = pd.DataFrame(
        {
            "image_width_px": [12],
            "image_height_px": [8],
            "image_num_channels": [3],
            "image_acquisition_width_um": [6],
            "image_acquisition_height_um": [20],
        }
    )
    obs["image_" + key] = value
    with pytest.raises(ReaderFormatError):
        embedded_metadata(obs, {"a": np.array([0])}, _TABLE)


def test_extents_need_dimensions() -> None:
    obs = pd.DataFrame({"image_acquisition_width_um": [6], "image_acquisition_height_um": [20]})
    with pytest.raises(ReaderFormatError, match=r"without dimensions"):
        embedded_metadata(obs, {}, _TABLE)
