"""Test exact channel column storage without constructing raster sources."""

from __future__ import annotations

import pandas as pd
import pytest

from spatialdata_io.readers.macsima._schemas import ChannelMetadata
from spatialdata_io.readers.macsima._tables import make_channel_table


@pytest.mark.parametrize("roi", [None, 2**64 - 1])
def test_typed_channels(roi: int | None) -> None:
    rows = [
        ChannelMetadata("CD3", 2**53 + 1, "stain", "D01", 2**64 - 1, "APC", "REA1151", 0.0),
        ChannelMetadata("CD3", 2**64 - 1, "bleach", None, roi, None, None, None),
    ]
    table = make_channel_table(["CD3", "CD3_background"], rows)
    assert table.X is None
    assert table.shape == (0, 2)
    assert "spatialdata_attrs" not in table.uns
    var = table.var
    assert isinstance(var, pd.DataFrame)
    assert var.index.tolist() == ["CD3", "CD3_background"]
    assert [(k, str(v)) for k, v in var.dtypes.items()] == [
        ("marker", "string"),
        ("cycle", "uint64"),
        ("image_type", "string"),
        ("well", "string"),
        ("roi_id", "UInt64"),
        ("fluorophore", "string"),
        ("clone", "string"),
        ("exposure_ms", "float64"),
    ]
    assert var["marker"].tolist() == ["CD3", "CD3"]
    assert var["cycle"].tolist() == [2**53 + 1, 2**64 - 1]
    assert var["roi_id"].iloc[0] == 2**64 - 1
    assert var["roi_id"].isna().tolist() == [False, roi is None]
    assert var.iloc[1].isna().tolist() == [False, False, False, True, roi is None, True, True, True]
