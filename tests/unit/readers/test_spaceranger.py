"""Shared single-library Space Ranger declarations and tissue membership."""

from __future__ import annotations

from typing import TYPE_CHECKING

import h5py
import numpy as np
import pandas as pd
import pytest

from spatialdata_io.readers._spaceranger import positive_scale, require_in_tissue, text_attribute
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.visium, pytest.mark.visium_hd]


def test_single_library_text(tmp_path: Path) -> None:
    with h5py.File(tmp_path / "matrix.h5", "w") as store:
        attrs = store.attrs
        assert text_attribute(attrs, "library_ids") is None
        attrs["library_ids"] = np.array([b"sample"])
        assert text_attribute(attrs, "library_ids") == "sample"
        attrs["software_version"] = np.array([b"version"])
        with pytest.raises(ReaderFormatError, match="software_version"):
            text_attribute(attrs, "software_version")
        attrs["library_ids"] = np.array([b"a", b"b"])
        with pytest.raises(ReaderFormatError, match="2 library IDs"):
            text_attribute(attrs, "library_ids")
        attrs["library_ids"] = np.array([b"a\x00b"])
        with pytest.raises(ReaderFormatError, match=r"NUL.*library_ids"):
            text_attribute(attrs, "library_ids")


def test_calibration_numbers() -> None:
    assert positive_scale({"pitch": 2}, "pitch") == 2.0
    for value in (True, "2", 0, -1):
        with pytest.raises(ReaderFormatError, match="positive numeric 'pitch'"):
            positive_scale({"pitch": value}, "pitch")


def test_filtered_subset(tmp_path: Path) -> None:
    path = ArtifactFile(tmp_path / "positions")
    rows = pd.DataFrame({"in_tissue": [1, 0]}, index=["on", "off"])
    require_in_tissue(rows.iloc[:1], path)
    with pytest.raises(ReaderFormatError, match=r"in_tissue=1.*off.*positions"):
        require_in_tissue(rows, path)
