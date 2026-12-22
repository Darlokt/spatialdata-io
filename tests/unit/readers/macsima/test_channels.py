"""Region identity and deterministic repeated channel names."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from spatialdata_io import macsima
from spatialdata_io.readers._utils.errors import ReaderFormatError
from tests.integration.readers.macsima._fixtures import ChannelSpec, full_resolution, scan_xml, write_stack, write_xml

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("original", "changed", "field"),
    [
        ("72175bdd", "82175bdd", "experiment"),
        ("ddadd9b0", "edadd9b0", "plate"),
        ("337946c0", "437946c0", "well_id"),
        ('Row="4"', 'Row="5"', "row"),
        ('Column="1"', 'Column="2"', "column"),
        ("D01", "D02", "well"),
        (">001<", ">002<", "roi_id"),
    ],
)
def test_identity_conflict_in_excluded_cycle(tmp_path: Path, original: str, changed: str, field: str) -> None:
    write_xml(tmp_path / "0.tif", scan_xml())
    write_xml(tmp_path / "1.tif", scan_xml(1).replace(">001<", "><"), 1)
    write_xml(tmp_path / "2.tif", scan_xml(2).replace(original, changed), 2)
    with pytest.raises(ReaderFormatError, match=field) as error:
        macsima(tmp_path, cycles=[1], elements=["channel_table"])
    assert "0.tif" in str(error.value)
    assert sum("2.tif" in note and "v1.1" in note for note in error.value.__notes__) == 1


def test_ties_prefix_and_cycle_order(tmp_path: Path) -> None:
    planes = write_stack(
        tmp_path,
        [
            ChannelSpec("DAPI", 1, "DAPI", file_name="z.tif"),
            ChannelSpec("DAPI", 10, "DAPI", file_name="a.tif"),
            ChannelSpec("DAPI", 1, "DAPI", file_name="b.tif"),
            ChannelSpec("CD3", 1, "APC", file_name="c.tif"),
        ],
    )
    result = macsima(tmp_path, cycles=(10, 1), channel_names="cycle_marker")
    image = full_resolution(result.images["fullres_image"])
    assert image.c.values.tolist() == ["R1 CD3", "R1 DAPI (1)", "R1 DAPI (2)", "R10 DAPI"]
    np.testing.assert_array_equal(image.data.compute(), np.stack([planes[3], planes[2], planes[0], planes[1]]))


def test_generated_label_collision(tmp_path: Path) -> None:
    write_stack(
        tmp_path,
        [
            ChannelSpec("CD3", 0, "PE", file_name="unrelated.tif"),
            ChannelSpec("A", 1, "PE", file_name="first.tif"),
            ChannelSpec("A", 2, "PE"),
            ChannelSpec("A (1)", 3, "PE", file_name="literal.tif"),
        ],
    )
    with pytest.raises(ReaderFormatError, match="unique channel names") as error:
        macsima(tmp_path)
    assert "first.tif" in str(error.value)
    assert any("literal.tif" in note for note in error.value.__notes__)
