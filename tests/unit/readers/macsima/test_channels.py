"""Region identity and deterministic repeated channel names."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from spatialdata_io import macsima
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.macsima._channels import select_channels
from spatialdata_io.readers.macsima._metadata import read_channel
from tests.integration.readers.macsima._fixtures import ChannelSpec, scan_xml, write_stack, write_xml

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
    assert "2.tif" in str(error.value)


def test_ties_prefix_and_cycle_order(tmp_path: Path) -> None:
    path = tmp_path / "a.tif"
    write_xml(path, scan_xml())
    source = read_channel(ArtifactFile(path), path)
    assert source is not None
    dapi = (("Biomarker", "DAPI"),)
    headers = [
        replace(source, path=tmp_path / "z.tif", file_uuid=None, reagent=dapi),
        replace(source, cycle=10, file_uuid=None, reagent=dapi),
        replace(source, path=tmp_path / "b.tif", file_uuid=None, reagent=dapi),
        source,
    ]
    channels, indices = select_channels(
        headers, cycles=frozenset([10, 1]), channel_names="cycle_marker", nuclei_marker="DAPI"
    )
    assert [c.name for c in channels] == ["R1 CD3", "R1 DAPI (1)", "R1 DAPI (2)", "R10 DAPI"]
    assert indices == (1, 2, 3)
    assert [c.source.path.name for c in channels] == ["a.tif", "b.tif", "z.tif", "a.tif"]


def test_generated_label_collision(tmp_path: Path) -> None:
    write_stack(tmp_path, [ChannelSpec("A", 1, "PE"), ChannelSpec("A", 2, "PE"), ChannelSpec("A (1)", 3, "PE")])
    with pytest.raises(ReaderFormatError, match="unique channel names"):
        macsima(tmp_path)
