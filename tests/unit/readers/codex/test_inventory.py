"""Check staged CODEX names and independent source identities before opening any payload."""

from __future__ import annotations

from typing import TYPE_CHECKING

from spatialdata_io.readers._utils.paths.artifacts import DatasetRoot
from spatialdata_io.readers.codex._inventory import collect_inventory

if TYPE_CHECKING:
    from pathlib import Path


def test_staged_names_distinguish_panels_and_cell_exports(tmp_path: Path) -> None:
    for name in (
        "sample.channels.csv",
        "sample_CHANNELS.CSV",
        "sample.er.qptiff-Channels.csv",
        "channels.csv",
        "channelNames_report.csv",
        "tilemap.csv",
        "regionmap.csv",
        "mychannels.csv",
    ):
        (tmp_path / name).touch()

    stem = "Case A_reg0032"
    for suffix in ("qptiff", "er.qptiff", "channels.csv"):
        (tmp_path / f"{stem}.{suffix}").touch()
    for extension in ("csv", "fcs"):
        (tmp_path / f"{stem}_compensated.{extension}").symlink_to(tmp_path / "unstaged")

    inventory = collect_inventory(
        DatasetRoot.open(tmp_path, path_policy="strict"),
        None,
        cell_table_file=None,
        fullres_image_file=None,
        compensation=None,
        cells=True,
        references=None,
        masks=set(),
    )
    assert set(inventory.tables) == {"flat", "reg032"}
    assert [item.path.name for item in inventory.tables["flat"]] == ["mychannels.csv"]
    assert [(item.kind, item.sample, item.signal) for item in inventory.tables["reg032"]] == [
        ("csv", "Case A", "compensated"),
        ("fcs", "Case A", "compensated"),
    ]
    ((scan, encodings),) = inventory.regions["reg032"].scans
    assert (scan.stem, scan.sample, scan.region) == (stem, "Case A", "reg032")
    assert encodings.preferred().name == f"{stem}.er.qptiff"
