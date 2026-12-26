"""Check shared Akoya import records against measured pages and profile declarations."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING
from xml.sax.saxutils import escape

import numpy as np
import pytest

from spatialdata_io.readers._akoya._images import inspect_scan
from spatialdata_io.readers._akoya._provenance import scan_record
from spatialdata_io.readers._utils.errors import SourceIdentity
from spatialdata_io.readers._utils.paths.artifacts import require_file
from tests._assertions import json_records
from tests.integration.readers.akoya_qptiff._fixtures import QpiPage, write_pages

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.akoya_qptiff, pytest.mark.codex]


def test_reagent_metadata_only_enriches_matched_measured_channels(tmp_path: Path) -> None:
    base = QpiPage(np.zeros((32, 48), np.uint16), name="Fluor", marker="CD3")
    items = [
        {"markerName": "CD4", "clone": "EPR6855", "barcode": "BX003", "dye": "CY5"},
        {"markerName": "CD3", "clone": "../private", "reporter": "RX002", "exposure": 20},
        {"markerName": "Other", "clone": "unmatched-clone"},
    ]
    experiment = {"operatorName": "private-operator", "wells": [{"items": items}]}
    profile = escape(json.dumps({"experimentDescription": experiment}))
    path = tmp_path / "channels.qptiff"
    write_pages(
        path,
        [
            replace(base, scan_profile=profile, extra_xml="<ExposureTime>12000</ExposureTime>"),
            replace(base, marker="CD4"),
            replace(base, marker="CD8"),
        ],
    )

    scan = inspect_scan(require_file(path), context=SourceIdentity("akoya_qptiff", "QPI scan"))
    record = scan_record(scan, "region_001", scan.channel_ids)
    assert "private" not in json.dumps(record, allow_nan=False)
    channels = json_records(record["channels"])
    assert [channel["source"] for channel in channels] == [
        {
            "page_index": 0,
            "band_name": "Fluor",
            "exposure_us": 12000,
            "profile_cycle": "1",
            "profile_channel": "2",
            "profile_exposure_ms": 20.0,
            "profile_reporter": "RX002",
        },
        {
            "page_index": 1,
            "band_name": "Fluor",
            "profile_cycle": "1",
            "profile_channel": "1",
            "profile_reagent_barcode": "BX003",
            "profile_dye": "CY5",
        },
        {"page_index": 2, "band_name": "Fluor"},
    ]
    assert [channel.get("clone") for channel in channels] == [None, "EPR6855", None]


def test_cim_indices_survive_json_readers_with_binary64_numbers(tmp_path: Path) -> None:
    profile = (
        "<ExperimentV4><Cycles><Cycle><Index>9007199254740994</Index><Channels>"
        "<Channel><Index>9007199254740995</Index><MarkerName>CD3</MarkerName></Channel>"
        "</Channels></Cycle></Cycles></ExperimentV4>"
    )
    page = QpiPage(
        np.zeros((32, 48), np.uint16),
        marker="CD3",
        scan_profile=profile,
        extra_xml="<ImagingCycle>9007199254740993</ImagingCycle>",
    )
    path = tmp_path / "indices.qptiff"
    write_pages(path, [page], software="CODEX Instrument Manager")

    scan = inspect_scan(require_file(path), context=SourceIdentity("akoya_qptiff", "QPI scan"))
    record = scan_record(scan, "region_001", scan.channel_ids)
    source = json.loads(json.dumps(record), parse_int=float)["channels"][0]["source"]
    assert source["imaging_cycle_zero_based"] == "9007199254740993"
    assert source["profile_cycle"] == "9007199254740994"
    assert source["profile_channel"] == "9007199254740995"
