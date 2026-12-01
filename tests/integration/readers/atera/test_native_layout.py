"""Physical files independently encode every channel and level of the two native stain profiles."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
import tifffile

from tests.integration.readers.atera.image_fixture import IMAGE_ENTRY, VOLUME_ENTRY, write_images, write_manifest

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(("stained", "channel_indices"), [(True, (0, 3, 2, 1)), (False, (0, 1))])
def test_physical_planes(tmp_path: Path, *, stained: bool, channel_indices: tuple[int, ...]) -> None:
    manifest = json.loads(write_manifest(tmp_path, stained=stained).read_text())
    write_images(tmp_path, stained=stained)
    assert manifest["images"]["morphology_2d_filepath"] == IMAGE_ENTRY
    members = sorted((tmp_path / IMAGE_ENTRY).parent.glob("*.tif"))
    for i, member in zip(channel_indices, members, strict=True):
        with tifffile.TiffFile(member, is_ome=False) as physical:
            plane, reduced = physical.series[0].levels
            assert plane.asarray()[0, 0] == 10 + i
            assert reduced.asarray()[0, 0] == 100 + i
    with tifffile.TiffFile(tmp_path / VOLUME_ENTRY) as volume:
        assert volume.series[0].levels[1].asarray()[:, 0, 0].tolist() == [30, 31, 32]
