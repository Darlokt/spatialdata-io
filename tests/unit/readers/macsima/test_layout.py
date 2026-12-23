"""Region inventory, path identity, and selection before inspection."""

from __future__ import annotations

import os
import shutil
from typing import TYPE_CHECKING

import numpy as np
import pytest
from spatialdata.models import get_channel_names

from spatialdata_io import macsima
from spatialdata_io.readers._utils.errors import ReaderFormatError
from tests._assertions import json_object
from tests.integration.readers.macsima._fixtures import (
    SCAN_CHANNELS,
    full_resolution,
    scan_xml,
    write_channel,
    write_stack,
    write_xml,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_root_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError) as error:
        macsima(tmp_path / "missing")
    assert error.value.filename == str(tmp_path / "missing")
    file = tmp_path / "file"
    file.touch()
    with pytest.raises(NotADirectoryError):
        macsima(file)
    with pytest.raises(ReaderFormatError, match="no OME"):
        macsima(tmp_path)
    with pytest.raises(ReaderFormatError, match="no regions"):
        macsima(tmp_path, layout="multiple_regions")
    write_xml(tmp_path / "preview.tif", "")
    with pytest.warns(UserWarning, match="preview"), pytest.raises(ReaderFormatError, match="no OME"):
        macsima(tmp_path)


def test_prunes_before_descent(tmp_path: Path) -> None:
    for folder in (".hidden", "__MACOSX"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "bad.tif").symlink_to(tmp_path / "missing")
    (tmp_path / "._a.tif").touch()
    (tmp_path / "plain.txt").touch()
    (tmp_path / "nested").symlink_to(tmp_path, target_is_directory=True)
    write_channel(tmp_path / "dir.tif" / "sub", SCAN_CHANNELS[0], stored_name="A.TIFF", index=0)
    assert get_channel_names(macsima(tmp_path).images["fullres_image"]) == ["CD3"]
    link = tmp_path / "broken.TiF"
    link.symlink_to(tmp_path / "absent")
    with pytest.raises(FileNotFoundError):
        macsima(tmp_path)
    link.unlink()
    if hasattr(os, "mkfifo"):
        os.mkfifo(link)
        with pytest.raises(ReaderFormatError, match="regular file"):
            macsima(tmp_path)


def test_region_inventory(tmp_path: Path) -> None:
    (tmp_path / "bad.tif").touch()
    (tmp_path / "A").mkdir()
    write_stack(tmp_path / "B", SCAN_CHANNELS[:1])
    write_stack(tmp_path / "_", SCAN_CHANNELS[1:2])
    with pytest.warns(UserWarning, match="empty region") as warnings:
        all_regions = macsima(tmp_path, layout="multiple_regions")
    assert warnings[0].filename == __file__
    assert list(all_regions.images) == ["region_002_fullres_image", "region_003_fullres_image"]
    for names in (["B"], ["_", "B"]):
        selected = macsima(tmp_path, layout="multiple_regions", regions=names)
        assert next(iter(selected.images)) == "region_002_fullres_image"
        assert "region_002" in selected.coordinate_systems
    with pytest.raises(ReaderFormatError, match="no OME"):
        macsima(tmp_path, layout="multiple_regions", regions=["A"])
    with pytest.raises(ValueError, match="unknown regions"):
        macsima(tmp_path, layout="multiple_regions", regions=["b"])


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "copy"])
def test_duplicate_sources(tmp_path: Path, kind: str) -> None:
    file = tmp_path / "a.tif"
    write_xml(file, scan_xml())
    other = tmp_path / "b.tif"
    if kind == "copy":
        shutil.copyfile(file, other)
    elif kind == "hardlink":
        other.hardlink_to(file)
    else:
        other.symlink_to(file)
    with pytest.raises(ReaderFormatError, match="duplicate UUID" if kind == "copy" else "alias") as error:
        macsima(tmp_path)
    assert "a.tif" in str(error.value)
    assert any("b.tif" in note for note in error.value.__notes__)


def test_logical_link_order_and_region_name(tmp_path: Path) -> None:
    root = tmp_path / ".source"
    root.mkdir()
    planes = [write_channel(root, SCAN_CHANNELS[0], index=i, stored_name=f"{i}.bin") for i in range(2)]
    (root / "a.tif").symlink_to(root / "1.bin")
    (root / "b.tif").symlink_to(root / "0.bin")
    (tmp_path / "linked").symlink_to(root, target_is_directory=True)
    result = macsima(tmp_path, layout="multiple_regions")
    assert json_object(result.attrs, "spatialdata_io", "acquisitions", "region_001", "source")["folder"] == "linked"
    image = full_resolution(result.images["region_001_fullres_image"])
    np.testing.assert_array_equal(image.data.compute(), np.stack(planes[::-1]))


@pytest.mark.parametrize("directory", [True, False])
def test_external_staging(tmp_path: Path, *, directory: bool) -> None:
    root = tmp_path / "root"
    source = tmp_path / "outside"
    root.mkdir()
    pixels = write_channel(source, SCAN_CHANNELS[0], index=0, stored_name="0.tif")
    if directory:
        (root / "region").symlink_to(source, target_is_directory=True)
    else:
        (root / "region").mkdir()
        (root / "region" / "0.tif").symlink_to(source / "0.tif")
    with pytest.raises(ReaderFormatError):
        macsima(root, layout="multiple_regions")
    result = macsima(root, layout="multiple_regions", path_policy="relaxed")
    np.testing.assert_array_equal(
        full_resolution(result.images["region_001_fullres_image"]).data.compute(), pixels[None]
    )
