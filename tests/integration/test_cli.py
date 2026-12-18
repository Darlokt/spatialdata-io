"""Exercise the process exit status and diagnostics observed by shell workflows."""

from __future__ import annotations

import subprocess
import sys
from typing import TYPE_CHECKING

from anndata.tests.helpers import assert_equal
from spatialdata import read_zarr

from tests.integration.readers.visium._fixtures import write_spots

if TYPE_CHECKING:
    from pathlib import Path


def _run(root: Path, command: str, *options: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - Fixed local module with test-owned arguments.
        [sys.executable, "-m", "spatialdata_io", command, "-i", "source", "-o", "out.zarr", *options],
        cwd=root,
        text=True,
        capture_output=True,
        check=False,
    )


def test_option_and_input_failures(tmp_path: Path) -> None:
    (tmp_path / "source").mkdir()
    syntax = _run(tmp_path, "visium", "--chunks", "0")
    assert syntax.returncode == 2
    assert "--chunks" in syntax.stderr
    assert "Traceback" not in syntax.stderr

    missing = _run(tmp_path, "visium", "--elements", "spots")
    assert missing.returncode == 1
    assert missing.stderr.count("filtered_feature_bc_matrix.h5") == 1
    assert "count matrix" in missing.stderr
    assert "Traceback" not in missing.stderr

    incompatible = _run(tmp_path, "xenium", "--elements", "table")
    assert incompatible.returncode == 1
    assert "table_target" in incompatible.stderr
    for result in (syntax, missing, incompatible):
        assert not result.stdout
    assert not (tmp_path / "out.zarr").exists()


def test_existing_store_survives_failed_conversion(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    write_spots(source)
    created = _run(tmp_path, "visium", "--elements", "spots")
    assert created.returncode == 0, created.stderr
    path = tmp_path / "out.zarr"
    original = read_zarr(path)
    expected = original.tables["table"].copy()
    circles = original.shapes["spot_circles"].copy()

    failed = _run(tmp_path, "visium", "--elements", "hires_image")
    assert failed.returncode == 1
    assert "already exists" in failed.stderr
    assert not failed.stdout
    restored = read_zarr(path)
    assert not restored.images
    assert restored.shapes["spot_circles"].equals(circles)
    assert_equal(restored.tables["table"], expected, exact=True)


def test_translated_parser_detail_is_printed_once(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    positions = write_spots(source, version="v1")
    positions.write_text("valid,1,2,3,4,5\ninvalid-barcode,1,2,3,4\n")
    result = _run(tmp_path, "visium", "--elements", "spots")
    assert result.returncode == 1
    assert result.stderr.count("invalid-barcode") == 1
    assert positions.name in result.stderr
    assert "Traceback" not in result.stderr
