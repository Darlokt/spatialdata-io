"""Convert staged CODEX regions and verify the resulting stores without the inputs."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import numpy as np
import pytest
import tifffile
from scipy import sparse
from spatialdata import read_zarr
from spatialdata.models import get_channel_names, get_table_keys
from spatialdata.transformations import Affine

from spatialdata_io import __main__, akoya_qptiff
from spatialdata_io._cli import cli
from spatialdata_io.readers.codex import codex
from tests._assertions import json_object, json_records
from tests.integration._coordinates import check_grid
from tests.integration.readers.codex._fixtures import (
    write_cim,
    write_csv,
    write_processor_markers,
    write_processor_table,
)

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import CliRunner
    from spatialdata import SpatialData


@pytest.mark.akoya_qptiff
def test_cim_pair_with_processor_cells(tmp_path: Path, runner: CliRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    """Both defaults select the same measured pages. Only CODEX imports the independent population."""
    root = tmp_path / "run"
    root.mkdir()
    monkeypatch.chdir(tmp_path)
    high = write_cim(root / "Sample_reg001.er.qptiff", stage_position=(1.25, 2.5))
    write_cim(root / "Sample_reg001.qptiff", stage_position=(1.25, 2.5), dtype="uint8")
    write_csv(root / "Sample_reg001_compensated.csv")
    (root / "Sample_reg001-channels.csv").write_text("Marker\nDAPI\nCD3\n")
    scan = akoya_qptiff(root)
    run = codex(root)
    for command in ("akoya-qptiff", "codex"):
        result = runner.invoke(cli, [command, "-i", "run", "-o", f"{command}.zarr"])
        assert result.exit_code == 0, (result.output, result.exception)

    def check_defaults(scan: SpatialData, run: SpatialData) -> None:
        assert not scan.tables
        assert not scan.shapes
        assert set(run.coordinate_systems) == {"image_um", "table_pixels"}
        assert get_table_keys(run.tables["reg001_table"]) == ("reg001_cell_circles", "region", "cell_id")
        assert run.shapes["reg001_cell_circles"].index.tolist() == [7, 2, 11]
        product = json_object(scan.attrs, "spatialdata_io", "elements", "fullres_image")
        paired = json_object(run.attrs, "spatialdata_io", "elements", "reg001_fullres_image")
        assert product["acquisition_id"] == "region_001"
        assert paired == {**product, "acquisition_id": "reg001"}
        assert json_object(product, "source")["acquisition_software"] == "CODEX Instrument Manager"
        channels = json_records(product["channels"])
        assert [ch["marker"] for ch in channels] == ["DAPI", "CD3"]
        assert [json_object(ch, "source")["page_index"] for ch in channels] == [0, 3]
        for data, key, frame in ((scan, "fullres_image", "global"), (run, "reg001_fullres_image", "image_um")):
            assert list(data.images) == [key]
            image = data.images[key]
            assert get_channel_names(image) == ["DAPI", "CD3"]
            np.testing.assert_array_equal(image.values, high, strict=True)
            check_grid(image, frame, first=(12500.25, 25000.25), spacing=(0.5, 0.5))

    check_defaults(scan, run)
    root.rename(tmp_path / "offline")
    stored_scan = read_zarr("akoya-qptiff.zarr")
    stored_run = read_zarr("codex.zarr")
    assert stored_scan.attrs == scan.attrs
    assert stored_run.attrs == run.attrs
    check_defaults(stored_scan, stored_run)


def test_staged_cli_matches_python(tmp_path: Path, runner: CliRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "staged run"
    write_processor_markers(root, "reg001")
    write_processor_table(root, 1)
    mask = np.zeros((32, 40), np.uint16)
    mask[1, 20], mask[30, 2], mask[8, 13] = 7, 2, 11
    tifffile.imwrite(root / "reg001_mask.tif", mask)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "reg001_mask.tif").mkdir()
    xy = ("x", "y")
    expected = codex(
        root,
        elements=("table", "cell_labels"),
        regions=("reg001",),
        label_files={"reg001": "reg001_mask.tif"},
        compensation="compensated",
        table_pixel_size_um=0.5,
        image_to_table=Affine(np.eye(3), input_axes=xy, output_axes=xy),
        table_target="cell_labels",
        scale_factors=(),
    )
    args = [
        "codex",
        "-i",
        str(root),
        "--elements",
        "table",
        "--elements",
        "cell_labels",
        "--regions",
        "reg001",
        "--label-files",
        "reg001",
        "reg001_mask.tif",
        "--compensation",
        "compensated",
        "--table-pixel-size-um",
        "0.5",
        "--image-to-table",
        "1",
        "0",
        "0",
        "0",
        "1",
        "0",
        "--table-target",
        "cell_labels",
        "--scale-factors",
        "none",
    ]
    result = runner.invoke(cli, [*args, "-o", "cells.zarr"])
    assert result.exit_code == 0, (result.output, result.exception)
    (root / "reg001_mask.tif").unlink()
    failure = runner.invoke(cli, [*args, "-o", "missing.zarr"])
    assert failure.exit_code != 0
    assert "reg001_mask.tif" in str(failure.exception)
    assert not (tmp_path / "missing.zarr").exists()
    root.rename(tmp_path / "offline")
    stored = read_zarr("cells.zarr")
    assert list(stored.tables) == ["reg001_table"]
    assert list(stored.labels) == ["reg001_cell_labels"]
    assert not stored.images
    assert not stored.shapes
    table = stored.tables["reg001_table"]
    original = expected.tables["reg001_table"]
    assert get_table_keys(table) == ("reg001_cell_labels", "region", "cell_id")
    assert table.obs["cell_id"].tolist() == [7, 2, 11]
    np.testing.assert_array_equal(table.obsm["spatial"], [[10, 0.75], [1.25, 15], [6.5, 4]])
    assert isinstance(original.X, sparse.csr_array)
    # AnnData may reopen persisted CSR as a matrix under its default settings.
    assert isinstance(table.X, (sparse.csr_array, sparse.csr_matrix))
    reopened = table.X
    np.testing.assert_array_equal(reopened.data, original.X.data)
    np.testing.assert_array_equal(reopened.indices, original.X.indices)
    np.testing.assert_array_equal(reopened.indptr, original.X.indptr)
    assert stored.attrs == expected.attrs
    np.testing.assert_array_equal(stored.labels["reg001_cell_labels"].values, mask)
    query = stored.query.bounding_box(
        axes=xy,
        min_coordinate=np.array([9.0, 0.0]),
        max_coordinate=np.array([11.0, 2.0]),
        target_coordinate_system="global",
    )
    assert query.tables["reg001_table"].obs["cell_id"].tolist() == [7]


def test_cell_table_override_uses_the_staged_root(
    tmp_path: Path, runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "staged run"
    write_processor_table(root, 1)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "cells.csv").mkdir()
    write_csv(root / "cells.csv")
    result = runner.invoke(
        cli,
        [
            "codex",
            "-i",
            str(root),
            "-o",
            "circles.zarr",
            "--elements",
            "table",
            "--elements",
            "cell_circles",
            "--cell-table-file",
            "cells.csv",
        ],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    root.rename(tmp_path / "offline")
    stored = read_zarr("circles.zarr")
    assert list(stored.shapes) == ["cell_circles"]
    assert get_table_keys(stored.tables["table"]) == ("cell_circles", "region", "cell_id")
    assert stored.shapes["cell_circles"].index.tolist() == [7, 2, 11]


def test_selects_one_native_region(tmp_path: Path, runner: CliRunner) -> None:
    root = tmp_path / "processed_2020-01-01"
    plane = np.arange(32 * 48, dtype=np.uint16).reshape(32, 48)
    for region in ["reg001", "reg002"]:
        folder = root / "stitched" / region
        folder.mkdir(parents=True)
        tifffile.imwrite(folder / f"{region}_cyc10_ch002_DAPI.tif", plane + 7)
        tifffile.imwrite(folder / f"{region}_cyc2_cha001_DAPI.tif", plane)
        tifffile.imwrite(folder / f"{region}_cyc9007199254740993_ch9007199254740995_DAPI-1.tif", plane + 9)

    output = tmp_path / "out.zarr"
    result = runner.invoke(
        cli, ["codex", "-i", str(root), "-o", str(output), "--regions", "reg002", "--elements", "fullres_image"]
    )
    assert result.exit_code == 0, (result.output, result.exception)
    root.rename(tmp_path / "offline")
    stored = read_zarr(output)
    assert list(stored.images) == ["reg002_fullres_image"]
    assert not stored.tables
    image = stored.images["reg002_fullres_image"]
    # A literal manufacturer label takes precedence over a generated suffix.
    assert get_channel_names(image) == ["DAPI", "DAPI-2", "DAPI-1"]
    product = json_object(stored.attrs, "spatialdata_io", "elements", "reg002_fullres_image")
    assert product["channels"] == [
        {"name": "DAPI", "source_name": "DAPI", "marker": "DAPI", "source": {"cycle": "2", "channel": "1"}},
        {"name": "DAPI-2", "source_name": "DAPI", "marker": "DAPI", "source": {"cycle": "10", "channel": "2"}},
        {
            "name": "DAPI-1",
            "source_name": "DAPI-1",
            "marker": "DAPI-1",
            "source": {"cycle": "9007199254740993", "channel": "9007199254740995"},
        },
    ]
    np.testing.assert_array_equal(image.data.compute(), np.stack([plane, plane + 7, plane + 9]))


@pytest.mark.parametrize(
    "options", [["--fullres-image-file", ""], ["--elements", "cell_labels", "--label-files", "A", ""]]
)
def test_blank_override_fails_before_discovery(tmp_path: Path, runner: CliRunner, options: list[str]) -> None:
    output = tmp_path / "out.zarr"
    result = runner.invoke(cli, ["codex", "-i", str(tmp_path), "-o", str(output), *options])
    assert result.exit_code == 1
    assert "paths must be nonblank" in str(result.exception)
    assert not output.exists()


def test_cim_routing_uses_staged_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Change only the table name to establish ownership and then select the malformed table."""
    root = tmp_path / "run"
    root.mkdir()
    write_cim(root / "Sample_reg001.qptiff")
    store = tmp_path / "result.zarr"

    def convert(*options: str, exit_code: int) -> str:
        monkeypatch.setattr(sys, "argv", ["spatialdata_io", "codex", "-i", str(root), "-o", str(store), *options])
        with pytest.raises(SystemExit) as caught:
            __main__.main()
        assert caught.value.code == exit_code
        return capsys.readouterr().err

    table = root / "report.csv"
    table.write_text("broken")
    assert "akoya_qptiff" in convert("--elements", "fullres_image", exit_code=1)
    assert not store.exists()

    table = table.rename(root / "Sample_reg001_compensated.csv")
    assert table.name in convert(exit_code=1)
    assert not store.exists()

    convert("--elements", "fullres_image", exit_code=0)
    root.rename(tmp_path / "offline")
    stored = read_zarr(store)
    assert list(stored.images) == ["reg001_fullres_image"]
    assert not stored.tables
