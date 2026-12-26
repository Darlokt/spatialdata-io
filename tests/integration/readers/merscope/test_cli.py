"""Convert real MERSCOPE files and verify independent stores and command failures."""

from __future__ import annotations

import subprocess
import sys
from traceback import format_exception_only
from typing import TYPE_CHECKING

import pytest
from numpy.testing import assert_array_equal
from scipy import sparse
from spatialdata import read_zarr
from spatialdata.models import get_table_keys
from spatialdata.transformations import get_transformation

from spatialdata_io import merscope
from spatialdata_io._cli.commands.merscope import merscope_command
from spatialdata_io.readers._utils.errors import ReaderFormatError
from tests._assertions import json_object
from tests.integration.readers.merscope._fixtures import write_merscope_dataset

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import CliRunner


def test_staged_selection_matches_python(tmp_path: Path) -> None:
    fixture = write_merscope_dataset(tmp_path, profile="cellpose2")
    (fixture.root / "detected_transcripts.csv").unlink()
    expected = merscope(
        fixture.root,
        elements=("table", "cell_boundaries", "cell_boundary_slices", "mosaics"),
        vpt_directory="vpt",
        boundary_z_layers=(2,),
        mosaic_z_layers=(0,),
        stains=("DAPI",),
    )
    image = expected.images["mosaic_z0"]
    pixels = image.data.compute()
    transform = get_transformation(image, get_all=True)
    expected.write(tmp_path / "python.zarr")
    (tmp_path / "vpt").touch()
    subprocess.run(
        [
            sys.executable,
            "-m",
            "spatialdata_io",
            "merscope",
            "--input",
            "slide/region",
            "--output",
            "cli.zarr",
            "--elements",
            "table",
            "--elements",
            "cell_boundaries",
            "--elements",
            "cell_boundary_slices",
            "--elements",
            "mosaics",
            "--vpt-directory",
            "vpt",
            "--boundary-z-layers",
            "2",
            "--mosaic-z-layers",
            "0",
            "--stains",
            "DAPI",
        ],
        cwd=tmp_path,
        check=True,
    )
    fixture.root.rename(tmp_path / "moved")
    python_store = read_zarr(tmp_path / "python.zarr")
    restored = read_zarr(tmp_path / "cli.zarr")
    assert restored.attrs == python_store.attrs == expected.attrs
    metadata = json_object(restored.attrs, "spatialdata_io")
    assert "elements" not in metadata
    assert metadata["dataset"] == {
        "slide_id": "slide",
        "region_id": "region",
        "dataset_id": "slide_region",
        "source": {"analysis": "vpt", "segmentation": "cellpose2"},
    }
    for result in (python_store, restored):
        assert set(result.shapes) == {"cell_boundaries", "cell_boundaries_z2"}
        assert set(result.images) == {"mosaic_z0"}
        assert set(result.tables) == {"table"}
        assert not result.points
        assert not result.labels
        table = result.tables["table"]
        assert get_table_keys(table) == ("cell_boundaries", "cells_region", "EntityID")
        footprints = result.shapes["cell_boundaries"]
        assert table.obs_names.tolist() == footprints.index.tolist() == ["9001", "9002", "9003"]
        assert table.obs["EntityID"].tolist() == footprints.index.tolist()
        assert_array_equal(footprints.geometry.area, [19, 4, 4])
        plane = result.shapes["cell_boundaries_z2"]
        assert plane["EntityID"].tolist() == ["9001"]
        assert plane["ZIndex"].tolist() == [2]
        assert plane["ZLevel"].tolist() == [4.5]
        assert plane.geometry.to_wkb().tolist() == expected.shapes["cell_boundaries_z2"].geometry.to_wkb().tolist()
        assert isinstance(table.X, sparse.csr_array | sparse.csr_matrix)
        assert_array_equal(table.X.data, [101, 104, 103, 101])
        blanks = table.obsm["blank"]
        assert isinstance(blanks, sparse.csr_array | sparse.csr_matrix)
        assert_array_equal(blanks.data, [102, 105])
        stored = result.images["mosaic_z0"]
        assert stored.coords["c"].values.tolist() == ["DAPI"]
        reopened = get_transformation(stored, get_all=True)
        assert isinstance(reopened, dict)
        assert isinstance(transform, dict)
        assert set(reopened) == set(transform) == {"global"}
        axes = ("c", "x", "y")
        assert_array_equal(
            reopened["global"].to_affine_matrix(axes, axes), transform["global"].to_affine_matrix(axes, axes)
        )
        assert pixels[0, 2, 3] == 163
        assert_array_equal(stored.data.compute(), pixels)


def test_default_conversion_with_events(tmp_path: Path, runner: CliRunner) -> None:
    fixture = write_merscope_dataset(tmp_path)
    output = tmp_path / "out.zarr"
    result = runner.invoke(merscope_command, ["-i", str(fixture.root), "-o", str(output)])
    assert result.exit_code == 0, result.exception
    fixture.root.rename(tmp_path / "moved")
    data = read_zarr(output)
    assert set(data.images) == {"mosaic_z0", "mosaic_z2"}
    assert set(data.shapes) == {"cell_boundaries"}
    assert get_table_keys(data.tables["table"]) == ("cell_boundaries", "cells_region", "EntityID")
    assert json_object(data.attrs, "spatialdata_io", "elements", "transcripts", "source") == {
        "event_origin": "instrument"
    }
    events = data.points["transcripts"].compute()
    assert events["cell_id"].tolist() == ["1001", "2002", "3003", "-1"]
    assert_array_equal(events["z_raw"], [0, 2, 2, 0])


def test_table_only_conversion(tmp_path: Path, runner: CliRunner) -> None:
    fixture = write_merscope_dataset(tmp_path)
    root = tmp_path / "tables"
    root.mkdir()
    for name in ("cell_by_gene.csv", "cell_metadata.csv"):
        (fixture.root / name).rename(root / name)
    output = tmp_path / "counts.zarr"
    result = runner.invoke(merscope_command, ["-i", str(root), "-o", str(output), "--elements", "table"])
    assert result.exit_code == 0, result.exception
    data = read_zarr(output)
    assert "spatialdata_attrs" not in data.tables["table"].uns
    assert not data.images
    assert not data.points
    assert not data.shapes


@pytest.mark.parametrize(
    ("product", "failure", "message"),
    [
        ("cell_boundary_slices", ValueError, "boundary_z_layers"),
        ("cell_boundaries", FileNotFoundError, "cell_boundaries.parquet"),
        ("transcripts", ReaderFormatError, "detected_transcripts.csv"),
    ],
)
def test_command_propagates_failures(
    tmp_path: Path, runner: CliRunner, product: str, failure: type[Exception], message: str
) -> None:
    fixture = write_merscope_dataset(tmp_path)
    (fixture.root / "cell_boundaries.parquet").unlink()
    (fixture.root / "detected_transcripts.csv").write_text("gene,global_x,global_y\nUnknown,1,2\n")
    result = runner.invoke(
        merscope_command, ["-i", str(fixture.root), "-o", str(tmp_path / "out.zarr"), "--elements", product]
    )
    assert result.exit_code != 0
    assert isinstance(result.exception, failure)
    assert message in "".join(format_exception_only(result.exception))
