"""Registered Generic command workflows with staged files and independent destinations."""

from __future__ import annotations

import errno
import subprocess
import sys
from typing import TYPE_CHECKING

import numpy as np
import pytest
from shapely.geometry import box
from spatialdata import read_zarr
from spatialdata.transformations import Identity, Scale, get_transformation

from spatialdata_io import generic_to_zarr
from spatialdata_io._cli import cli
from tests.integration.readers.generic._fixtures import write_geojson, write_markers, write_series

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import CliRunner
    from pytest_mock import MockerFixture


def test_staged_conversion_matches_python(tmp_path: Path, runner: CliRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    source = inputs / "slide.ome.tif"
    values = write_markers(source)
    raw = source.rename(inputs / "raw")
    annotations = write_geojson(inputs / "regions", [box(2, 5, 7, 9)], feature_ids=["007"])
    monkeypatch.chdir(work)
    image = work / "slide.ome.tif"
    regions = work / "regions.geojson"
    image.symlink_to(raw)
    regions.symlink_to(annotations)

    generic_to_zarr(
        "slide.ome.tif", output="python.zarr", coordinate_system="global", data_axes="cyx", scale_factors=()
    )
    generic_to_zarr(
        "regions.geojson",
        output="python.zarr",
        name="regions",
        append=True,
        coordinate_system="source_pixels",
        use_feature_ids=True,
    )
    created = runner.invoke(
        cli,
        [
            "generic",
            "-i",
            "slide.ome.tif",
            "-o",
            "cli.zarr",
            "--coordinate-system",
            "global",
            "--data-axes",
            "cyx",
            "--scale-factors",
            "none",
        ],
    )
    assert created.exit_code == 0, created.output
    assert "Created cli.zarr" in created.output
    appended = runner.invoke(
        cli,
        [
            "generic",
            "-i",
            "regions.geojson",
            "-o",
            "cli.zarr",
            "--name",
            "regions",
            "--append",
            "--coordinate-system",
            "source_pixels",
            "--use-feature-ids",
        ],
    )
    assert appended.exit_code == 0, appended.output
    assert "Appended to cli.zarr" in appended.output

    inputs.rename(tmp_path / "offline")
    for store in ("python.zarr", "cli.zarr"):
        result = read_zarr(work / store)
        assert set(result.images) == {"image"}
        assert set(result.shapes) == {"regions"}
        assert result.attrs["spatialdata_io_reader"] == "generic"
        assert result.attrs["spatialdata_io_software_version"]
        assert "spatialdata_io_format_version" not in result.attrs
        raster = result.images["image"]
        assert raster.dims == ("c", "y", "x")
        assert raster.dtype == values.dtype
        assert raster.c.values.tolist() == ["Zn", "A", "F"]
        np.testing.assert_array_equal(raster.data.compute(), values)
        assert get_transformation(raster, get_all=True) == {"global": Scale([1, 2, 0.5], axes=("c", "y", "x"))}
        shapes = result.shapes["regions"]
        assert shapes.index.tolist() == ["007"]
        assert shapes.geometry.iloc[0].equals_exact(box(2, 5, 7, 9), 0)
        assert get_transformation(shapes, get_all=True) == {"source_pixels": Identity()}


def test_selected_series_and_failed_append(tmp_path: Path, runner: CliRunner) -> None:
    path = tmp_path / "stack.ome.tif"
    write_series(path)
    output = tmp_path / "sample.zarr"
    args = [
        "generic",
        "-i",
        str(path),
        "-o",
        str(output),
        "--coordinate-system",
        "slide",
        "--tiff-series",
        "1",
        "--data-axes",
        "yx",
        "--chunks",
        "8",
        "--scale-factors",
        "auto",
        "--raster-compressor",
        "zstd",
        "4",
    ]
    output.mkdir()
    empty = runner.invoke(cli, args)
    assert empty.exit_code == 1
    assert "new --output" in empty.stderr
    assert "append=True" not in empty.stderr
    assert not empty.stdout
    output.rmdir()

    result = runner.invoke(cli, args)
    assert result.exit_code == 0, result.output
    path.write_bytes(b"broken")
    for extra, expected in [((), "--append"), (["--append", "--name", "IMAGE"], "already exists")]:
        failure = runner.invoke(cli, [*args, *extra])
        assert failure.exit_code != 0
        assert expected in failure.stderr
        assert not failure.stdout
    stored = read_zarr(output)
    assert set(stored.images) == {"image"}
    raster = stored.images["image"]["scale0"]["image"]
    np.testing.assert_array_equal(raster.data.compute(), np.full((1, 17, 24), 32))
    assert get_transformation(raster, get_all=True) == {"slide": Scale([1, 2, 2], axes=("c", "y", "x"))}


@pytest.mark.parametrize("axes", ["yyy", "yx"])
def test_command_failure_in_script(tmp_path: Path, axes: str) -> None:
    source = tmp_path / "sample.tif"
    source.touch()
    output = tmp_path / "failed.zarr"
    result = subprocess.run(  # noqa: S603 - Fixed local module and synthetic paths.
        [
            sys.executable,
            "-m",
            "spatialdata_io",
            "generic",
            "-i",
            str(source),
            "-o",
            str(output),
            "--coordinate-system",
            "px",
            "--data-axes",
            axes,
        ],
        check=False,
        text=True,
        capture_output=True,
        cwd=tmp_path,
    )
    assert result.returncode != 0
    if axes == "yyy":
        assert "data_axes" in result.stderr
    else:
        assert "Traceback" not in result.stderr
        assert "generic image" in result.stderr
    assert result.stderr.count(str(source)) == 1
    assert not result.stdout
    assert not output.exists()


def test_writer_failure_is_reported(tmp_path: Path, runner: CliRunner, mocker: MockerFixture) -> None:
    source = write_geojson(tmp_path / "regions.geojson", [box(0, 0, 1, 1)])
    output = tmp_path / "failed.zarr"
    writer = mocker.patch("spatialdata.SpatialData.write", side_effect=OSError("disk full"))
    args = ["generic", "-o", str(output), "--coordinate-system", "px", "-i"]
    for file in (tmp_path / "missing.tif", tmp_path, source):
        result = runner.invoke(cli, [*args, str(file)])
        assert result.exit_code != 0
        assert str(file) in result.stderr
        assert not result.stdout
    assert "disk full" in result.stderr

    # A conflict inside the writer does not mean the requested store already existed.
    writer.side_effect = FileExistsError(errno.EEXIST, "Conflicting file", str(output / "metadata"))
    conflict = runner.invoke(cli, [*args, str(source)])
    assert conflict.exit_code == 1
    assert "Conflicting file" in conflict.stderr
    assert "--append" not in conflict.stderr
    assert not conflict.stdout


@pytest.mark.parametrize("failure", [ValueError("unexpected value"), IndexError("unexpected index")])
def test_unexpected_writer_error_propagates(
    tmp_path: Path, runner: CliRunner, mocker: MockerFixture, failure: Exception
) -> None:
    source = write_geojson(tmp_path / "regions.geojson", [box(0, 0, 1, 1)])
    mocker.patch("spatialdata.SpatialData.write", side_effect=failure)
    result = runner.invoke(
        cli, ["generic", "-i", str(source), "-o", str(tmp_path / "out.zarr"), "--coordinate-system", "px"]
    )
    assert result.exception is failure
    assert not result.stdout
