"""Exercise getting-started and developer examples against small datasets."""

from __future__ import annotations

import shlex
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from scipy import sparse
from spatialdata import SpatialData, read_zarr
from spatialdata.models import get_table_keys

from spatialdata_io import __version__
from spatialdata_io._cli import cli
from spatialdata_io.readers._utils.errors import ReaderFormatError
from tests._assertions import json_object
from tests.integration._guides import guide_text, run_guide
from tests.integration.readers.stereoseq._fixtures import write_dataset, write_square_gef
from tests.integration.readers.xenium._fixtures import HE_KEYPOINTS, XOA_3_0, XOA_4_0, Options, write_xenium_bundle

if TYPE_CHECKING:
    from collections.abc import Callable

    from click.testing import CliRunner


@pytest.mark.generic
def test_first_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.chdir(tmp_path)
    run_guide("getting-started/first-image.md", {})

    assert capsys.readouterr().out.splitlines() == ["('c', 'y', 'x') (2, 3, 4)", "[4, 5, 6, 7]"]


@pytest.mark.cli
@pytest.mark.xenium
def test_first_conversion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    runner: CliRunner,
    require_test_dataset: Callable[[str], Path],
) -> None:
    shutil.copytree(require_test_dataset("xenium_prime_mouse_ileum"), tmp_path / "mouse-ileum")
    monkeypatch.chdir(tmp_path)
    namespace: dict[str, object] = {}
    run_guide("getting-started/first-conversion.md", namespace)

    lines = capsys.readouterr().out.splitlines()
    assert lines[:3] == ["(23, 5006)", "['cell_labels']", "('c', 'y', 'x')"]
    assert lines[-3:-1] == ["(23, 5006)", "['cell_labels', 'nucleus_labels']"]
    restored = namespace["stored"]
    assert isinstance(restored, SpatialData)
    cells = restored.tables["table"]
    assert get_table_keys(cells) == ("cell_labels", "region", "label_id")
    assert cells.obs_names[0] == "akkfpngo-1"
    positions = cells.obsm["spatial"]
    assert isinstance(positions, np.ndarray)
    np.testing.assert_allclose(positions[0], [422.65, 287.56], atol=0.005)

    # Follow the shell route through the same checks with only its saved store available.
    (tmp_path / "mouse-ileum.zarr").rename(tmp_path / "python.zarr")
    _run_cli_example(runner, "getting-started/first-conversion.md")
    (tmp_path / "mouse-ileum").rename(tmp_path / "offline")
    run_guide("getting-started/first-conversion.md", {}, heading="Locate a cell in its mask")
    assert capsys.readouterr().out.strip() == "1353 1988 1 1"
    run_guide("user-guide/spatialdata/tables.md", {})
    table_output = capsys.readouterr().out.splitlines()
    assert "['A1cf', 'A2m', 'Aatf', 'Abca1']" in table_output
    assert "vendor cell centroid micrometer global" in table_output
    raster_example: dict[str, object] = {}
    run_guide("user-guide/spatialdata/rasters.md", raster_example)
    assert capsys.readouterr().out.splitlines()[0] == "(100, 100)"
    transforms = raster_example["transforms"]
    assert isinstance(transforms, dict)
    np.testing.assert_allclose(
        transforms["global"].to_affine_matrix(("x", "y"), ("x", "y")), np.diag([0.2125, 0.2125, 1])
    )
    run_guide("user-guide/troubleshooting.md", {})
    assert capsys.readouterr().out.splitlines()[-3:] == ["xenium", __version__, "5.0.0"]


def _run_cli_example(runner: CliRunner, page: str, *, heading: str | None = None) -> None:
    command = guide_text(page, heading).split("```bash\npython -m spatialdata_io ", 1)[1].split("```", 1)[0]
    result = runner.invoke(cli, shlex.split(command.replace("\\\n", " ")))
    assert result.exit_code == 0, result.output


def _convert_both_tabs(runner: CliRunner, page: str, output: Path) -> None:
    run_guide(page, {})
    output.rename("python.zarr")
    _run_cli_example(runner, page)


@pytest.mark.cli
@pytest.mark.xenium
def test_homepage_conversion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runner: CliRunner) -> None:
    bundle = write_xenium_bundle(tmp_path / "outs", XOA_3_0)
    monkeypatch.chdir(tmp_path)
    _convert_both_tabs(runner, "index.md", Path("sample.zarr"))
    bundle.root.rename("offline")
    namespace: dict[str, object] = {}
    run_guide("user-guide/spatialdata/saving.md", namespace)
    coordinates = {"stored": namespace["stored"]}
    run_guide("user-guide/spatialdata/tables.md", coordinates, heading="Check coordinate units and frames")
    for path in ("python.zarr", "sample.zarr"):
        stored = read_zarr(path)
        metadata = json_object(stored.attrs, "spatialdata_io")
        assert metadata == namespace["provenance"]
        assert metadata["reader"] == "xenium"
        assert metadata["package_version"] == __version__
        assert metadata["format_version"] == "5.0.0"
        assert json_object(metadata, "dataset", "source", "experiment")["analysis_sw_version"] == "xenium-3.0.0.15"
        assert {(kind, name) for kind, name, _ in stored.gen_elements()} == {
            ("tables", "table"),
            ("labels", "cell_labels"),
        }
        cells = stored.tables["table"]
        assert get_table_keys(cells) == ("cell_labels", "region", "label_id")
        assert cells.obs_names.tolist() == list(bundle.barcodes)


@pytest.mark.cli
@pytest.mark.xenium
def test_saved_alignment_example(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runner: CliRunner, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "outs"
    write_xenium_bundle(root, XOA_4_0, Options(aligned=("he",)))
    (root / "synthetic_keypoints.csv").write_text(HE_KEYPOINTS, encoding="utf-8")
    page = "readers/xenium_alignment.md"
    _run_cli_example(runner, page)
    root.rename("offline")
    run_guide(page, {}, heading="Check the alignment")
    assert capsys.readouterr().out.strip() == "global keypoints not_applicable"


@pytest.mark.cli
@pytest.mark.stereoseq
def test_stereoseq_mixed_example(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runner: CliRunner) -> None:
    monkeypatch.chdir(tmp_path)
    task = write_dataset(tmp_path / "task", family="outs", products=("registered", "cells", "square", "analysis"))
    write_square_gef(task.square.with_name("sample.gef"), bins=(1,))
    page = "readers/stereoseq.md"
    namespace: dict[str, object] = {}
    run_guide(page, namespace, heading="Combine counts, clustering and microscopy")
    _run_cli_example(runner, page, heading="Combine outputs on the command line")
    for data in (namespace["sdata"], read_zarr("result.zarr")):
        assert isinstance(data, SpatialData)
        assert set(data.tables) == {"bin_50_table", "cell_table", "cell_analysis_r0_5_table"}


@pytest.mark.cli
@pytest.mark.xenium
def test_select_circles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runner: CliRunner) -> None:
    bundle = write_xenium_bundle(tmp_path / "mouse-ileum", XOA_3_0)
    monkeypatch.chdir(tmp_path)
    _convert_both_tabs(runner, "user-guide/spatialdata/selection.md", Path("circles.zarr"))
    for path in ("python.zarr", "circles.zarr"):
        stored = read_zarr(path)
        assert {(kind, name) for kind, name, _ in stored.gen_elements()} == {
            ("tables", "table"),
            ("shapes", "cell_circles"),
        }
        cells = stored.tables["table"]
        assert get_table_keys(cells) == ("cell_circles", "region", "cell_id")
        assert set(cells.obs["cell_id"]) == set(stored.shapes["cell_circles"].index) == set(bundle.cell_ids)


def test_developer_tiff_example(capsys: pytest.CaptureFixture[str]) -> None:
    run_guide("development/implementation/rasters.md", {})
    assert capsys.readouterr().out.splitlines() == ["[[ 67  68]", " [ 99 100]]"]


@pytest.mark.xenium
def test_log_failed_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "mouse-ileum"
    root.mkdir()
    experiment = root / "experiment.xenium"
    experiment.write_text(
        '{"analysis_sw_version":"xenium-3.0.0","major_version":5,"minor_version":0,"patch_version":0,"pixel_size":0}'
    )

    with pytest.raises(ReaderFormatError) as caught:
        run_guide("reference/api.md", {}, heading="Log a failed read")

    assert any(record.exc_info and record.exc_info[1] is caught.value for record in caplog.records)
    assert "pixel_size" in caplog.text
    assert "5.0.0" in caplog.text
    assert str(experiment) in caplog.text
    assert sum("experiment" in note for note in caught.value.__notes__) == 1


@pytest.mark.cli
@pytest.mark.xenium
def test_developer_reader_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runner: CliRunner, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    page = "development/reader-workflow.md"
    namespace: dict[str, object] = {}
    run_guide(page, namespace, heading="Create a synthetic export")
    _run_cli_example(runner, page)
    run_guide(page, namespace, heading="Check the stored result")
    assert capsys.readouterr().out.splitlines() == ["['cell_circles']", "('cell_circles', 'region', 'cell_id')"]


@pytest.mark.cli
@pytest.mark.xenium
def test_reference_conversion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runner: CliRunner,
    require_test_dataset: Callable[[str], Path],
) -> None:
    shutil.copytree(require_test_dataset("xenium_prime_mouse_ileum"), tmp_path / "mouse-ileum")
    monkeypatch.chdir(tmp_path)
    namespace: dict[str, object] = {}
    run_guide("reference/api.md", namespace)
    expected = namespace["sdata"]
    assert isinstance(expected, SpatialData)

    _run_cli_example(runner, "reference/cli.md")

    run_guide("reference/cli.md", namespace)
    stored = namespace["stored"]
    assert isinstance(stored, SpatialData)
    assert set(stored.tables) == set(expected.tables) == {"table"}
    assert set(stored.labels) == set(expected.labels) == {"cell_labels"}
    assert not stored.images
    assert not stored.shapes
    assert not stored.points
    cells = stored.tables["table"]
    assert get_table_keys(cells) == ("cell_labels", "region", "label_id")
    assert cells.obs_names.equals(expected.tables["table"].obs_names)
    assert cells.var_names.equals(expected.tables["table"].var_names)
    actual_counts, expected_counts = cells.X, expected.tables["table"].X
    assert isinstance(actual_counts, sparse.csr_matrix | sparse.csr_array)
    assert isinstance(expected_counts, sparse.csr_array)
    assert (actual_counts - expected_counts).nnz == 0
