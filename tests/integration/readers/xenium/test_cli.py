"""Verify Xenium selections, analysis results and registered images after CLI conversion."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy import sparse
from spatialdata import read_zarr
from spatialdata.models import get_table_keys
from spatialdata.transformations import Affine, Translation

from spatialdata_io import xenium
from spatialdata_io._cli import cli
from tests._assertions import json_object
from tests.integration.readers.xenium import _fixtures as fx
from tests.integration.readers.xenium._assertions import annotations_frame, global_transform

if TYPE_CHECKING:
    from pathlib import Path

    import pytest
    from click.testing import CliRunner


HALF = fx.PIXEL_SIZE / 2


def test_explicit_cli_selection_and_metadata_round_trip(
    tmp_path: Path, runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "staged input"
    monkeypatch.chdir(tmp_path)
    bundle = fx.write_xenium_bundle(root, fx.XOA_3_0, fx.Options(analysis="archive"))
    (root / "metrics_summary.csv").write_text("code,num_cells_detected,extension\n007,4,18446744073709551615\n")
    output = tmp_path / "selected.zarr"
    expected = xenium(root, elements=("table", "cell_circles"), table_target="cell_circles", analysis=True)
    arguments = [
        "xenium",
        "-i",
        root.name,
        "--elements",
        "table",
        "--elements",
        "cell_circles",
        "--analysis",
        "--table-target",
        "cell_circles",
    ]
    invoked = runner.invoke(cli, [*arguments, "-o", str(output)])
    assert invoked.exit_code == 0, invoked.output
    (root / "cells.parquet").unlink()
    failed = runner.invoke(cli, [*arguments, "-o", "missing.zarr"])
    assert failed.exit_code != 0
    assert "cells" in str(failed.exception)
    assert not (tmp_path / "missing.zarr").exists()
    root.rename(tmp_path / "offline")
    restored = read_zarr(output)
    assert "xenium" not in restored.attrs
    assert "elements" not in json_object(restored.attrs, "spatialdata_io")
    assert not restored.labels
    assert not restored.points
    assert not restored.images
    assert set(restored.shapes) == {"cell_circles"}
    table = restored.tables["table"]
    assert get_table_keys(table) == ("cell_circles", "region", "cell_id")
    assert table.obs["cell_id"].tolist() == list(bundle.cell_ids)
    assert restored.shapes["cell_circles"].index.tolist() == list(bundle.cell_ids)
    np.testing.assert_array_equal(restored.shapes["cell_circles"].geometry, expected.shapes["cell_circles"].geometry)
    np.testing.assert_array_equal(restored.shapes["cell_circles"].radius, expected.shapes["cell_circles"].radius)
    pd.testing.assert_series_equal(
        annotations_frame(table.obs)["gene_expression_graphclust"],
        annotations_frame(expected.tables["table"].obs)["gene_expression_graphclust"],
    )
    pd.testing.assert_frame_equal(
        table.uns["diffexp"]["gene_expression_graphclust"],
        expected.tables["table"].uns["diffexp"]["gene_expression_graphclust"],
        check_exact=True,
    )
    assert json_object(restored.attrs, "spatialdata_io", "dataset", "source")["metrics_summary"] == {
        "code": "007",
        "num_cells_detected": 4,
        "extension": "18446744073709551615",
    }


def test_zarr_round_trip_through_the_cli(tmp_path: Path, runner: CliRunner) -> None:
    bundle = fx.write_xenium_bundle(tmp_path / "input", fx.XOA_4_0, fx.Options(aligned=("he",)))
    (bundle.root / "synthetic_keypoints.csv").write_text(fx.HE_KEYPOINTS)
    output = tmp_path / "output.zarr"

    invoked = runner.invoke(cli, ["xenium", "-i", str(bundle.root), "-o", str(output), "--he-alignment", "affine"])

    assert invoked.exit_code == 0, invoked.output
    bundle.root.rename(tmp_path / "offline")
    restored = read_zarr(output)
    assert json_object(restored.attrs, "spatialdata_io", "elements", "he_image", "registration") == {
        "transform_source": "keypoints",
        "fit_model": "affine",
        "frame": "global",
        "units": "micrometer",
        "landmark_check": "not_applicable",
    }
    affine = global_transform(restored.images["he_image"])
    assert isinstance(affine, Affine)
    expected = np.diag([fx.PIXEL_SIZE, fx.PIXEL_SIZE, 1]) @ [[2, 0, 10], [0, 4, 20], [0, 0, 1]]
    np.testing.assert_allclose(affine.to_affine_matrix(("x", "y"), ("x", "y")), expected, atol=1e-14)
    table = restored.tables["table"]
    # Storage round trips return AnnData's own sparse type; compare exact values only.
    assert isinstance(table.X, sparse.csr_array | sparse.csr_matrix)
    np.testing.assert_array_equal(table.X.toarray(), bundle.expected_expression())
    assert get_table_keys(table) == ("cell_labels", "region", "label_id")
    assert table.uns["spatialdata_io_positions"]["coordinates"]["spatial"]["frame"] == "global"
    assert len(restored.points["transcripts"]) == len(bundle.transcripts.x)
    assert restored.shapes["nucleus_boundaries"].index.tolist() == list(bundle.nucleus_labels)
    assert json_object(restored.attrs, "spatialdata_io", "elements", "table", "source")["protein"] == {
        "scaling_factor": 10,
        "metric": "MEAN_PER_CELL_STAIN",
    }
    selected = [i for i, kind in enumerate(bundle.feature_types) if kind in fx.DEFAULT_TYPES]
    assert table.var["probe_annotation"].tolist() == [f"panel-{i}" for i in selected]
    np.testing.assert_array_equal(table.var["is_target"], np.asarray(selected) % 2 == 0)
    assert table.var["long_name"].tolist()[3:] == ["PD-1 protein", "VISTA protein"]
    assert table.var["long_name"].isna().tolist() == [True, True, True, False, False]
    assert table.var["codeword_index"].isna().tolist() == [True, True, True, False, False]
    translation = global_transform(restored.shapes["cell_boundaries"])
    assert isinstance(translation, Translation)
    np.testing.assert_array_equal(translation.translation, [HALF, HALF])


def test_explorer_transcripts_cli(tmp_path: Path, runner: CliRunner) -> None:
    root = tmp_path / "outs"
    fx.write_xenium_bundle(root, fx.XOA_4_0)
    fx.write_explorer(root)
    (root / "transcripts.parquet").write_bytes(b"broken")
    mixed = xenium(
        root,
        elements=("transcripts", "table"),
        table_target=None,
        feature_types=("Protein Expression",),
        transcripts_source="explorer",
    )
    assert set(mixed.tables["table"].var["feature_types"]) == {"Protein Expression"}
    expected = mixed.points["transcripts"].compute()
    minimal = tmp_path / "minimal"
    minimal.mkdir()
    for name in ("experiment.xenium", "transcripts.zarr.zip"):
        (root / name).rename(minimal / name)
    output = tmp_path / "events.zarr"
    args = ["xenium", "-i", str(minimal), "-o", str(output), "--elements", "transcripts"]
    failed = runner.invoke(cli, args)
    assert failed.exit_code != 0
    assert "--transcripts-source explorer" in str(failed.exception)
    result = runner.invoke(cli, [*args, "--transcripts-source", "explorer"])
    assert result.exit_code == 0, result.exception
    minimal.rename(tmp_path / "offline")
    restored = read_zarr(output)
    records = json_object(mixed.attrs, "spatialdata_io", "elements")
    assert set(records) == {"table", "transcripts"}
    assert json_object(restored.attrs, "spatialdata_io", "elements") == {"transcripts": records["transcripts"]}
    archive = json_object(records, "transcripts", "source")
    assert archive["encoding"] == "explorer"
    assert archive["archive_version"] == "5.2"
    assert json_object(restored.attrs, "spatialdata_io")["format_version"] == "6.0.0"
    assert not restored.tables
    points = restored.points["transcripts"]
    assert points.attrs["spatialdata_attrs"] == {"feature_key": "feature_name"}  # pyrefly: ignore[unsupported-operation] - SpatialData attaches a dict to the Dask frame.
    assert "cell_id" not in points
    assert "overlaps_nucleus" not in points
    pd.testing.assert_frame_equal(expected, points.compute(), check_dtype=False, check_exact=True)
