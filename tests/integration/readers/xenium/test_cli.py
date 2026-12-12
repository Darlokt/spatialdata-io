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
    assert restored.attrs["xenium"]["metrics_summary"] == {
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
    assert restored.attrs["xenium"]["protein"] == {"scaling_factor": 10, "metric": "MEAN_PER_CELL_STAIN"}
    selected = [i for i, kind in enumerate(bundle.feature_types) if kind in fx.DEFAULT_TYPES]
    assert table.var["probe_annotation"].tolist() == [f"panel-{i}" for i in selected]
    np.testing.assert_array_equal(table.var["is_target"], np.asarray(selected) % 2 == 0)
    assert table.var["long_name"].tolist()[3:] == ["PD-1 protein", "VISTA protein"]
    assert table.var["long_name"].isna().tolist() == [True, True, True, False, False]
    assert table.var["codeword_index"].isna().tolist() == [True, True, True, False, False]
    translation = global_transform(restored.shapes["cell_boundaries"])
    assert isinstance(translation, Translation)
    np.testing.assert_array_equal(translation.translation, [HALF, HALF])
