"""Write an unlinked, feature-projected native Atera count store through the CLI."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import tifffile
from spatialdata import read_zarr
from spatialdata.transformations import Affine, get_transformation

from spatialdata_io._cli import cli
from tests.integration.readers.atera.image_fixture import write_manifest
from tests.integration.readers.atera.matrix_fixture import write_matrices

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import CliRunner


def test_cli_writes_selected_table_and_fitted_he_image(tmp_path: Path, runner: CliRunner) -> None:
    write_manifest(tmp_path)
    write_matrices(tmp_path)
    tifffile.imwrite(tmp_path / "sample_he_image.ome.tif", np.zeros((16, 16), dtype=np.uint8))
    (tmp_path / "sample_he_imagealignment.csv").write_text("1,0,0\n0,1,0\n0,0,1\n")
    (tmp_path / "sample_keypoints.csv").write_text(
        "fixedX,fixedY,alignmentX,alignmentY\n10,20,0,0\n14,20,2,0\n10,28,0,2\n14,28,2,2\n"
    )
    output = tmp_path / "selected.zarr"
    result = runner.invoke(
        cli,
        [
            "atera",
            "-i",
            str(tmp_path),
            "-o",
            str(output),
            "--include-table",
            "--table-target",
            "none",
            "--feature-ids",
            "CONTROL_A",
            "--morphology-level",
            "none",
            "--no-include-cell-labels",
            "--include-aligned-images",
            "--he-alignment",
            "similarity",
        ],
    )
    assert result.exit_code == 0, result.output
    restored = read_zarr(output)
    assert restored.tables["table"].var_names.tolist() == ["CONTROL_A"]
    assert restored.tables["table"].shape == (3, 1)
    assert not restored.labels
    transform = get_transformation(restored.images["he_image"], to_coordinate_system="global")
    assert isinstance(transform, Affine)
    np.testing.assert_allclose(
        transform.to_affine_matrix(("x", "y"), ("x", "y")), [[0.75, 0, 2.25], [0, 0.75, 5.25], [0, 0, 1]], atol=1e-14
    )
