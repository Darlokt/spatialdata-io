"""ISS conversions from staged inputs through independent Zarr stores."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import zarr
from anndata.tests.helpers import assert_equal
from scipy import sparse
from spatialdata import read_zarr
from spatialdata.models import get_table_keys
from spatialdata.transformations import Scale, get_transformation
from zarr.codecs import ZstdCodec

from spatialdata_io._cli import cli
from spatialdata_io.experimental import iss
from spatialdata_io.readers._utils.errors import ReaderFormatError

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from anndata import AnnData
    from click.testing import CliRunner
    from pytest_mock import MockerFixture

    from tests.integration.experimental.iss._fixtures import IssDataset


@pytest.mark.parametrize("linked_only", [False, True])
def test_conversion(
    iss_dataset: IssDataset,
    runner: CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    link_outside_root: Callable[[Path], Path],
    *,
    linked_only: bool,
) -> None:
    root = iss_dataset.root
    tmp_path = root.parent
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "cells.zarr"
    args = ["iss", "--input", "field", "--output", "cells.zarr"]
    if linked_only:
        (root / "raw.ome.tif").write_bytes(b"broken")
        expected = iss("field", elements=("cell_labels", "table"))
        args.extend(["--elements", "cell_labels", "--elements", "table"])
    else:
        (tmp_path / "image.tif").mkdir()
        (root / "raw.ome.tif").rename(root / "image.tif")
        link_outside_root(root / "image.tif")
        args.extend(["--fullres-image-file", "image.tif", "--raster-compressor", "zstd", "3"])
        strict = runner.invoke(cli, args)
        assert strict.exit_code != 0
        assert isinstance(strict.exception, ReaderFormatError)
        assert not output.exists()
        args.extend(["--path-policy", "relaxed"])
        expected = iss(root, fullres_image_file="image.tif", path_policy="relaxed")

    result = runner.invoke(cli, args)
    assert result.exit_code == 0, (result.exception, result.output)
    root.rename(tmp_path / "moved")
    restored = read_zarr(output)
    assert list(restored.images) == list(expected.images) == ([] if linked_only else ["fullres_image"])
    assert list(restored.labels) == list(expected.labels) == ["cell_labels"]
    assert list(restored.tables) == list(expected.tables) == ["table"]
    assert not restored.points
    assert not restored.shapes
    for key in [*restored.images, *restored.labels]:
        raster = restored.labels[key] if key == "cell_labels" else restored.images[key]
        original = expected.labels[key] if key == "cell_labels" else expected.images[key]
        # The writer may serialize an identity channel axis alongside XY.
        for model in (original, raster):
            transform = get_transformation(model, to_coordinate_system="global")
            assert isinstance(transform, Scale)
            np.testing.assert_allclose(
                transform.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")), np.diag([0.3, 0.7, 1])
            )
        values = iss_dataset.labels if key == "cell_labels" else iss_dataset.raw
        np.testing.assert_array_equal(raster.data.compute(), values, strict=True)
        if not linked_only:
            group = "labels" if key == "cell_labels" else "images"
            array = zarr.open_array(output, path=f"{group}/{key}/s0", mode="r")
            (compressor,) = array.compressors
            assert isinstance(compressor, ZstdCodec)
            assert compressor.level == 3
    if not linked_only:
        assert restored.images["fullres_image"].c.values.tolist() == ["DAPI", "CD3", "CD4"]
    _check_linked_table(restored.tables["table"], expected.tables["table"])


def _check_linked_table(table: AnnData, expected: AnnData) -> None:
    assert get_table_keys(table) == ("cell_labels", "region", "label_id")
    assert table.obs_names.tolist() == ["7", "2"]
    assert table.obs["label_id"].tolist() == [7, 2]
    assert table.obs["region"].tolist() == ["cell_labels"] * 2
    assert_equal(table.X, expected.X)
    for matrix in (table.X, table.layers["counts"]):
        assert isinstance(matrix, sparse.csr_array | sparse.csr_matrix)
        assert matrix.has_canonical_format
        np.testing.assert_array_equal(matrix.indptr, [0, 2, 4])
        np.testing.assert_array_equal(matrix.indices, [1, 2, 0, 2])
        np.testing.assert_array_equal(matrix.data, np.array([3, 1, 5, 2], dtype="f4"), strict=True)


@pytest.mark.parametrize(
    ("choices", "match"), [(["table"], "requires cell_labels"), (["cell_labels", "cell_labels"], "distinct")]
)
def test_invalid_selection_fails(tmp_path: Path, runner: CliRunner, choices: list[str], match: str) -> None:
    output = tmp_path / "bad.zarr"
    args = ["iss", "-i", str(tmp_path), "-o", str(output)]
    for choice in choices:
        args.extend(["--elements", choice])
    result = runner.invoke(cli, args)
    assert result.exit_code != 0
    assert isinstance(result.exception, ValueError)
    assert match in str(result.exception)
    assert not output.exists()


def test_writer_failure_propagates(
    iss_dataset: IssDataset, tmp_path: Path, runner: CliRunner, mocker: MockerFixture
) -> None:
    failure = OSError("cannot write output")
    mocker.patch("spatialdata.SpatialData.write", side_effect=failure)
    result = runner.invoke(cli, ["iss", "-i", str(iss_dataset.root), "-o", str(tmp_path / "out.zarr")])
    assert result.exit_code != 0
    assert result.exception is failure
