"""Exercise bounded map parsing, H5AD decoding and annotation relationships."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile, DatasetRoot
from spatialdata_io.readers.dbit._layout import SpotsLayout
from spatialdata_io.readers.dbit._tables import read_barcodes, read_spots

if TYPE_CHECKING:
    from pytest_mock import MockerFixture


def test_literal_fields_and_line_endings(tmp_path: Path) -> None:
    path = ArtifactFile(tmp_path / "map")
    path.write_bytes(b'\xef\xbb\xbf"A1"\t"AAaaAAAA"\r\n\r\nB2\tAAAAAAAA\nA2\tCCCCCCCC\nB1\tCCCCCCCC')
    barcodes = read_barcodes(path)
    assert barcodes.a == {"AAAAAAAA": 1, "CCCCCCCC": 2}
    assert barcodes.b == {"CCCCCCCC": 1, "AAAAAAAA": 2}


@pytest.mark.parametrize("field", ['"AAAAAAAA', '"AAAA"AAAA'])
def test_partial_quotes_cannot_change_a_barcode(tmp_path: Path, field: str) -> None:
    path = ArtifactFile(tmp_path / "map")
    path.write_text(f"A1\tAAAAAAAA\nB1\t{field}", encoding="utf-8")
    with pytest.raises(ReaderFormatError, match="sequence") as caught:
        read_barcodes(path)
    assert any(str(path) in note for note in caught.value.__notes__)


@pytest.mark.parametrize("data", [b"", b"A1\tAAA\t1", b"B1", b"A1\t\xff", b"A1\t" + b"A" * 16384])
def test_bad_stream_closes(tmp_path: Path, mocker: MockerFixture, data: bytes) -> None:
    path = ArtifactFile(tmp_path / "map")
    path.write_bytes(data)
    opened = mocker.spy(Path, "open")
    with pytest.raises(ReaderFormatError, match=r"barcode positions.*map"):
        read_barcodes(path)
    assert opened.spy_return.closed


@pytest.mark.parametrize("rows", [101, 200_000])
def test_excess_records_are_rejected_before_collection(tmp_path: Path, rows: int, mocker: MockerFixture) -> None:
    path = ArtifactFile(tmp_path / "map")
    path.write_bytes(b"A1\tAAAAAAAA\n" * rows)
    offsets: list[int] = []

    def track_close() -> None:
        offsets.append(stream.tell())
        close()

    stream = path.open("rb")
    close = stream.close
    mocker.patch.object(stream, "close", side_effect=track_close)
    mocker.patch.object(Path, "open", return_value=stream)
    with pytest.raises(ReaderFormatError, match=r"at most 100"):
        read_barcodes(path)
    assert stream.closed
    if rows > 101:
        assert offsets[0] < path.stat().st_size


def _layout(root: Path, table: ad.AnnData, ids: tuple[str, ...] = ("A" * 16,)) -> SpotsLayout:
    path = ArtifactFile(root / "sample.h5ad")
    positions = ArtifactFile(root / "map")
    positions.write_text("A1\tAAAAAAAA\nB1\tAAAAAAAA\n", encoding="utf-8")
    table.obs.index = pd.Index(ids, name=table.obs.index.name)
    table.write_h5ad(path)
    return SpotsLayout(DatasetRoot.open(root, path_policy="strict"), "sample", path, positions, None)


@pytest.mark.parametrize(("ids", "message"), [(("T" * 16,), "unknown B"), (("A" * 16, "C" * 16), "at most 1 spot")])
def test_grid_mismatch_identifies_both_sources(tmp_path: Path, ids: tuple[str, ...], message: str) -> None:
    layout = _layout(tmp_path, ad.AnnData(np.ones((len(ids), 1))), ids)
    with pytest.raises(ReaderFormatError, match=message) as error:
        read_spots(layout, spot_inset=0, aligned_image=None)
    assert any(str(layout.barcode_positions) in note for note in error.value.__notes__)
    assert any(str(layout.table) in note for note in error.value.__notes__)


def test_decoded_integer_feature_index(tmp_path: Path) -> None:
    layout = _layout(tmp_path, ad.AnnData(np.ones((1, 2))))
    with h5py.File(layout.table, "a") as handle:
        del handle["var/_index"]
        ad.io.write_elem(handle["var"], "_index", np.array([17, 5]))
    with pytest.warns(ad.ImplicitModificationWarning, match=r"str"):
        table, _, _, _ = read_spots(layout, spot_inset=0, aligned_image=None)
    assert table.var_names.tolist() == ["17", "5"]


def test_palette_redirection(tmp_path: Path) -> None:
    table = ad.AnnData(np.ones((1, 1)))
    table.obs["cell type"] = pd.Categorical(["B"], categories=["B", "T"])
    table.obs["cell_type"] = pd.Categorical(["a"], categories=["a", "b"])
    table.uns["cell type_colors"] = ["red", "blue"]
    layout = _layout(tmp_path, table)
    with (
        pytest.warns(UserWarning, match=r"cell type"),
        pytest.raises(ReaderFormatError, match="cell_type_colors") as caught,
    ):
        read_spots(layout, spot_inset=0, aligned_image=None)
    assert any(str(layout.table) in note for note in caught.value.__notes__)


def test_generated_region_cannot_claim_a_palette(tmp_path: Path) -> None:
    layout = _layout(tmp_path, ad.AnnData(np.ones((1, 1)), uns={"region_colors": ["red"]}))
    with pytest.raises(ReaderFormatError, match=r"region_colors"):
        read_spots(layout, spot_inset=0, aligned_image=None)


@pytest.mark.parametrize("axis", ["obs", "var"])
def test_final_index_namespace(tmp_path: Path, axis: str) -> None:
    table = ad.AnnData(np.ones((1, 1)))
    table.var["feature id"] = ["G"]
    if axis == "obs":
        table.obs.index.name = "spot_id"
    else:
        table.var.index.name = "feature_id"
    layout = _layout(tmp_path, table)
    with (
        pytest.warns(UserWarning, match=r"feature id"),
        pytest.raises(ReaderFormatError, match=f"{axis} index name") as caught,
    ):
        read_spots(layout, spot_inset=0, aligned_image=None)
    assert sum(str(layout.table) in note for note in caught.value.__notes__) == 1


def test_single_observation_dense_expression_and_named_indexes(tmp_path: Path) -> None:
    source = ad.AnnData(np.array([[-1.5, 0]], dtype=np.float32))
    source.var_names = ["007", "other"]
    source.obs.index.name = "barcode"
    source.var.index.name = "feature"
    source.obsm["spatial_source"] = np.array([[2, 1]])
    layout = _layout(tmp_path, source)
    table, squares, _, _ = read_spots(layout, spot_inset=0, aligned_image=None)
    assert table.obs_names.name == "barcode"
    assert table.var_names.name == "feature"
    assert table.var_names.tolist() == ["007", "other"]
    assert isinstance(table.X, sparse.csr_array)
    np.testing.assert_array_equal(table.X.data, np.array([-1.5], dtype=np.float32), strict=True)
    np.testing.assert_array_equal(table.obsm["spatial_source"], [[2, 1]])
    np.testing.assert_array_equal(squares.total_bounds, [0, 0, 1, 1])
