"""Resolve exactly the selected DBiT artifacts and their logical encodings."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.dbit._layout import SpotsLayout, discover_layout

if TYPE_CHECKING:
    from pathlib import Path


def _discover(root: Path, table: str | Path | None = None, positions: str | Path | None = None) -> SpotsLayout:
    layout = discover_layout(
        root,
        elements=None,
        dataset_id=None,
        table_file=table,
        barcode_positions_file=positions,
        image_override=None,
        path_policy="strict",
    )
    assert isinstance(layout, SpotsLayout)
    return layout


def test_exact_names_and_table_ambiguity(tmp_path: Path) -> None:
    for name in ("old_barcode_list.txt", "other_tissue_lowres_image.png", "sample.h5ad.bak"):
        (tmp_path / name).touch()
    with pytest.raises(FileNotFoundError):
        _discover(tmp_path)
    table = tmp_path / "experiment.H5AD"
    table.touch()
    with pytest.raises(FileNotFoundError) as caught:
        _discover(tmp_path)
    assert caught.value.filename == str(tmp_path / "barcode_list.txt")
    positions = tmp_path / "barcode_list.txt"
    positions.touch()
    layout = _discover(tmp_path)
    assert layout.table == table
    assert layout.barcode_positions == positions
    assert layout.image is None
    (tmp_path / "other.h5ad").touch()
    with pytest.raises(ReaderFormatError, match=r"experiment.H5AD"):
        _discover(tmp_path)
    assert _discover(tmp_path, table.name).table == table


def test_overrides_and_identity_use_the_root(tmp_path: Path) -> None:
    root = tmp_path / "two words"
    root.mkdir()
    for name in ("data", "map"):
        (tmp_path / name).touch()
    (root / "sample.h5ad").symlink_to(tmp_path / "data")
    (root / "mapping").touch()
    with pytest.warns(UserWarning, match=r"two_words"), pytest.raises(ReaderFormatError):
        _discover(root, "sample.h5ad", "mapping")
    (root / "sample.h5ad").unlink()
    (root / "data").touch()
    (root / "sample.h5ad").symlink_to("data")
    with pytest.warns(UserWarning, match=r"two_words"):
        layout = _discover(root, "sample.h5ad", tmp_path / "map")
    assert layout.dataset_id == "two_words"
    assert layout.table.resolve() == root / "data"
    assert layout.barcode_positions == tmp_path / "map"
    with pytest.raises(ReaderFormatError, match=r"h5ad"):
        _discover(tmp_path, "data", "map")


@pytest.mark.parametrize("name", ["sample.h5ad", "barcode_list.txt", "tissue_lowres_image.png"])
def test_wrong_kind(tmp_path: Path, name: str) -> None:
    for filename in ("sample.h5ad", "barcode_list.txt", "tissue_lowres_image.png"):
        path = tmp_path / filename
        if filename == name:
            path.mkdir()
        else:
            path.touch()
    with pytest.raises(IsADirectoryError) as caught:
        _discover(tmp_path)
    assert caught.value.filename == str(tmp_path / name)


def test_dangling_optional_image(tmp_path: Path) -> None:
    (tmp_path / "tissue_lowres_image.png").symlink_to("missing.png")
    with pytest.raises(FileNotFoundError) as caught:
        _discover(tmp_path)
    assert caught.value.filename == str(tmp_path / "tissue_lowres_image.png")
