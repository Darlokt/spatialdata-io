"""Steinbock acquisition discovery, path policies and product keys."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import tifffile

from spatialdata_io import steinbock
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.steinbock._layout import discover_layout
from tests._assertions import json_object

if TYPE_CHECKING:
    from pathlib import Path


def test_exact_pairs_and_order(tmp_path: Path) -> None:
    ome = tmp_path / "ome"
    masks = tmp_path / "masks"
    ome.mkdir()
    masks.mkdir()
    for name in ("a", "a_pixels", "a.s", "_", "a b"):
        (ome / f"{name}.ome.tiff").touch()
        (masks / f"{name}.tiff").touch()
    for name in (".tiff", ".hidden.tiff", "stray.tif", "backup.tiff.bak"):
        (masks / name).touch()
    (ome / ".foo.ome.tiff").touch()
    with pytest.warns(UserWarning, match=r"a b"):
        layout = discover_layout(
            tmp_path,
            elements=("fullres_image", "cell_labels"),
            mask_directory=None,
            table_file=None,
            path_policy="strict",
        )
    assert [a.name for a in layout.acquisitions] == ["_.tiff", "a b.tiff", "a.s.tiff", "a.tiff", "a_pixels.tiff"]
    assert [a.key("cell_labels") for a in layout.acquisitions] == [
        "cell_labels__",
        "cell_labels_a_b",
        "cell_labels_a.s",
        "cell_labels_a",
        "cell_labels_a_pixels",
    ]
    (masks / "a.tiff").rename(masks / "A.tiff")
    with pytest.raises(ReaderFormatError, match=r"a.tiff.*A.tiff"):
        steinbock(tmp_path, elements=["cell_labels", "fullres_image"])


def test_discovery_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="both mask_directory and table_file"):
        steinbock(tmp_path / "absent", elements="all", table_file="cells.h5ad")
    with pytest.raises(ReaderFormatError, match="no available elements"):
        steinbock(tmp_path, elements="all")

    with pytest.raises(FileNotFoundError) as caught:
        steinbock(tmp_path)
    assert caught.value.filename == str(tmp_path / "ome")
    masks = tmp_path / "masks"
    masks.touch()
    with pytest.raises(NotADirectoryError):
        steinbock(tmp_path, elements=["cell_labels"])
    masks.unlink()
    masks.mkdir()
    with pytest.raises(ReaderFormatError, match=r"no matching"):
        steinbock(tmp_path, elements=["cell_labels"])
    (masks / "a.tiff").mkdir()
    with pytest.raises(IsADirectoryError):
        steinbock(tmp_path, elements=["cell_labels"])
    (masks / "a.tiff").rmdir()
    (masks / "a.tiff").touch()
    (masks / "A.tiff").touch()
    with pytest.raises(ReaderFormatError, match=r"colliding"):
        steinbock(tmp_path, elements=["cell_labels"])


def test_staged_ancestor_and_absolute_directory(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    staged = tmp_path / "files"
    masks = staged / "masks"
    masks.mkdir(parents=True)
    (root / "staged").symlink_to(staged, target_is_directory=True)
    alias = tmp_path / "alias"
    alias.symlink_to(masks, target_is_directory=True)
    values = np.arange(12, dtype=np.uint16).reshape(3, 4)
    tifffile.imwrite(masks / "a.tiff", values)
    labels = steinbock(root, elements=["cell_labels"], mask_directory=alias).labels["cell_labels"]
    np.testing.assert_array_equal(labels.data.compute(), values)
    content = tmp_path / "blob"
    (masks / "a.tiff").rename(content)
    (masks / "a.tiff").symlink_to(content)
    for directory in (alias, "staged/masks"):
        with pytest.raises(ReaderFormatError):
            steinbock(root, elements=["cell_labels"], mask_directory=directory)
        result = steinbock(root, elements=["cell_labels"], mask_directory=directory, path_policy="relaxed")
        np.testing.assert_array_equal(result.labels["cell_labels"].data.compute(), values)
        assert json_object(result.attrs, "spatialdata_io", "elements", "cell_labels")["acquisition_id"] == "a.tiff"
    with pytest.raises(ReaderFormatError):
        steinbock(root, elements=["cell_labels"], mask_directory="../files/masks", path_policy="relaxed")

    local = root / "local"
    local.mkdir()
    content.rename(root / "payload")
    (local / "a.tiff").symlink_to(root / "payload")
    labels = steinbock(root, elements=["cell_labels"], mask_directory="local").labels["cell_labels"]
    np.testing.assert_array_equal(labels.data.compute(), values)
    with pytest.raises(ReaderFormatError, match="outside"):
        steinbock(root, elements=["cell_labels"], mask_directory=local)
