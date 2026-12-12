"""ISS filename, selection and file identity rules."""

from __future__ import annotations

import errno
from typing import TYPE_CHECKING

import pytest

from spatialdata_io.experimental.iss._layout import SegmentedField, discover_layout
from spatialdata_io.readers._utils.errors import ReaderFormatError

if TYPE_CHECKING:
    from pathlib import Path


def test_distinct_artifacts_and_caller_spellings(tmp_path: Path) -> None:
    root = tmp_path / "field"
    root.mkdir()
    image = tmp_path / "image.BTF"
    labels = root / "labels.TIFF"
    table = root / "CELLS.H5AD"
    for path in (image, labels, table):
        path.touch()
    layout = discover_layout(
        root,
        elements=frozenset(("cell_labels", "table", "fullres_image")),
        fullres_image_file=image,
        cell_labels_file=labels.name,
        table_file=table.name,
        path_policy="strict",
    )
    assert isinstance(layout, SegmentedField)
    assert (layout.labels, layout.image, layout.table) == (labels, image, table)
    labels.unlink()
    labels.hardlink_to(image)
    with pytest.raises(ReaderFormatError, match="same file"):
        discover_layout(
            root,
            elements=frozenset(("cell_labels", "fullres_image")),
            fullres_image_file=image,
            cell_labels_file=labels.name,
            table_file=None,
            path_policy="strict",
        )


@pytest.mark.parametrize(("error", "code"), [(FileNotFoundError, errno.ENOENT), (IsADirectoryError, errno.EISDIR)])
def test_required_mask(tmp_path: Path, error: type[OSError], code: int) -> None:
    expected = tmp_path / "label.ome.tif"
    if error is IsADirectoryError:
        expected.mkdir()
    with pytest.raises(error) as caught:
        discover_layout(
            tmp_path,
            elements=frozenset(("cell_labels",)),
            fullres_image_file=None,
            cell_labels_file=None,
            table_file=None,
            path_policy="strict",
        )
    assert caught.value.errno == code
    assert str(caught.value.filename) == str(expected)
