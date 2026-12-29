"""Pair logical stain names and exported registration CSVs before image decoding."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from spatialdata_io.readers._explorer.alignment import AlignmentKeypoints, AlignmentPair
from spatialdata_io.readers._explorer.discovery import discover_stains
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile, DatasetRoot

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.atera, pytest.mark.xenium]


def test_staged_stain_and_export_names(tmp_path: Path) -> None:
    root = DatasetRoot.open(tmp_path, path_policy="strict")
    payload = tmp_path / "payload"
    payload.touch()
    (tmp_path / "s_he_image.ome.tif").symlink_to(payload)
    matrix = ArtifactFile(tmp_path / "s_he_image_imagealignment.csv")
    matrix.touch()
    points = ArtifactFile(tmp_path / "s_he_image_keypoints.csv")
    points.touch()
    (tmp_path / "s_if_image.ome.tif").touch()
    (tmp_path / "other_if_image_keypoints.csv").touch()

    he, stain = discover_stains(root, None, "auto")
    assert he.file == payload
    assert he.alignment == AlignmentPair(matrix, points)
    assert stain.alignment is None
    matrix.unlink()
    matrix.mkdir()
    (explicit,) = discover_stains(root, frozenset({"he_image"}), "affine")
    assert explicit.alignment == AlignmentKeypoints(points, model="affine")


@pytest.mark.parametrize("kind", ["he", "if"])
def test_competing_matrices_even_for_one_target(tmp_path: Path, kind: str) -> None:
    root = DatasetRoot.open(tmp_path, path_policy="strict")
    stem = f"sample_{kind}_image"
    (tmp_path / f"{stem}.ome.tif").touch()
    compact = tmp_path / f"{stem}alignment.csv"
    compact.write_text("1,0,0\n0,1,0\n0,0,1\n")
    exported = tmp_path / f"{stem}_imagealignment.csv"
    exported.symlink_to(compact)
    with pytest.raises(ReaderFormatError, match="alignment matrices") as error:
        discover_stains(root, None, "auto")
    assert compact.name in str(error.value)
    assert exported.name in str(error.value)


def test_if_matrix_skips_landmarks(tmp_path: Path) -> None:
    root = DatasetRoot.open(tmp_path, path_policy="strict")
    (tmp_path / "if_image.ome.tif").touch()
    matrix = tmp_path / "if_image_imagealignment.csv"
    matrix.touch()
    points = tmp_path / "if_image_keypoints.csv"
    points.mkdir()
    (image,) = discover_stains(root, None, "auto")
    assert image.alignment == matrix
    matrix.unlink()
    points.rmdir()
    points.touch()
    (image,) = discover_stains(root, None, "auto")
    assert image.alignment == AlignmentKeypoints(ArtifactFile(points), automatic=True)
