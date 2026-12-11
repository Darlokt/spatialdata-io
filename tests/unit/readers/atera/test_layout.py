"""Selection and artifact containment at the native ROI boundary."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers.atera._layout import discover_layout
from spatialdata_io.readers.atera._options import Products
from tests.integration.readers.atera.image_fixture import write_manifest

if TYPE_CHECKING:
    from pathlib import Path

_TABLE = Products(
    table=True,
    target=None,
    types=None,
    ids=("A",),
    cell_labels=False,
    nucleus_labels=False,
    cell_boundaries=False,
    nucleus_boundaries=False,
    invalid="keep",
    transcripts=False,
    transcript_features=None,
    morphology=None,
    volume=None,
    raster=make_raster_options(),
)


class TestDiscoverLayout:
    @pytest.mark.parametrize("with_he", [False, True])
    def test_explicit_he_fit_requires_image_and_matching_keypoints(self, tmp_path: Path, *, with_he: bool) -> None:
        write_manifest(tmp_path)
        (tmp_path / "sample_if_image.ome.tif").touch()
        (tmp_path / "other_keypoints.csv").touch()
        if with_he:
            (tmp_path / "sample_he_image.ome.tif").touch()
            (tmp_path / "sample_he_imagealignment.csv").touch()
        message = "no matching H&E keypoints" if with_he else "no H&E image"

        with pytest.raises(ReaderFormatError, match=message):
            discover_layout(tmp_path, replace(_TABLE, table=False, aligned_images="similarity"), path_policy="strict")

    def test_only_selected_products_resolve_references_and_spacing(self, tmp_path: Path) -> None:
        path = write_manifest(tmp_path)
        data = json.loads(path.read_text())
        data["images"] = {"morphology_2d_filepath": "../other.tif", "morphology_3d_filepath": 7}
        data["pixel_size"] = False
        data["explorer_files"]["transcripts_zarr_filepath"] = "../outside.zip"
        data["explorer_files"]["cell_feature_zarr_filepath"] = "counts.zip"
        path.write_text(json.dumps(data))
        (tmp_path / "counts.zip").touch()
        layout = discover_layout(tmp_path, _TABLE, path_policy="strict")
        assert layout.counts is not None
        assert layout.counts.csr == tmp_path / "counts.zip"
        assert layout.counts.csc is None
        assert layout.cells is layout.morphology is layout.volume is layout.transcripts is None

    def test_selected_focus_uses_xy_spacing_without_z(self, tmp_path: Path) -> None:
        path = write_manifest(tmp_path)
        data = json.loads(path.read_text())
        data["segmentation_stain"] = "unrecognized"
        data["z_step_size"] = None
        path.write_text(json.dumps(data))
        image = tmp_path / data["images"]["morphology_2d_filepath"]
        image.parent.mkdir()
        image.touch()
        layout = discover_layout(tmp_path, replace(_TABLE, table=False, morphology=0), path_policy="strict")
        assert layout.morphology is not None
        assert layout.morphology.path == image
        assert layout.morphology.pixel_size == 0.25
        assert layout.morphology.z_step is None

    def test_xenium_preview(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            discover_layout(tmp_path, _TABLE, path_policy="strict")
        (tmp_path / "experiment.xenium").touch()
        with pytest.raises(ReaderFormatError, match="Xenium-format"):
            discover_layout(tmp_path, _TABLE, path_policy="strict")

    def test_uncontained_selected_reference(self, tmp_path: Path) -> None:
        path = write_manifest(tmp_path)
        data = json.loads(path.read_text())
        data["explorer_files"]["cell_feature_zarr_filepath"] = "../outside.zip"
        path.write_text(json.dumps(data))
        with pytest.raises(ReaderFormatError, match="lexically outside the dataset root"):
            discover_layout(tmp_path, _TABLE, path_policy="strict")

    def test_symlink_resolution_uses_path_policy(self, tmp_path: Path) -> None:
        root = tmp_path / "roi"
        root.mkdir()
        write_manifest(root)
        outside = tmp_path / "outside.zip"
        outside.touch()
        link = root / "cell_feature_matrix.zarr.zip"
        link.symlink_to(outside)
        with pytest.raises(ReaderFormatError, match="resolving outside the dataset root"):
            discover_layout(root, _TABLE, path_policy="strict")
        layout = discover_layout(root, _TABLE, path_policy="relaxed")
        assert layout.counts is not None
        assert layout.counts.csr == link

    @pytest.mark.parametrize(
        "products",
        [
            _TABLE,
            replace(_TABLE, ids=None, types=("Negative Control Probe",)),
            replace(
                _TABLE,
                ids=None,
                types=("Deprecated Codeword", "Genomic Control", "Negative Control Codeword", "Unassigned Codeword"),
            ),
        ],
        ids=["feature-ids", "one-control-type", "multiple-control-types"],
    )
    def test_csc_reference_for_all_cell_feature_projections(self, tmp_path: Path, products: Products) -> None:
        write_manifest(tmp_path)
        (tmp_path / "cell_feature_matrix.zarr.zip").touch()
        csc = tmp_path / "csc_cell_feature_matrix.zarr.zip"
        csc.touch()

        layout = discover_layout(tmp_path, products, path_policy="strict")

        assert layout.counts is not None
        assert layout.counts.csc == csc

    @pytest.mark.parametrize(
        "products",
        [
            replace(_TABLE, ids=None),
            replace(_TABLE, ids=None, types="all"),
            replace(_TABLE, ids=None, types=("Gene Expression",)),
            replace(_TABLE, ids=None, types=("Gene Expression", "Negative Control Probe")),
            replace(_TABLE, ids=None, types=("Negative Control Probe", "unknown")),
            replace(_TABLE, ids=None, types=("Negative Control Probe",), table_cell_ids=(1,)),
            replace(_TABLE, ids=None, types=("Negative Control Probe",), table_bbox=(0, 0, 1, 1)),
            replace(_TABLE, table_cell_ids=(1,)),
        ],
        ids=["default", "all", "genes", "mixed", "unknown", "cell-ids", "bounding-box", "feature-and-cell-ids"],
    )
    def test_csr_projections_ignore_the_csc_reference(self, tmp_path: Path, products: Products) -> None:
        path = write_manifest(tmp_path)
        (tmp_path / "cell_feature_matrix.zarr.zip").touch()
        (tmp_path / "cells.zarr.zip").touch()
        data = json.loads(path.read_text())
        data["explorer_files"]["cell_feature_viz_zarr_filepath"] = 42
        path.write_text(json.dumps(data))

        layout = discover_layout(tmp_path, products, path_policy="strict")

        assert layout.counts is not None
        assert layout.counts.csc is None
