"""Selection and artifact containment at the native ROI boundary."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.atera._layout import GriddedCellSelection, TableQuery, discover_layout
from tests.integration.readers.atera._fixtures import write_manifest

if TYPE_CHECKING:
    from pathlib import Path

    from spatialdata_io.readers.atera._layout import TableTarget


class TestDiscoverLayout:
    @pytest.mark.parametrize("with_he", [False, True])
    def test_explicit_he_fit_requires_image_and_matching_keypoints(self, tmp_path: Path, *, with_he: bool) -> None:
        write_manifest(tmp_path)
        (tmp_path / "sample_if_image.ome.tif").touch()
        (tmp_path / "other_keypoints.csv").touch()
        if with_he:
            (tmp_path / "sample_he_image.ome.tif").touch()
            (tmp_path / "sample_he_imagealignment.csv").touch()
        message = "no matching H&E keypoints" if with_he else "exactly one"

        with pytest.raises(ReaderFormatError, match=message) as caught:
            discover_layout(tmp_path, frozenset({"he_image"}), he_alignment="similarity", path_policy="strict")
        assert sum("1.2" in note for note in caught.value.__notes__) == 1

    def test_only_selected_products_resolve_references_and_spacing(self, tmp_path: Path) -> None:
        path = write_manifest(tmp_path)
        data = json.loads(path.read_text())
        data["images"] = {"morphology_2d_filepath": "../other.tif", "morphology_3d_filepath": 7}
        data["pixel_size"] = False
        data["explorer_files"]["transcripts_zarr_filepath"] = "../outside.zip"
        data["explorer_files"]["cell_feature_zarr_filepath"] = "counts.zip"
        path.write_text(json.dumps(data))
        (tmp_path / "counts.zip").touch()
        layout = discover_layout(
            tmp_path, frozenset({"table"}), table=TableQuery(None, feature_ids=("ENSG_A",)), path_policy="strict"
        )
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
        layout = discover_layout(tmp_path, frozenset({"morphology_focus"}), path_policy="strict")
        assert layout.morphology is not None
        assert layout.morphology.path == image
        assert layout.morphology.pixel_size == 0.25

    def test_xenium_preview(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            discover_layout(
                tmp_path, frozenset({"table"}), table=TableQuery(None, feature_ids=("ENSG_A",)), path_policy="strict"
            )
        (tmp_path / "experiment.xenium").touch()
        with pytest.raises(ReaderFormatError, match="Xenium-format"):
            discover_layout(
                tmp_path, frozenset({"table"}), table=TableQuery(None, feature_ids=("ENSG_A",)), path_policy="strict"
            )

    def test_uncontained_selected_reference(self, tmp_path: Path) -> None:
        path = write_manifest(tmp_path)
        data = json.loads(path.read_text())
        data["explorer_files"]["cell_feature_zarr_filepath"] = "../outside.zip"
        path.write_text(json.dumps(data))
        with pytest.raises(ReaderFormatError, match="lexically outside the dataset root"):
            discover_layout(
                tmp_path, frozenset({"table"}), table=TableQuery(None, feature_ids=("ENSG_A",)), path_policy="strict"
            )

    def test_symlink_resolution_uses_path_policy(self, tmp_path: Path) -> None:
        root = tmp_path / "roi"
        root.mkdir()
        write_manifest(root)
        outside = tmp_path / "outside.zip"
        outside.touch()
        link = root / "cell_feature_matrix.zarr.zip"
        link.symlink_to(outside)
        with pytest.raises(ReaderFormatError, match="resolving outside the dataset root"):
            discover_layout(
                root, frozenset({"table"}), table=TableQuery(None, feature_ids=("ENSG_A",)), path_policy="strict"
            )
        layout = discover_layout(
            root, frozenset({"table"}), table=TableQuery(None, feature_ids=("ENSG_A",)), path_policy="relaxed"
        )
        assert layout.counts is not None
        assert layout.counts.csr == link

    @pytest.mark.parametrize(
        "query",
        [
            TableQuery(None, feature_ids=("ENSG_A",)),
            TableQuery(None, feature_types=("Negative Control Probe",)),
            TableQuery(
                None,
                feature_types=(
                    "Deprecated Codeword",
                    "Genomic Control",
                    "Negative Control Codeword",
                    "Unassigned Codeword",
                ),
            ),
        ],
        ids=["feature-ids", "one-control-type", "multiple-control-types"],
    )
    def test_csc_reference_for_all_cell_feature_projections(self, tmp_path: Path, query: TableQuery) -> None:
        write_manifest(tmp_path)
        (tmp_path / "cell_feature_matrix.zarr.zip").touch()
        csc = tmp_path / "csc_cell_feature_matrix.zarr.zip"
        csc.touch()

        layout = discover_layout(tmp_path, frozenset({"table"}), table=query, path_policy="strict")

        assert layout.counts is not None
        assert layout.counts.csc == csc

    @pytest.mark.parametrize(
        "query",
        [
            TableQuery(None),
            TableQuery(None, feature_types="all"),
            TableQuery(None, feature_types=("Gene Expression",)),
            TableQuery(None, feature_types=("Gene Expression", "Negative Control Probe")),
            TableQuery(None, feature_types=("Negative Control Probe", "unknown")),
            TableQuery(None, feature_types=("Negative Control Probe",), cell_ids=(1,)),
            TableQuery(None, feature_types=("Negative Control Probe",), bbox=(0, 0, 1, 1)),
            TableQuery(None, feature_ids=("ENSG_A",), cell_ids=(1,)),
        ],
        ids=["default", "all", "genes", "mixed", "unknown", "cell-ids", "bounding-box", "feature-and-cell-ids"],
    )
    def test_csr_projections_ignore_the_csc_reference(self, tmp_path: Path, query: TableQuery) -> None:
        path = write_manifest(tmp_path)
        (tmp_path / "cell_feature_matrix.zarr.zip").touch()
        (tmp_path / "cells.zarr.zip").touch()
        data = json.loads(path.read_text())
        data["explorer_files"]["cell_feature_viz_zarr_filepath"] = 42
        path.write_text(json.dumps(data))

        layout = discover_layout(tmp_path, frozenset({"table"}), table=query, path_policy="strict")

        assert layout.counts is not None
        assert layout.counts.csc is None

    def test_competing_landmarks(self, tmp_path: Path) -> None:
        write_manifest(tmp_path)
        for file in ("sample_he_image.ome.tif", "sample_keypoints.csv", "sample_he_image_keypoints.csv"):
            (tmp_path / file).touch()
        with pytest.raises(ReaderFormatError, match=r"sample_he_image_keypoints.csv.*sample_keypoints.csv"):
            discover_layout(tmp_path, frozenset({"he_image"}))

    @pytest.mark.parametrize("target", ["cell_boundaries", "cell_labels", None])
    def test_boundary_window_only_restricts_boundary_linked_counts(
        self, tmp_path: Path, target: TableTarget | None
    ) -> None:
        write_manifest(tmp_path)
        for file in ("cell_feature_matrix.zarr.zip", "cells.zarr.zip", "csc_cell_feature_matrix.zarr.zip"):
            (tmp_path / file).touch()
        selection = TableQuery(target, feature_ids=("ENSG_A",))
        layout = discover_layout(
            tmp_path,
            frozenset({"cell_labels", "cell_boundaries", "table"}),
            table=selection,
            grid=GriddedCellSelection(0, (0, 0, 1, 1)),
        )
        assert layout.counts is not None
        assert (layout.counts.csc is None) == (target == "cell_boundaries")
