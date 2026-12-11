"""Public Atera products, native ownership, linkage and persistence."""

from __future__ import annotations

import json
from contextlib import nullcontext
from typing import TYPE_CHECKING, Literal
from zipfile import ZipFile

import numpy as np
import pytest
import tifffile
from dask.callbacks import Callback
from scipy.sparse import csr_array, csr_matrix
from spatialdata import read_zarr
from spatialdata.models import get_table_keys
from spatialdata.transformations import BaseTransformation, get_transformation
from xarray import DataArray, DataTree

from spatialdata_io import atera
from spatialdata_io.readers._utils.errors import ReaderFormatError
from tests.integration.readers.atera.cells_fixture import write_cells
from tests.integration.readers.atera.image_fixture import write_images, write_manifest
from tests.integration.readers.atera.matrix_fixture import (
    BARCODES,
    CELL_IDS,
    CENTROIDS,
    COUNTS,
    DESCRIPTORS,
    write_matrices,
)
from tests.integration.readers.atera.transcripts_fixture import write_transcripts

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


class TestAtera:
    @pytest.mark.parametrize("registration", ["matrix", "paired", "keypoints", "none"])
    def test_post_run_images_use_the_finest_morphology_spacing(self, tmp_path: Path, *, registration: str) -> None:
        write_manifest(tmp_path)
        write_images(tmp_path)
        he = np.arange(3 * 16 * 16, dtype=np.uint16).reshape(3, 16, 16)
        tifffile.imwrite(
            tmp_path / "sample_he_image.ome.tif",
            he,
            photometric="rgb",
            planarconfig="separate",
            tile=(16, 16),
            metadata={"axes": "SYX"},
        )
        tifffile.imwrite(
            tmp_path / "sample_if_image.ome.tif",
            he[0],
            photometric="minisblack",
            tile=(16, 16),
            metadata={"axes": "YX"},
        )
        if registration in ("matrix", "paired"):
            (tmp_path / "sample_he_imagealignment.csv").write_text("-2,0,8\n0,2,4\n0,0,1\n")
            (tmp_path / "sample_keypoints.csv").write_text("malformed optional landmarks\n")
        keypoints = "fixedX,fixedY,alignmentX,alignmentY\n8,4,0,0\n6,4,1,0\n8,6,0,1\n6,6,1,1\n"
        if registration == "paired":
            (tmp_path / "sample_he_image_keypoints.csv").write_text(keypoints)
        if registration == "keypoints":
            (tmp_path / "sample_keypoints.csv").write_text(keypoints)
            (tmp_path / "sample_if_image_keypoints.csv").write_text(keypoints)
        (tmp_path / "other_keypoints.csv").write_text("ignored\n")
        tasks = []
        warning = (
            pytest.warns(UserWarning, match=r"could not check H&E alignment using 'sample_keypoints\.csv'")
            if registration == "matrix"
            else nullcontext()
        )
        with warning, Callback(pretask=lambda *args: tasks.append(args)):
            data = atera(tmp_path, include_cell_labels=False, morphology_level=1, include_aligned_images=True)
        assert not tasks
        assert set(data.images) == {"he_image", "if_image", "morphology"}
        image = data.images["he_image"]
        assert isinstance(image, DataArray)
        assert image.c.to_numpy().tolist() == ["r", "g", "b"]
        np.testing.assert_array_equal(image.to_numpy(), he)
        transforms = get_transformation(image, get_all=True)
        assert isinstance(transforms, dict)
        if registration == "none":
            assert set(transforms) == {"he_image_pixels"}
        else:
            np.testing.assert_allclose(
                transforms["global"].to_affine_matrix(("x", "y"), ("x", "y")),
                [[-0.5, 0, 2], [0, 0.5, 1], [0, 0, 1]],
                atol=1e-14,
            )
        if_transforms = get_transformation(data.images["if_image"], get_all=True)
        assert isinstance(if_transforms, dict)
        assert set(if_transforms) == ({"global"} if registration == "keypoints" else {"if_image_pixels"})

    def test_ambiguous_aligned_images_are_rejected(self, tmp_path: Path) -> None:
        write_manifest(tmp_path)
        for sample in ("one", "two"):
            (tmp_path / f"{sample}_he_image.ome.tif").touch()
        with pytest.raises(ReaderFormatError, match="at most one"):
            atera(tmp_path, include_aligned_images=True, include_cell_labels=False, morphology_level=None)

    @pytest.mark.parametrize("mode", ["auto", "affine", "similarity"])
    def test_he_fit_model(self, tmp_path: Path, mode: Literal["auto", "affine", "similarity"]) -> None:
        write_manifest(tmp_path)
        tifffile.imwrite(tmp_path / "sample_he_image.ome.tif", np.zeros((16, 16), dtype=np.uint8))
        (tmp_path / "sample_he_image_keypoints.csv").write_text(
            "fixedX,fixedY,alignmentX,alignmentY\n10,20,0,0\n14,20,2,0\n10,28,0,2\n14,28,2,2\n"
        )
        if mode != "auto":
            (tmp_path / "sample_he_imagealignment.csv").mkdir()
        tasks: list[object] = []

        with Callback(pretask=lambda *args: tasks.append(args)):
            data = atera(
                tmp_path,
                include_cell_labels=False,
                morphology_level=None,
                include_aligned_images=True,
                he_alignment=mode,
            )

        assert not tasks
        transform = get_transformation(data.images["he_image"], to_coordinate_system="global")
        assert isinstance(transform, BaseTransformation)
        expected = [[3, 0, 9], [0, 3, 21], [0, 0, 1]] if mode == "similarity" else [[2, 0, 10], [0, 4, 20], [0, 0, 1]]
        np.testing.assert_allclose(
            transform.to_affine_matrix(("x", "y"), ("x", "y")), np.diag([0.25, 0.25, 1]) @ expected, atol=1e-14
        )

    @pytest.mark.parametrize("bbox", [False, True])
    def test_count_row_selection_preserves_source_order_and_mask_ordinals(self, tmp_path: Path, *, bbox: bool) -> None:
        write_manifest(tmp_path)
        write_matrices(tmp_path)
        write_cells(tmp_path / "cells.zarr.zip")
        result = atera(
            tmp_path,
            include_table=True,
            morphology_level=None,
            feature_ids=["ENSG_B", "ENSG_A"],
            table_cell_ids=None if bbox else [CELL_IDS[1], CELL_IDS[0]],
            table_bbox=(0, 0, 2.5, 0.9) if bbox else None,
        )
        store = tmp_path / "selection.zarr"
        result.write(store)
        reopened = read_zarr(store)
        table = reopened.tables["table"]
        assert table.obs_names.tolist() == list(BARCODES[:2])
        assert table.var_names.tolist() == ["ENSG_A", "ENSG_B"]
        assert table.obs["label_id"].tolist() == [3, 1]
        assert isinstance(table.X, csr_array | csr_matrix)
        np.testing.assert_array_equal(table.X.toarray(), np.array(COUNTS)[:2, [0, 2]])
        np.testing.assert_array_equal(table.obsm["X_pca"], [[1, 2], [3, 4]])
        assert {k: json.loads(v) for k, v in table.uns["atera"].items()} == DESCRIPTORS

    def test_box_without_cells_returns_empty_unlinked_counts(self, tmp_path: Path) -> None:
        write_manifest(tmp_path)
        write_matrices(tmp_path)
        write_cells(tmp_path / "cells.zarr.zip")
        data = atera(
            tmp_path,
            include_table=True,
            include_cell_labels=False,
            morphology_level=None,
            table_target=None,
            table_bbox=(99, 99, 100, 100),
        )
        assert data.tables["table"].shape == (0, 2)

    def test_gridded_boundary_window_links_original_cell_id(self, tmp_path: Path) -> None:
        write_manifest(tmp_path)
        write_matrices(tmp_path)
        full = "gridded_polygon_sets/1/1/1,0"
        unrelated = "gridded_polygon_sets/1/1/0,0"
        write_cells(
            tmp_path / "cells.zarr.zip",
            overrides={
                f"{full}/cell_index": np.array([2, 0], np.uint32),
                f"{full}/num_vertices": np.array([3, 4], np.int32),
                f"{full}/relative_vertices": np.array([0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 255, 255, 0, 255], np.uint8),
                f"{unrelated}/cell_index": np.array([1], np.uint32),
            },
        )
        data = atera(
            tmp_path,
            include_table=True,
            table_target="cell_boundaries",
            include_cell_boundaries=True,
            include_cell_labels=False,
            morphology_level=None,
            cell_boundary_level=1,
            cell_boundary_bbox=(0, 0, 0.3, 0.3),
        )
        shapes = data.shapes["cell_boundaries"]
        assert shapes.index.tolist() == [CELL_IDS[1]]
        assert shapes["label_id"].tolist() == [1]
        assert shapes["segmentation_method"].tolist() == ["Boundary stain"]
        np.testing.assert_array_equal(shapes.total_bounds, [0.1875, 0.1875, 0.8125, 0.8125])
        transform = get_transformation(shapes, "global")
        assert isinstance(transform, BaseTransformation)
        np.testing.assert_array_equal(transform.to_affine_matrix(("x", "y"), ("x", "y"))[:2, 2], [0.125, 0.125])
        assert data.tables["table"].obs_names.tolist() == [BARCODES[1]]

    @pytest.mark.parametrize("stained", [True, False])
    def test_default_products_and_provenance(self, tmp_path: Path, *, stained: bool) -> None:
        path = write_manifest(tmp_path, stained=stained)
        data = json.loads(path.read_text())
        data["major_version"] = 37
        data["minor_version"] = 10
        data["analysis_sw_version"] = "atera-example"
        path.write_text(json.dumps(data))
        write_images(tmp_path, stained=stained)
        write_cells(tmp_path / "cells.zarr.zip")
        tasks: list[object] = []
        with Callback(pretask=lambda *args: tasks.append(args)):
            result = atera(tmp_path)
        assert not tasks
        assert set(result.images) == {"morphology"}
        assert set(result.labels) == {"cell_labels"}
        assert not result.tables
        assert not result.points
        assert result.attrs["spatialdata_io_format_version"] == "37.10"
        assert result.attrs["atera_analysis_sw_version"] == "atera-example"

    def test_complete_native_bundle_round_trip(self, tmp_path: Path) -> None:
        write_manifest(tmp_path)
        write_images(tmp_path)
        write_cells(tmp_path / "cells.zarr.zip")
        write_matrices(tmp_path)
        write_transcripts(tmp_path / "transcripts.zarr.zip")
        result = atera(
            tmp_path,
            include_table=True,
            feature_types="all",
            include_transcripts=True,
            include_cell_boundaries=True,
            include_nucleus_boundaries=True,
            include_nucleus_labels=True,
            morphology_3d_level=1,
        )
        table = result.tables["table"]
        assert isinstance(table.X, csr_array)
        assert table.obs["label_id"].tolist() == [3, 1, 2]
        assert table.obs_names.tolist() == list(BARCODES)
        assert get_table_keys(table) == ("cell_labels", "region", "label_id")
        assert set(result.images) == {"morphology", "morphology_3d"}
        result.write(tmp_path / "out.zarr")
        restored = read_zarr(tmp_path / "out.zarr")
        saved = restored.tables["table"].X
        assert isinstance(saved, (csr_array, csr_matrix))
        np.testing.assert_array_equal(saved.toarray(), COUNTS)
        assert restored.tables["table"].obs["cell_id"].tolist() == list(CELL_IDS)
        assert restored.points["transcripts"].compute()["cell_id"].iloc[4] == 2**53 + 1
        mask = restored.labels["cell_labels"]
        assert isinstance(mask, DataArray)
        assert mask.data[5, 6].compute() == 2

    def test_generated_pyramids_start_at_the_two_selected_native_levels(self, tmp_path: Path) -> None:
        write_manifest(tmp_path)
        write_images(tmp_path, even_grid=True)
        write_cells(tmp_path / "cells.zarr.zip")
        tasks: list[object] = []
        with Callback(pretask=lambda *args: tasks.append(args)):
            data = atera(tmp_path, morphology_level=1, morphology_3d_level=1, scale_factors=(2,))
        assert not tasks
        assert data.images["morphology"]["scale0"]["image"].data.chunks == ((1, 1, 1, 1), (16,), (32,))
        assert data.images["morphology_3d"]["scale0"]["image"].data.chunks == ((1,), (4,), (16,), (32,))
        data.write(tmp_path / "out.zarr")
        for result in (data, read_zarr(tmp_path / "out.zarr")):
            focus = result.images["morphology"]
            volume = result.images["morphology_3d"]
            labels = result.labels["cell_labels"]
            assert isinstance(focus, DataTree)
            assert isinstance(volume, DataTree)
            assert isinstance(labels, DataTree)
            assert list(focus.children) == list(volume.children) == list(labels.children) == ["scale0", "scale1"]
            assert focus["scale0"]["image"].shape == (4, 16, 32)
            assert volume["scale0"]["image"].shape == (1, 4, 16, 32)
            np.testing.assert_array_equal(focus["scale0"]["image"].data[:, 1, 1].compute(), [100, 101, 102, 103])
            np.testing.assert_array_equal(volume["scale0"]["image"].data[0, :, 1, 1].compute(), [30, 32, 34, 36])
            assert focus["scale1"]["image"].shape == (4, 8, 16)
            assert volume["scale1"]["image"].shape == (1, 2, 8, 16)
            assert focus["scale1"]["image"].dtype == volume["scale1"]["image"].dtype == np.uint16
            assert labels["scale1"]["image"].shape == (4, 5)
            assert labels["scale1"]["image"].dtype == np.uint32
            np.testing.assert_array_equal(focus["scale1"]["image"].data[:, 1, 1].compute(), [100, 101, 102, 103])
            np.testing.assert_array_equal(volume["scale1"]["image"].data[0, :, 1, 1].compute(), [31, 35])
            for element, frame, axes, spacing in (
                (focus, "global", ("x", "y"), (1.0, 1.0)),
                (volume, "morphology_3d_um", ("x", "y", "z"), (1.0, 1.0, 6.0)),
                (labels, "global", ("x", "y"), (0.5, 0.5)),
            ):
                transform = get_transformation(element["scale1"]["image"], to_coordinate_system=frame)
                assert isinstance(transform, BaseTransformation)
                np.testing.assert_array_equal(transform.to_affine_matrix(axes, axes), np.diag((*spacing, 1.0)))

    def test_auto_pyramids_use_shared_output_chunks(self, tmp_path: Path) -> None:
        write_manifest(tmp_path)
        write_images(tmp_path, even_grid=True)
        write_cells(tmp_path / "cells.zarr.zip")

        data = atera(tmp_path, morphology_level=1, morphology_3d_level=1, scale_factors="auto", chunks=(1, 2, 6, 8))

        focus = data.images["morphology"]
        volume = data.images["morphology_3d"]
        mask = data.labels["cell_labels"]
        assert isinstance(focus, DataTree)
        assert isinstance(volume, DataTree)
        assert isinstance(mask, DataArray)
        assert [node["image"].shape for node in focus.children.values()] == [(4, 16, 32), (4, 8, 16), (4, 8, 8)]
        assert [node["image"].shape for node in volume.children.values()] == [
            (1, 4, 16, 32),
            (1, 2, 8, 16),
            (1, 2, 8, 8),
        ]
        for image in (focus, volume):
            assert all(node["image"].data.chunksize[-2:] == (6, 8) for node in image.children.values())
        assert volume["scale0"]["image"].data.chunksize == (1, 2, 6, 8)
        assert mask.data.chunksize == (6, 8)

    def test_drop_filters_only_the_targeted_rows(self, tmp_path: Path) -> None:
        write_manifest(tmp_path)
        write_matrices(tmp_path)
        write_cells(tmp_path / "cells.zarr.zip", invalid_cell=True)
        for target in ("cell_boundaries", "cell_labels", None):
            data = atera(
                tmp_path,
                morphology_level=None,
                include_table=True,
                table_target=target,
                include_cell_boundaries=True,
                invalid_geometries="drop",
            )
            table = data.tables["table"]
            assert len(data.shapes["cell_boundaries"]) == 2
            assert table.obs_names.tolist() == (list(BARCODES[1:]) if target == "cell_boundaries" else list(BARCODES))
            assert ("spatialdata_attrs" in table.uns) == (target is not None)

    def test_absent_source_cell_outline_filters_only_boundary_linked_rows(self, tmp_path: Path) -> None:
        write_manifest(tmp_path)
        write_matrices(tmp_path)
        write_cells(
            tmp_path / "cells.zarr.zip", overrides={"polygon_sets/1/num_vertices": np.array([5, 0, 5], np.int32)}
        )
        for target in ("cell_boundaries", "cell_labels"):
            data = atera(
                tmp_path,
                morphology_level=None,
                include_table=True,
                table_target=target,
                include_cell_boundaries=True,
            )
            assert data.shapes["cell_boundaries"]["label_id"].tolist() == [1, 3]
            expected = [BARCODES[0], BARCODES[1]] if target == "cell_boundaries" else list(BARCODES)
            assert data.tables["table"].obs_names.tolist() == expected
            if target == "cell_labels":
                assert data.tables["table"].obs["label_id"].tolist() == [3, 1, 2]

    def test_point_archive_is_independent_of_image_calibration(self, tmp_path: Path) -> None:
        path = write_manifest(tmp_path)
        data = json.loads(path.read_text())
        del data["pixel_size"], data["z_step_size"], data["analysis_sw_version"]
        data["chemistry_version"] = "Atera"
        path.write_text(json.dumps(data))
        write_transcripts(tmp_path / "transcripts.zarr.zip")
        result = atera(tmp_path, include_cell_labels=False, morphology_level=None, include_transcripts=True)
        assert len(result.points["transcripts"].compute()) == 7
        assert "atera_analysis_sw_version" not in result.attrs

    def test_unlinked_projected_table_without_cells_or_images(self, tmp_path: Path) -> None:
        write_manifest(tmp_path)
        write_matrices(tmp_path)
        data = atera(
            tmp_path,
            morphology_level=None,
            include_cell_labels=False,
            include_table=True,
            table_target=None,
            feature_ids=["ENSG_B", "ENSG_A"],
        )
        table = data.tables["table"]
        assert table.var_names.tolist() == ["ENSG_A", "ENSG_B"]
        assert isinstance(table.X, csr_array)
        np.testing.assert_array_equal(table.X.toarray(), [[11, 0], [0, 13], [17, 19]])
        assert not data.labels
        assert not data.images

    @pytest.mark.parametrize("with_csc", [False, True])
    def test_control_type_projection(self, tmp_path: Path, mocker: MockerFixture, *, with_csc: bool) -> None:
        write_manifest(tmp_path)
        csr, csc = write_matrices(tmp_path, include_csc=with_csc)
        write_cells(tmp_path / "cells.zarr.zip")
        reads = mocker.spy(ZipFile, "open")

        data = atera(
            tmp_path,
            morphology_level=None,
            include_table=True,
            feature_types=["Unassigned Codeword", "Negative Control Probe"],
        )

        count_archives = {
            call.args[0].filename
            for call in reads.call_args_list
            if call.args[1].startswith(("X/data/", "X/indices/")) and call.args[1].rsplit("/", 1)[-1].isdigit()
        }
        assert count_archives == {str(csc if csc is not None else csr)}
        table = data.tables["table"]
        assert table.var_names.tolist() == ["CONTROL_A", "UNASSIGNED_A"]
        assert table.var["feature_type"].tolist() == ["Negative Control Probe", "Unassigned Codeword"]
        assert table.obs_names.tolist() == list(BARCODES)
        assert table.obs["label_id"].tolist() == [3, 1, 2]
        assert get_table_keys(table) == ("cell_labels", "region", "label_id")
        np.testing.assert_array_equal(table.obsm["spatial"], CENTROIDS)
        assert isinstance(table.X, csr_array)
        assert table.X.has_canonical_format
        assert table.X.dtype == np.int32
        np.testing.assert_array_equal(table.X.toarray(), [[3, 1], [5, 0], [0, 7]])
