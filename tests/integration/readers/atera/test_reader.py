"""Public Atera products, native ownership, linkage and persistence."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Literal
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
import tifffile
from dask.callbacks import Callback
from scipy.sparse import csr_array, csr_matrix
from spatialdata import SpatialData, bounding_box_query, read_zarr
from spatialdata.models import get_table_keys
from spatialdata.transformations import Affine, BaseTransformation, get_transformation
from xarray import DataArray, DataTree

from spatialdata_io import atera
from spatialdata_io._cli import cli
from spatialdata_io.converters.legacy_anndata import to_legacy_anndata
from spatialdata_io.readers._utils.errors import ReaderFormatError
from tests._assertions import json_object
from tests.integration._coordinates import before_and_after, check_grid, check_mapping, check_pixels
from tests.integration._elements import check_all_products
from tests.integration._guides import run_guide
from tests.integration.readers.atera._fixtures import (
    BARCODES,
    CELL_PAIRS,
    CENTROIDS,
    COUNTS,
    DESCRIPTORS,
    FEATURE_IDS,
    FEATURE_NAMES,
    MATRIX_CELL_IDS,
    rewrite_member,
    write_cells,
    write_images,
    write_manifest,
    write_matrices,
    write_transcripts,
)

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import CliRunner
    from pytest_mock import MockerFixture
    from zarr import Group

    from tests.integration._docstrings import RunDocstring


def _check_stain_registration(data: SpatialData, registration: str) -> None:
    for name in ("he_image", "if_image"):
        stain = data.images[name]
        registered = registration == "keypoints" or (name == "he_image" and registration != "none")
        frame = "global" if registered else f"{name}_pixels"
        assert set(get_transformation(stain, get_all=True)) == {frame}
        if not registered:
            check_grid(stain, frame, first=(0.5, 0.5), spacing=(1, 1))
        elif registration == "keypoints":
            check_grid(stain, frame, first=(1.75, 1.25), spacing=(-0.5, 0.5))
        else:
            # The supplied matrix reflects X and adds half a focus pixel per Y pixel.
            assert isinstance(stain, DataArray)
            check_pixels(stain, frame, [[0, 0], [1, 0], [3, 2]], [[1.8125, 1.25], [1.3125, 1.25], [0.5625, 2.25]])


class TestAtera:
    def test_selected_native_pitch(self, tmp_path: Path) -> None:
        path = write_manifest(tmp_path)
        manifest = json.loads(path.read_text())
        del manifest["pixel_size"]
        path.write_text(json.dumps(manifest))
        write_cells(tmp_path / "cells.zarr.zip")
        write_images(tmp_path)

        with pytest.warns(UserWarning, match="atera.*mask.*homogeneous_transform"):
            mask = atera(tmp_path, elements=["cell_labels"])
        assert json_object(mask.attrs, "spatialdata_io", "dataset")["pixel_calibration"] == {
            "calibration_source": "mask_transform",
            "pixel_size_um": 0.25,
        }

        with pytest.warns(UserWarning, match="atera.*native morphology OME"):
            img = atera(tmp_path, elements=["morphology_focus"], morphology_focus_level=1)
        assert json_object(img.attrs, "spatialdata_io", "dataset")["pixel_calibration"] == {
            "calibration_source": "morphology_ome",
            "pixel_size_um": 0.25,
        }

        for data in before_and_after(mask, tmp_path / "mask.zarr"):
            check_grid(data.labels["cell_labels"], "global", first=(0.125, 0.125), spacing=(0.25, 0.25))

        target = tmp_path / "recovered.zarr"
        img.write(target)
        reopened = read_zarr(target)
        assert (
            json_object(reopened.attrs, "spatialdata_io", "dataset")["pixel_calibration"]
            == json_object(img.attrs, "spatialdata_io", "dataset")["pixel_calibration"]
        )

        axes = ("c", "y", "x")
        image = reopened.images["morphology_focus"]
        assert image.dims == img.images["morphology_focus"].dims == axes
        assert image.sizes == img.images["morphology_focus"].sizes
        for result in (img, reopened):
            check_grid(result.images["morphology_focus"], "global", first=(0.25, 0.25), spacing=(0.5, 0.5))

    def test_registered_stain_uses_mask_calibration_without_morphology(self, tmp_path: Path) -> None:
        path = write_manifest(tmp_path)
        manifest = json.loads(path.read_text())
        del manifest["pixel_size"]
        path.write_text(json.dumps(manifest))
        write_cells(tmp_path / "cells.zarr.zip")
        tifffile.imwrite(tmp_path / "sample_if_image.ome.tif", np.zeros((16, 16), dtype=np.uint8))
        (tmp_path / "sample_if_imagealignment.csv").write_text("2,0,8\n0,2,4\n0,0,1\n")

        with pytest.warns(UserWarning, match="atera.*mask.*homogeneous_transform"):
            data = atera(tmp_path, elements=["cell_labels", "if_image"])
        for result in before_and_after(data, tmp_path / "aligned.zarr"):
            check_grid(result.labels["cell_labels"], "global", first=(0.125, 0.125), spacing=(0.25, 0.25))
            check_grid(result.images["if_image"], "global", first=(2.25, 1.25), spacing=(0.5, 0.5))
        with pytest.raises(ReaderFormatError, match="alignment without pixel_size"):
            atera(tmp_path, elements=["if_image"])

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
            (tmp_path / "sample_he_imagealignment.csv").write_text("-2,0.5,8\n0,2,4\n0,0,1\n")
        if registration == "matrix":
            (tmp_path / "sample_keypoints.csv").write_text("malformed optional landmarks\n")
        keypoints = "fixedX,fixedY,alignmentX,alignmentY\n8,4,0,0\n6,4,1,0\n8,6,0,1\n6,6,1,1\n"
        if registration == "paired":
            (tmp_path / "sample_he_image_keypoints.csv").write_text(keypoints)
        if registration == "keypoints":
            (tmp_path / "sample_keypoints.csv").write_text(keypoints)
            (tmp_path / "sample_if_image_keypoints.csv").write_text(keypoints)
        (tmp_path / "other_keypoints.csv").write_text("ignored\n")
        tasks = []
        expected = {
            "none": "atera.*unregistered in .*_image_pixels",
            "keypoints": "atera.*no alignment matrix.*similarity",
            "matrix": r"could not check H&E alignment using 'sample_keypoints\.csv'",
            "paired": "atera.*unregistered in if_image_pixels",
        }
        with (
            pytest.warns(UserWarning, match=expected[registration]),
            Callback(pretask=lambda *args: tasks.append(args)),
        ):
            data = atera(tmp_path, elements=["morphology_focus", "he_image", "if_image"], morphology_focus_level=1)
        assert not tasks
        assert set(data.images) == {"he_image", "if_image", "morphology_focus"}
        records = json_object(data.attrs, "spatialdata_io", "elements")
        assert set(records) == {"he_image", "if_image"}
        he_record = json_object(records, "he_image", "registration")
        if registration == "none":
            assert he_record == {
                "transform_source": "unregistered",
                "frame": "he_image_pixels",
                "units": "pixel",
                "landmark_check": "not_applicable",
            }
        elif registration == "keypoints":
            assert he_record["fit_model"] == "similarity"
            assert json_object(records, "if_image", "registration")["transform_source"] == "keypoints"
        elif registration == "matrix":
            assert he_record["landmark_check"] == "unavailable"
            assert "median_residual_px" not in he_record
        else:
            assert he_record == {
                "transform_source": "matrix",
                "frame": "global",
                "units": "micrometer",
                "landmark_check": "passed",
                "landmark_count": 4,
                "median_residual_px": 0.25,
                "max_residual_px": 0.5,
            }
        image = data.images["he_image"]
        assert isinstance(image, DataArray)
        assert image.c.to_numpy().tolist() == ["r", "g", "b"]
        np.testing.assert_array_equal(image.to_numpy(), he)
        for result in before_and_after(data, tmp_path / "stains.zarr"):
            assert json_object(result.attrs, "spatialdata_io", "elements") == records
            _check_stain_registration(result, registration)

    def test_ambiguous_aligned_images_are_rejected(self, tmp_path: Path) -> None:
        write_manifest(tmp_path)
        for sample in ("one", "two"):
            (tmp_path / f"{sample}_he_image.ome.tif").touch()
        with pytest.raises(ReaderFormatError, match="exactly one"):
            atera(tmp_path, elements=["he_image"])

    @pytest.mark.parametrize(
        ("mode", "filename"),
        [
            ("auto", "sample_he_image_keypoints.csv"),
            ("auto", "sample_he_imagealignment.csv"),
            ("affine", "sample_he_image_keypoints.csv"),
            ("similarity", "sample_he_image_keypoints.csv"),
        ],
    )
    def test_he_fit_model(self, tmp_path: Path, mode: Literal["auto", "affine", "similarity"], filename: str) -> None:
        write_manifest(tmp_path)
        tifffile.imwrite(tmp_path / "sample_he_image.ome.tif", np.zeros((16, 16), dtype=np.uint8))
        (tmp_path / filename).write_text(
            "fixedX,fixedY,alignmentX,alignmentY\n10,20,0,0\n14,20,2,0\n10,28,0,2\n14,28,2,2\n"
        )
        if mode != "auto":
            (tmp_path / "sample_he_imagealignment.csv").mkdir()
        tasks: list[object] = []

        with Callback(pretask=lambda *args: tasks.append(args)):
            data = atera(tmp_path, elements=["he_image"], he_alignment=mode)

        assert not tasks
        transform = get_transformation(data.images["he_image"], to_coordinate_system="global")
        assert isinstance(transform, BaseTransformation)
        expected = [[3, 0, 9], [0, 3, 21], [0, 0, 1]] if mode != "affine" else [[2, 0, 10], [0, 4, 20], [0, 0, 1]]
        np.testing.assert_allclose(
            transform.to_affine_matrix(("x", "y"), ("x", "y")), np.diag([0.25, 0.25, 1]) @ expected, atol=1e-14
        )

    def test_count_row_selection_preserves_source_order_and_mask_ordinals(self, tmp_path: Path) -> None:
        write_manifest(tmp_path)
        write_matrices(tmp_path)
        write_cells(tmp_path / "cells.zarr.zip")
        result = atera(
            tmp_path,
            elements=["table", "cell_labels"],
            feature_ids=["ENSG_B", "ENSG_A"],
            table_cell_ids=[MATRIX_CELL_IDS[1], MATRIX_CELL_IDS[0]],
        )
        by_window = atera(
            tmp_path,
            elements=["cell_labels", "table"],
            feature_ids=["ENSG_A", "ENSG_B"],
            table_bbox=(0, 0, 2.5, 0.9375),
        )
        table = result.tables["table"]
        other = by_window.tables["table"]
        assert isinstance(other.obs, pd.DataFrame)
        assert isinstance(other.var, pd.DataFrame)
        assert table.obs.equals(other.obs)
        assert table.var.equals(other.var)
        np.testing.assert_array_equal(table.obsm["spatial"], other.obsm["spatial"])
        assert isinstance(table.X, csr_array)
        assert isinstance(other.X, csr_array)
        np.testing.assert_array_equal(table.X.data, other.X.data)
        np.testing.assert_array_equal(table.X.indices, other.X.indices)
        np.testing.assert_array_equal(table.X.indptr, other.X.indptr)

        store = tmp_path / "selection.zarr"
        result.write(store)
        reopened = read_zarr(store)
        table = reopened.tables["table"]
        np.testing.assert_array_equal(table.obsm["X_pca"], [[1, 2], [3, 4]])
        assert {k: json.loads(v) for k, v in table.uns["atera"].items()} == DESCRIPTORS

        exported = to_legacy_anndata(reopened)
        assert isinstance(exported.X, csr_array)
        for selected in (table, exported):
            assert selected.obs_names.tolist() == list(BARCODES[:2])
            assert selected.obs["label_id"].tolist() == [3, 1]
            assert selected.var_names.tolist() == ["ENSG_A", "ENSG_B"]
            np.testing.assert_array_equal(selected.obsm["spatial"], np.asarray(CENTROIDS[:2]), strict=True)
            assert isinstance(selected.X, csr_array | csr_matrix)
            np.testing.assert_array_equal(selected.X.data, np.array([11, 13], dtype=np.int32), strict=True)
            np.testing.assert_array_equal(selected.X.indices, [0, 1])
            np.testing.assert_array_equal(selected.X.indptr, [0, 1, 2])

    def test_box_without_cells_returns_empty_unlinked_counts(self, tmp_path: Path) -> None:
        write_manifest(tmp_path)
        write_matrices(tmp_path)
        write_cells(tmp_path / "cells.zarr.zip")
        data = atera(tmp_path, elements=["table"], table_target=None, table_bbox=(99, 99, 100, 100))
        assert data.tables["table"].shape == (0, 2)
        assert isinstance(data.tables["table"].X, csr_array)
        np.testing.assert_array_equal(to_legacy_anndata(data).obsm["spatial"], np.empty((0, 2)), strict=True)
        with pytest.raises(ReaderFormatError, match="empty linked"):
            atera(tmp_path, elements=["cell_labels", "table"], table_bbox=(99, 99, 100, 100))
        path = tmp_path / "experiment.spatial"
        path.write_text(json.dumps({**json.loads(path.read_text()), "pixel_size": None}))
        write_cells(tmp_path / "cells.zarr.zip", overrides={"masks/homogeneous_transform": None, "masks/1": None})
        selected = atera(tmp_path, elements=["table"], table_target=None, table_bbox=(0, 0, 1, 1))
        assert selected.tables["table"].obs_names.tolist() == ["007"]

    def test_gridded_boundary_window_links_original_cell_id(self, tmp_path: Path, mocker: MockerFixture) -> None:
        write_manifest(tmp_path)
        write_matrices(tmp_path)
        full = "gridded_polygon_sets/1/1/1,0"
        unrelated = "gridded_polygon_sets/1/1/0,0"
        write_cells(
            tmp_path / "cells.zarr.zip",
            grid_attrs={"number_levels": 2, "grid_keys": [[], [[1, 0], [0, 0]]], "grid_number_objects": [[], [2, 1]]},
            overrides={
                f"{full}/cell_index": np.array([2, 0], np.uint32),
                f"{full}/num_vertices": np.array([3, 4], np.int32),
                f"{full}/relative_vertices": np.array([0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 255, 255, 0, 255], np.uint8),
                f"{unrelated}/cell_index": np.array([1], np.uint32),
            },
        )
        reads = mocker.spy(ZipFile, "open")
        data = atera(
            tmp_path,
            elements=["table", "cell_boundaries"],
            table_target="cell_boundaries",
            cell_boundary_level=1,
            table_bbox=(0, 0, 2.5, 0.9),
            feature_ids=["ENSG_B"],
            cell_boundary_bbox=(0, 0, 0.3, 0.3),
        )
        members = [call.args[1] for call in reads.call_args_list]
        assert members.count("bboxes/0") == 1
        assert {k for k in members if k.startswith("X/data/") and k[-1].isdigit()} == {"X/data/1"}
        shapes = data.shapes["cell_boundaries"]
        assert shapes.index.tolist() == [MATRIX_CELL_IDS[1]]
        assert shapes["label_id"].tolist() == [1]
        assert shapes["segmentation_method"].tolist() == ["Boundary stain"]
        np.testing.assert_array_equal(shapes.total_bounds, [0.1875, 0.1875, 0.8125, 0.8125])
        for result in before_and_after(data, tmp_path / "window.zarr"):
            window = result.shapes["cell_boundaries"]
            check_mapping(
                get_transformation(window, "global"),
                window.total_bounds.reshape(2, 2),
                [[0.3125, 0.3125], [0.9375, 0.9375]],
            )
        assert data.tables["table"].obs_names.tolist() == [BARCODES[1]]
        with pytest.raises(ReaderFormatError, match="empty linked"):
            atera(
                tmp_path,
                elements=["table", "cell_boundaries"],
                table_target="cell_boundaries",
                cell_boundary_level=1,
                cell_boundary_bbox=(0, 0, 0.3, 0.3),
                table_bbox=(1.5, 0, 2, 0.8),
            )

    @pytest.mark.parametrize("stained", [True, False])
    def test_default_products_and_provenance(self, tmp_path: Path, *, stained: bool) -> None:
        path = write_manifest(tmp_path, stained=stained)
        data = json.loads(path.read_text())
        data["minor_version"] = 10
        data["analysis_sw_version"] = "atera-example"
        path.write_text(json.dumps(data))
        write_images(tmp_path, stained=stained)
        write_cells(tmp_path / "cells.zarr.zip", mask_shape=(33, 35))
        tasks: list[object] = []
        with Callback(pretask=lambda *args: tasks.append(args)):
            result = atera(tmp_path)
        assert not tasks
        assert set(result.images) == {"morphology_focus"}
        assert set(result.labels) == {"cell_labels"}
        image = result.images["morphology_focus"]
        assert isinstance(image, DataArray)
        np.testing.assert_array_equal(image.data[:, 1, 1].compute(), [10, 11, 12, 13] if stained else [10, 11])
        assert not result.tables
        assert not result.points
        assert json_object(result.attrs, "spatialdata_io")["format_version"] == "1.10"
        assert json_object(result.attrs, "spatialdata_io", "dataset", "source") == {
            "analysis_sw_version": "atera-example",
            "cells": {"archive_version": "6.3"},
        }

    def test_complete_native_bundle_round_trip(self, tmp_path: Path) -> None:
        write_manifest(tmp_path)
        write_images(tmp_path)
        write_cells(tmp_path / "cells.zarr.zip", mask_shape=(33, 35))
        write_matrices(tmp_path)
        write_transcripts(tmp_path / "transcripts.zarr.zip", joint=True)
        result = atera(
            tmp_path,
            elements=[
                "table",
                "transcripts",
                "cell_boundaries",
                "nucleus_boundaries",
                "nucleus_labels",
                "cell_labels",
                "morphology_focus",
                "morphology_3d",
            ],
            feature_types="all",
            morphology_3d_level=1,
        )
        table = result.tables["table"]
        assert isinstance(table.X, csr_array)
        assert table.obs["label_id"].tolist() == [3, 1, 2]
        assert table.obs_names.tolist() == list(BARCODES)
        assert get_table_keys(table) == ("cell_labels", "region", "label_id")
        assert set(result.images) == {"morphology_focus", "morphology_3d"}
        result.write(tmp_path / "out.zarr")
        restored = read_zarr(tmp_path / "out.zarr")
        provenance = json_object(restored.attrs, "spatialdata_io")
        source = json_object(provenance, "dataset", "source")
        assert source["count_matrix"] == {"format_version": "0.1"}
        assert "csc_count_matrix" not in source
        assert source["cells"] == {"archive_version": "6.3"}
        assert json_object(provenance, "elements", "transcripts", "source") == {"archive_version": "6.0"}
        saved = restored.tables["table"].X
        assert isinstance(saved, (csr_array, csr_matrix))
        np.testing.assert_array_equal(saved.toarray(), COUNTS)
        assert restored.tables["table"].obs["cell_id"].tolist() == list(MATRIX_CELL_IDS)
        assert restored.points["transcripts"].compute()["cell_id"].iloc[4] == 2**53 + 1
        mask = restored.labels["cell_labels"]
        assert isinstance(mask, DataArray)
        assert mask.data[5, 6].compute() == 2

    def test_register_volume_from_first_plane_landmark(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        roi = tmp_path / "ROI"
        roi.mkdir()
        write_manifest(roi)
        write_images(roi)
        write_transcripts(roi / "transcripts.zarr.zip", joint=True)
        monkeypatch.chdir(tmp_path)
        tasks: list[object] = []
        namespace: dict[str, object] = {}
        with Callback(pretask=lambda *args: tasks.append(args)):
            run_guide("readers/atera.md", namespace, heading="Register a volume to transcript coordinates")
        assert not tasks
        data = namespace["sdata"]
        assert isinstance(data, SpatialData)
        data.write(tmp_path / "registered.zarr")
        for result in (data, read_zarr(tmp_path / "registered.zarr")):
            transforms = get_transformation(result.images["morphology_3d"], get_all=True)
            assert isinstance(transforms, dict)
            assert set(transforms) == {"morphology_3d_um", "global"}
            volume = result.images["morphology_3d"]
            check_grid(volume, "morphology_3d_um", first=(0.25, 0.25, 1.5), spacing=(0.5, 0.5, 3))
            check_grid(volume, "global", first=(0.25, 0.25, 0.75), spacing=(0.5, 0.5, 3))

    def test_generated_pyramids_start_at_the_two_selected_native_levels(self, tmp_path: Path) -> None:
        write_manifest(tmp_path)
        write_images(tmp_path, even_grid=True)
        write_cells(tmp_path / "cells.zarr.zip", mask_shape=(32, 64))
        tasks: list[object] = []
        with Callback(pretask=lambda *args: tasks.append(args)):
            data = atera(
                tmp_path,
                elements=["cell_labels", "morphology_focus", "morphology_3d"],
                morphology_focus_level=1,
                morphology_3d_level=1,
                scale_factors=(2,),
            )
        assert not tasks
        assert data.images["morphology_focus"]["scale0"]["image"].data.chunks == ((1, 1, 1, 1), (16,), (32,))
        assert data.images["morphology_3d"]["scale0"]["image"].data.chunks == ((1,), (4,), (16,), (32,))
        data.write(tmp_path / "out.zarr")
        for result in (data, read_zarr(tmp_path / "out.zarr")):
            focus = result.images["morphology_focus"]
            volume = result.images["morphology_3d"]
            labels = result.labels["cell_labels"]
            assert isinstance(focus, DataTree)
            assert isinstance(volume, DataTree)
            assert isinstance(labels, DataTree)
            check_grid(focus, "global", first=(0.25, 0.25), spacing=(0.5, 0.5))
            check_grid(volume, "morphology_3d_um", first=(0.25, 0.25, 1.5), spacing=(0.5, 0.5, 3))
            check_grid(labels, "global", first=(0.125, 0.125), spacing=(0.25, 0.25))
            assert list(focus.children) == list(volume.children) == list(labels.children) == ["scale0", "scale1"]
            assert focus["scale0"]["image"].shape == (4, 16, 32)
            assert volume["scale0"]["image"].shape == (1, 4, 16, 32)
            np.testing.assert_array_equal(focus["scale0"]["image"].data[:, 1, 1].compute(), [100, 101, 102, 103])
            np.testing.assert_array_equal(volume["scale0"]["image"].data[0, :, 1, 1].compute(), [30, 32, 34, 36])
            assert focus["scale1"]["image"].shape == (4, 8, 16)
            assert volume["scale1"]["image"].shape == (1, 2, 8, 16)
            assert focus["scale1"]["image"].dtype == volume["scale1"]["image"].dtype == np.uint16
            assert labels["scale1"]["image"].shape == (16, 32)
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
        write_cells(tmp_path / "cells.zarr.zip", mask_shape=(32, 64))

        data = atera(
            tmp_path,
            elements=["cell_labels", "morphology_focus", "morphology_3d"],
            morphology_focus_level=1,
            morphology_3d_level=1,
            scale_factors="auto",
            chunks=(1, 2, 6, 8),
        )

        focus = data.images["morphology_focus"]
        volume = data.images["morphology_3d"]
        mask = data.labels["cell_labels"]
        assert isinstance(focus, DataTree)
        assert isinstance(volume, DataTree)
        assert isinstance(mask, DataTree)
        assert [node["image"].shape for node in focus.children.values()] == [(4, 16, 32), (4, 8, 16), (4, 8, 8)]
        assert [node["image"].shape for node in volume.children.values()] == [
            (1, 4, 16, 32),
            (1, 2, 8, 16),
            (1, 2, 8, 8),
        ]
        for image in (focus, volume):
            assert all(node["image"].data.chunksize[-2:] == (6, 8) for node in image.children.values())
        assert volume["scale0"]["image"].data.chunksize == (1, 2, 6, 8)
        assert mask["scale0"]["image"].data.chunksize == (6, 8)

    def test_drop_filters_only_the_targeted_rows(self, tmp_path: Path) -> None:
        write_manifest(tmp_path)
        write_matrices(tmp_path)
        write_cells(tmp_path / "cells.zarr.zip", invalid_cell=True)
        for target in ("cell_boundaries", "cell_labels", None):
            data = atera(
                tmp_path,
                elements=["table", "cell_boundaries", "cell_labels"],
                table_target=target,
                invalid_geometries="drop",
            )
            table = data.tables["table"]
            assert len(data.shapes["cell_boundaries"]) == 2
            assert table.obs_names.tolist() == (list(BARCODES[1:]) if target == "cell_boundaries" else list(BARCODES))
            assert ("spatialdata_attrs" in table.uns) == (target is not None)
            if target == "cell_boundaries":
                np.testing.assert_array_equal(table.obsm["spatial"], CENTROIDS[1:])
                np.testing.assert_array_equal(table.obsm["X_pca"], [[3, 4], [5, 6]])
                assert isinstance(table.X, csr_array)
                np.testing.assert_array_equal(table.X.toarray(), np.array(COUNTS)[1:, [0, 2]])
                assert table.obs["azimuth_broad"].cat.categories.tolist() == ["type B", "type A"]
                assert table.obs["azimuth_broad"].isna().tolist() == [True, False]
                store = tmp_path / "boundaries.zarr"
                data.write(store)
                reopened = read_zarr(store)
                linked = reopened.tables["table"]
                assert get_table_keys(linked) == ("cell_boundaries", "region", "cell_id")
                assert (
                    set(linked.obs["cell_id"])
                    == set(reopened.shapes["cell_boundaries"].index)
                    == set(MATRIX_CELL_IDS[1:])
                )

    def test_absent_source_cell_outline_filters_only_boundary_linked_rows(self, tmp_path: Path) -> None:
        write_manifest(tmp_path)
        write_matrices(tmp_path)
        write_cells(
            tmp_path / "cells.zarr.zip", overrides={"polygon_sets/1/num_vertices": np.array([5, 0, 5], np.int32)}
        )
        for target in ("cell_boundaries", "cell_labels"):
            # An explicit feature ID selects CSC before outline omissions are known.
            data = atera(
                tmp_path,
                elements=["table", "cell_boundaries", "cell_labels"],
                table_target=target,
                feature_ids=["ENSG_A"],
            )
            assert data.shapes["cell_boundaries"]["label_id"].tolist() == [1, 3]
            expected = [BARCODES[0], BARCODES[1]] if target == "cell_boundaries" else list(BARCODES)
            table = data.tables["table"]
            assert table.obs_names.tolist() == expected
            assert isinstance(table.X, csr_array)
            np.testing.assert_array_equal(table.X.toarray(), [[11], [0], [17]][: len(expected)])
            if target == "cell_labels":
                assert data.tables["table"].obs["label_id"].tolist() == [3, 1, 2]

    def test_point_archive_is_independent_of_image_calibration(self, tmp_path: Path) -> None:
        path = write_manifest(tmp_path)
        data = json.loads(path.read_text())
        data["major_version"] = 2
        del data["pixel_size"], data["z_step_size"], data["analysis_sw_version"]
        data["chemistry_version"] = "Atera"
        path.write_text(json.dumps(data))

        def future_version(root: Group) -> None:
            root.attrs["major_version"] = 8

        write_transcripts(tmp_path / "transcripts.zarr.zip", configure=future_version)
        with pytest.warns(UserWarning, match="unfamiliar format version") as warnings:
            result = atera(tmp_path, elements=["transcripts"])
        assert len(warnings) == 2
        for dataset in before_and_after(result, tmp_path / "transcripts.zarr"):
            record = json_object(dataset.attrs, "spatialdata_io")
            assert record["format_version"] == "2.2"
            assert json_object(record, "elements", "transcripts", "source")["archive_version"] == "8.0"
            points = dataset.points["transcripts"]
            events = points.compute()
            assert len(events) == 7
            # The archive declares global micrometres, including the negative X tile.
            xyz = events[["x", "y", "z"]].to_numpy()[[0, 4, 6]]
            check_mapping(
                get_transformation(points, "global"), xyz, [[0.125, 1.25, 0], [-2, 0.5, -0.75], [-1, 1, 0.75]]
            )
        assert "dataset" not in json_object(result.attrs, "spatialdata_io")

    def test_unlinked_projected_table_without_cells_or_images(self, tmp_path: Path) -> None:
        manifest = write_manifest(tmp_path)
        metadata = json.loads(manifest.read_text())
        del metadata["pixel_size"]
        manifest.write_text(json.dumps(metadata))
        write_matrices(tmp_path)

        data = atera(tmp_path, elements=["table"], table_target=None, feature_ids=["ENSG_B", "ENSG_A"])
        table = data.tables["table"]
        assert table.var_names.tolist() == ["ENSG_A", "ENSG_B"]
        assert isinstance(table.X, csr_array)
        np.testing.assert_array_equal(table.X.toarray(), [[11, 0], [0, 13], [17, 19]])
        assert not data.labels
        assert not data.images
        np.testing.assert_array_equal(to_legacy_anndata(data).obsm["spatial"], np.asarray(CENTROIDS), strict=True)

    @pytest.mark.parametrize("with_csc", [False, True])
    def test_control_type_projection(self, tmp_path: Path, mocker: MockerFixture, *, with_csc: bool) -> None:
        write_manifest(tmp_path)
        csr, csc = write_matrices(tmp_path, include_csc=with_csc)
        write_cells(tmp_path / "cells.zarr.zip")
        reads = mocker.spy(ZipFile, "open")

        data = atera(
            tmp_path, elements=["table", "cell_labels"], feature_types=["Unassigned Codeword", "Negative Control Probe"]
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


@pytest.mark.cli
def test_cli_writes_selected_table_and_fitted_he_image(tmp_path: Path, runner: CliRunner) -> None:
    write_manifest(tmp_path)
    _, csc = write_matrices(tmp_path)
    assert csc is not None
    with ZipFile(csc) as archive:
        attrs = json.loads(archive.read(".zattrs"))
    attrs["version"]["minor"] = 2
    rewrite_member(csc, ".zattrs", json.dumps(attrs))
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
            "--elements",
            "table",
            "--table-target",
            "none",
            "--feature-ids",
            "CONTROL_A",
            "--elements",
            "he_image",
            "--he-alignment",
            "similarity",
        ],
    )
    assert result.exit_code == 0, result.output
    restored = read_zarr(output)
    assert {"atera", "atera_analysis_sw_version"}.isdisjoint(restored.attrs)
    source = json_object(restored.attrs, "spatialdata_io", "dataset", "source")
    assert source["count_matrix"] == {"format_version": "0.1"}
    assert source["csc_count_matrix"] == {"format_version": "0.2"}
    assert "cells" not in source
    assert json_object(restored.attrs, "spatialdata_io")["reader"] == "atera"
    assert json_object(restored.attrs, "spatialdata_io", "elements", "he_image", "registration") == {
        "transform_source": "keypoints",
        "fit_model": "similarity",
        "frame": "global",
        "units": "micrometer",
        "landmark_check": "not_applicable",
    }
    assert restored.tables["table"].var_names.tolist() == ["CONTROL_A"]
    assert restored.tables["table"].shape == (3, 1)
    assert not restored.labels
    transform = get_transformation(restored.images["he_image"], to_coordinate_system="global")
    assert isinstance(transform, Affine)
    np.testing.assert_allclose(
        transform.to_affine_matrix(("x", "y"), ("x", "y")), [[0.75, 0, 2.25], [0, 0.75, 5.25], [0, 0, 1]], atol=1e-14
    )


def _write_example_roi(root: Path) -> None:
    root.mkdir()
    write_manifest(root)
    write_cells(root / "cells.zarr.zip")
    write_matrices(root, feature_ids=("ENSG00000103460", *FEATURE_IDS[1:]), feature_names=("TOX3", *FEATURE_NAMES[1:]))


@pytest.mark.cli
def test_cli_staged_linked_selection(tmp_path: Path, runner: CliRunner) -> None:
    root = tmp_path / "ROI"
    _write_example_roi(root)
    expected = atera(root, elements=("table", "cell_labels"), feature_ids=("ENSG00000103460",))
    source = root / "cells.zarr.zip"
    staged = source.rename(tmp_path / "staged.zip")
    source.symlink_to(staged)
    output = tmp_path / "cells.zarr"
    args = [
        "atera",
        "-i",
        str(root),
        "-o",
        str(output),
        "--elements",
        "table",
        "--elements",
        "cell_labels",
        "--feature-ids",
        "ENSG00000103460",
    ]
    rejected = runner.invoke(cli, args)
    assert rejected.exit_code != 0
    assert "outside" in str(rejected.exception)
    assert not output.exists()
    result = runner.invoke(cli, [*args, "--path-policy", "relaxed"])
    assert result.exit_code == 0, result.output
    source.unlink()
    staged.unlink()
    restored = read_zarr(output)
    assert set(restored.labels) == {"cell_labels"}
    assert not restored.images
    assert not restored.shapes
    assert not restored.points
    table = restored.tables["table"]
    assert table.var_names.tolist() == ["ENSG00000103460"]
    assert table.var["feature_name"].tolist() == ["TOX3"]
    assert table.obs_names.equals(expected.tables["table"].obs_names)
    assert table.obs["label_id"].tolist() == [3, 1, 2]
    assert get_table_keys(table) == ("cell_labels", "region", "label_id")
    assert isinstance(table.X, csr_array | csr_matrix)
    np.testing.assert_array_equal(table.X.toarray(), [[11], [0], [17]])
    mask = restored.labels["cell_labels"]
    assert isinstance(mask, DataArray)
    assert mask.data[5, 6].compute() == 2
    crop = bounding_box_query(
        restored, axes=("x", "y"), min_coordinate=[0, 0], max_coordinate=[1, 1], target_coordinate_system="global"
    )
    assert isinstance(crop, SpatialData)
    assert crop.tables["table"].obs_names.tolist() == ["007"]
    assert crop.tables["table"].obs["cell_id"].tolist() == [MATRIX_CELL_IDS[1]]


@pytest.mark.cli
def test_cli_missing_requested_stain(tmp_path: Path, runner: CliRunner) -> None:
    write_manifest(tmp_path)
    output = tmp_path / "absent.zarr"
    result = runner.invoke(cli, ["atera", "-i", str(tmp_path), "-o", str(output), "--elements", "if_image"])
    assert result.exit_code != 0
    assert "if_image.ome.tif" in str(result.exception)
    assert not output.exists()


def test_focus_grid_checks_the_base_even_for_coarser_selection(tmp_path: Path) -> None:
    write_manifest(tmp_path)
    write_images(tmp_path)
    write_cells(tmp_path / "cells.zarr.zip", mask_shape=(16, 17))
    with pytest.raises(ReaderFormatError, match=r"focus YX.*cells.zarr.zip.*16, 17.*33, 35"):
        atera(tmp_path, morphology_focus_level=1)


def test_explicit_ids_are_checked_before_intersecting_surviving_boundaries(tmp_path: Path) -> None:
    write_manifest(tmp_path)
    write_matrices(tmp_path)
    write_cells(tmp_path / "cells.zarr.zip", invalid_cell=True)
    with pytest.raises(ValueError, match=r"absent from the count matrix.*999"):
        atera(
            tmp_path,
            elements=("table", "cell_boundaries"),
            table_target="cell_boundaries",
            table_cell_ids=(MATRIX_CELL_IDS[1], 999),
            invalid_geometries="drop",
        )


@pytest.mark.parametrize("linked", [True, False])
def test_population_mismatch_precedes_row_and_geometry_filters(tmp_path: Path, *, linked: bool) -> None:
    write_manifest(tmp_path)
    write_matrices(tmp_path)
    write_cells(
        tmp_path / "cells.zarr.zip",
        invalid_cell=True,
        overrides={"cell_id": np.array([*CELL_PAIRS[:2], (99, 1)], np.uint32)},
    )
    with pytest.raises(ReaderFormatError, match=r"same complete cell_id population.*8589934600"):
        atera(
            tmp_path,
            elements=["table", "cell_boundaries"],
            table_target="cell_boundaries" if linked else None,
            invalid_geometries="drop",
            table_cell_ids=[MATRIX_CELL_IDS[1]],
        )


@pytest.mark.parametrize("counts", [True, False])
def test_lazy_assignment_checks_the_complete_population(tmp_path: Path, *, counts: bool) -> None:
    write_manifest(tmp_path)
    if counts:
        write_matrices(tmp_path)
    else:
        write_cells(tmp_path / "cells.zarr.zip")
    write_transcripts(tmp_path / "transcripts.zarr.zip")
    result = (
        atera(tmp_path, elements=["transcripts", "table"], table_target=None, table_cell_ids=[MATRIX_CELL_IDS[1]])
        if counts
        else atera(tmp_path, elements=["transcripts", "nucleus_labels"])
    )
    with pytest.raises(ReaderFormatError, match="complete population"):
        result.points["transcripts"].compute(scheduler="synchronous")
    write_transcripts(tmp_path / "transcripts.zarr.zip", joint=True)
    valid = (
        atera(tmp_path, elements=["transcripts", "table"], table_target=None, table_cell_ids=[MATRIX_CELL_IDS[1]])
        if counts
        else atera(tmp_path, elements=["transcripts", "nucleus_labels"])
    )
    assert valid.points["transcripts"].compute()["cell_id"].iloc[4] == 2**53 + 1


def test_all_ids_use_selected_column_index_even_without_reduction(tmp_path: Path) -> None:
    write_manifest(tmp_path)
    csr, csc = write_matrices(tmp_path, csc_cell_ids=MATRIX_CELL_IDS[::-1], include_optional_annotations=False)
    assert csc is not None
    unlinked = atera(tmp_path, elements=["table"], table_target=None, feature_types="all")
    assert unlinked.tables["table"].var_names.tolist() == list(FEATURE_IDS)
    with pytest.raises(ReaderFormatError, match="CSC cell_id") as caught:
        atera(tmp_path, elements=["table"], table_target=None, feature_ids=FEATURE_IDS)
    assert sum(str(csc) in note for note in caught.value.__notes__) == 1
    assert all(str(csr) not in note for note in caught.value.__notes__)
    assert str(csr) in str(caught.value)


def test_cells_error_does_not_blame_open_matrix(tmp_path: Path) -> None:
    write_manifest(tmp_path)
    csr, _ = write_matrices(tmp_path)
    cells = tmp_path / "cells.zarr.zip"
    write_cells(cells, invalid_cell=True)
    with pytest.raises(ReaderFormatError) as caught:
        atera(
            tmp_path, elements=["table", "cell_boundaries"], table_target="cell_boundaries", invalid_geometries="raise"
        )
    assert sum(str(cells) in note for note in caught.value.__notes__) == 1
    assert all(str(csr) not in note for note in caught.value.__notes__)


def test_single_stain_needs_no_pitch_or_other_image(tmp_path: Path) -> None:
    manifest = write_manifest(tmp_path)
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "pixel_size": None}))
    (tmp_path / "bad_if_image.ome.tif").mkdir()
    tifffile.imwrite(tmp_path / "sample_he_image.ome.tif", np.zeros((16, 16), dtype=np.uint8))
    result = atera(tmp_path, elements=["he_image"])
    assert set(result.images) == {"he_image"}
    frames = get_transformation(result.images["he_image"], get_all=True)
    assert isinstance(frames, dict)
    assert set(frames) == {"he_image_pixels"}


def test_all_available_products(tmp_path: Path) -> None:
    root = tmp_path / "input"
    root.mkdir()
    write_manifest(root)
    write_cells(root / "cells.zarr.zip", mask_shape=(33, 35))
    write_matrices(root, include_csc=False)
    write_images(root)
    write_transcripts(root / "transcripts.zarr.zip", joint=True)
    expected = atera(
        root,
        elements=(
            "table",
            "transcripts",
            "cell_labels",
            "nucleus_labels",
            "cell_boundaries",
            "nucleus_boundaries",
            "morphology_focus",
            "morphology_3d",
        ),
    )
    stored = check_all_products("atera", root, tmp_path / "available.zarr", expected, format_version="1.2")
    for result in (expected, stored):
        for raster in (result.images["morphology_focus"], *result.labels.values()):
            check_grid(raster, "global", first=(0.125, 0.125), spacing=(0.25, 0.25))
        check_grid(
            result.images["morphology_3d"], "morphology_3d_um", first=(0.125, 0.125, 1.5), spacing=(0.25, 0.25, 3)
        )


@pytest.mark.parametrize("with_csc", [True, False])
def test_all_authoritative_manifest_references(tmp_path: Path, *, with_csc: bool) -> None:
    path = write_manifest(tmp_path)
    manifest = json.loads(path.read_text())
    manifest.pop("images")
    manifest["explorer_files"].pop("transcripts_zarr_filepath")
    path.write_text(json.dumps(manifest))
    primary, _ = write_matrices(tmp_path, include_csc=with_csc)
    write_cells(tmp_path / "cells.zarr.zip")

    # The optional CSC and the fallback CSR must project the same features in source order.
    result = atera(tmp_path, elements="all", feature_ids=["ENSG_B", "ENSG_A"])
    table = result.tables["table"]
    assert table.var_names.tolist() == ["ENSG_A", "ENSG_B"]
    assert isinstance(table.X, csr_array)
    np.testing.assert_array_equal(table.X.toarray(), [[11, 0], [0, 13], [17, 19]])
    assert not result.images
    assert not result.points

    manifest["images"] = {"morphology_3d_filepath": "missing.ome.tif"}
    path.write_text(json.dumps(manifest))
    with pytest.raises(FileNotFoundError) as caught:
        atera(tmp_path, elements="all")
    assert caught.value.filename == str(tmp_path / "missing.ome.tif")

    manifest.pop("images")
    path.write_text(json.dumps(manifest))
    primary.unlink()
    with pytest.raises(FileNotFoundError) as caught:
        atera(tmp_path, elements="all")
    assert caught.value.filename == str(primary)


@pytest.mark.parametrize(
    ("options", "error", "match"),
    [
        ({}, ReaderFormatError, "no available elements"),
        ({"table_target": None}, ValueError, "require table"),
        ({"transcript_feature_names": ["G1"]}, ValueError, "requires transcripts"),
        ({"invalid_geometries": "drop"}, ValueError, "requires a boundary"),
        ({"chunks": 256}, ValueError, "require a selected image or mask"),
    ],
)
def test_all_checks_options_against_available_products(
    tmp_path: Path, options: dict[str, object], error: type[Exception], match: str
) -> None:
    path = write_manifest(tmp_path)
    manifest = json.loads(path.read_text())
    del manifest["images"], manifest["explorer_files"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(error, match=match):
        atera(tmp_path, elements="all", **options)  # pyrefly: ignore[bad-argument-type] - Invalid option combinations.


def test_all_requires_the_link_target_even_if_other_layers_exist(tmp_path: Path) -> None:
    path = write_manifest(tmp_path)
    manifest = json.loads(path.read_text())
    del manifest["images"], manifest["explorer_files"]["transcripts_zarr_filepath"]
    path.write_text(json.dumps(manifest))
    write_matrices(tmp_path)
    archive = tmp_path / "cells.zarr.zip"
    write_cells(archive, overrides={"masks/1": None})

    with pytest.raises(ReaderFormatError, match="missing cell_labels") as caught:
        atera(tmp_path, elements="all")
    assert sum(str(archive) in note for note in caught.value.__notes__) == 1

    data = atera(tmp_path, elements="all", table_target=None)
    assert set(data.labels) == {"nucleus_labels"}
    assert set(data.shapes) == {"cell_boundaries", "nucleus_boundaries"}
    assert data.tables["table"].obs_names.tolist() == list(BARCODES)


def test_docstring_atera(tmp_path: Path, run_docstring: RunDocstring) -> None:
    def name_transcripts(archive: Group) -> None:
        archive.attrs["gene_names"] = ["TOX3", "G2", "NegativeControl", "EMPTY"]
        archive.attrs["codeword_gene_names"] = ["G2", "TOX3", "NegativeControl", "TOX3"]

    root = tmp_path / "ROI"
    _write_example_roi(root)
    write_transcripts(root / "transcripts.zarr.zip", configure=name_transcripts)
    run_docstring(atera)
