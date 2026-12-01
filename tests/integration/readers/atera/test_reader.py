"""Public Atera products, native ownership, linkage and persistence."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest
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
from tests.integration.readers.atera.matrix_fixture import BARCODES, CELL_IDS, COUNTS, write_matrices
from tests.integration.readers.atera.transcripts_fixture import write_transcripts

if TYPE_CHECKING:
    from pathlib import Path


class TestAtera:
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
        assert data.images["morphology"]["scale0"]["image"].data.chunks == ((1, 1, 1, 1), (16,), (16, 16))
        assert data.images["morphology_3d"]["scale0"]["image"].data.chunks == ((1,), (1, 1, 1, 1), (16,), (16, 16))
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

    def test_absent_source_cell_outline_fails_for_boundary_target(self, tmp_path: Path) -> None:
        write_manifest(tmp_path)
        write_matrices(tmp_path)
        write_cells(
            tmp_path / "cells.zarr.zip", overrides={"polygon_sets/1/num_vertices": np.array([5, 0, 5], np.int32)}
        )
        with pytest.raises(ReaderFormatError, match="a source cell outline"):
            atera(
                tmp_path,
                morphology_level=None,
                include_table=True,
                table_target="cell_boundaries",
                include_cell_boundaries=True,
            )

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
