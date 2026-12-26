"""Public CODEX workflows across flat exports, processor layouts, montages and CIM scans."""

from __future__ import annotations

import json
import warnings
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
import tifffile
from dask.callbacks import Callback
from scipy import sparse
from spatialdata.models import get_table_keys
from spatialdata.testing import assert_spatial_data_objects_are_identical
from spatialdata.transformations import Affine, BaseTransformation, get_transformation
from xarray import DataArray

from spatialdata_io._positions import POSITIONS_KEY
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.codex import codex
from tests._assertions import json_object, json_records, numeric_array
from tests.integration._coordinates import before_and_after, check_grid, check_mapping, check_pixels
from tests.integration._elements import check_all_products
from tests.integration.readers.akoya_qptiff._fixtures import write_qptiff
from tests.integration.readers.codex._fixtures import (
    cell_frame,
    experiment_metadata,
    write_cim,
    write_csv,
    write_fcs,
    write_image,
    write_processor_markers,
    write_processor_table,
    write_uploader_montage,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from pytest_mock import MockerFixture

    from tests.integration._docstrings import RunDocstring


class TestCodex:
    """Check the complete export and select among competing sources."""

    @pytest.mark.parametrize(("source_format", "image_mode"), [("csv", "none"), ("fcs", "none"), ("csv", "deflate")])
    def test_scientific_contract(self, tmp_path: Path, source_format: str, image_mode: str) -> None:
        """Verify exact table values, metadata order, coordinates, linkage, and lazy image composition."""
        if source_format == "csv":
            write_csv(tmp_path / "reg001_compensated.csv")
        else:
            write_fcs(tmp_path / "reg001_compensated.fcs")
        image = (
            None if image_mode == "none" else write_image(tmp_path / "stitched.tif", compressed=image_mode == "deflate")
        )
        tasks: list[str] = []

        with Callback(pretask=lambda key, *_: tasks.append(str(key))):
            result = codex(tmp_path)

        assert not tasks
        assert set(result.attrs) == {"spatialdata_io"}
        keys = {"reg001_table", "reg001_cell_circles"}
        if image is not None:
            keys.add("fullres_image")
            assert json_object(result.attrs, "spatialdata_io", "elements", "fullres_image") == {
                "acquisition_id": "flat"
            }
        assert {key for _, key, _ in result.gen_elements()} == keys

        table = result.tables["reg001_table"]
        assert table.uns["spatialdata_io_source_region"] == "1"
        assert isinstance(table.X, sparse.csr_array)
        assert not isinstance(table.X, sparse.spmatrix)
        assert table.X.has_canonical_format
        assert table.X.dtype == np.dtype(np.float32 if source_format == "fcs" else np.float64)
        np.testing.assert_array_equal(table.X.toarray(), [[0, 2], [3.25, 0], [-1.5, 5.5]])
        assert table.obs_names.tolist() == ["0", "1", "2"]
        assert table.var_names.tolist() == ["cyc002_ch001", "cyc001_ch002"]
        if source_format == "fcs":
            assert table.var["marker"].tolist() == ["CD45", "DNA"]
        assert table.obs.columns.tolist() == [
            "cell_id",
            "region",
            "tile_num",
            "x",
            "y",
            "z",
            "x_tile",
            "y_tile",
            "size",
            "tsne_x",
            "tsne_y",
            "homogeneity",
        ]
        assert table.obs["cell_id"].tolist() == [7, 2, 11]
        assert table.obs["cell_id"].dtype == np.dtype(np.uint64)
        assert table.obs["region"].tolist() == ["reg001_cell_circles"] * 3
        assert isinstance(table.obs["region"].dtype, pd.CategoricalDtype)
        assert "spatial" not in table.obsm
        assert isinstance(table.obs, pd.DataFrame)
        np.testing.assert_array_equal(table.obs[["x", "y"]].to_numpy(), [[20, 1.5], [2.5, 30], [13, 8]])
        assert get_table_keys(table) == ("reg001_cell_circles", "region", "cell_id")

        circles = result.shapes["reg001_cell_circles"]
        assert circles.index.tolist() == [7, 2, 11]
        assert circles.index.dtype == np.dtype(np.uint64)
        np.testing.assert_array_equal(circles.geometry.x, [20, 2.5, 13])
        np.testing.assert_array_equal(circles.geometry.y, [1.5, 30, 8])
        np.testing.assert_array_equal(circles["radius"], [1, 1, 1])

        transform = get_transformation(circles, to_coordinate_system="table_pixels")
        assert isinstance(transform, BaseTransformation)
        np.testing.assert_array_equal(transform.to_affine_matrix(("x", "y"), ("x", "y")), np.eye(3))

    def test_multiple_sources_require_explicit_selection(self, tmp_path: Path) -> None:
        """Require a caller selection for unrelated table exports."""
        write_csv(tmp_path / "cells.csv")
        write_fcs(tmp_path / "other.fcs")

        with pytest.raises(ReaderFormatError, match="2 candidates"):
            codex(tmp_path)

        result = codex(tmp_path, cell_table_file="other.fcs")

        assert result.tables["table"].var["marker"].tolist() == ["CD45", "DNA"]

    def test_csv_is_preferred_for_a_matching_fcs_export(self, tmp_path: Path) -> None:
        csv = tmp_path / "cells_compensated.csv"
        fcs = tmp_path / "Cells_Compensated.FCS"
        precise = 3.2500000000000004
        write_csv(csv, cell_frame().assign(cyc002_ch001=[0.0, precise, -1.5]))
        write_fcs(fcs)

        selected = codex(tmp_path, compensation="compensated").tables["table"].X
        default = codex(tmp_path).tables["table"].X
        overridden = codex(tmp_path, cell_table_file=fcs).tables["table"].X

        assert isinstance(selected, sparse.csr_array)
        assert isinstance(default, sparse.csr_array)
        assert isinstance(overridden, sparse.csr_array)
        assert selected.dtype == default.dtype == np.dtype(np.float64)
        np.testing.assert_array_equal(default.data, selected.data)
        assert selected[1, 0] == precise
        assert overridden.dtype == np.dtype(np.float32)
        assert overridden[1, 0] == np.float32(3.25)

        # A malformed preferred export must not silently switch to the lower-precision FCS.
        csv.write_text("invalid\n")
        with pytest.raises(ReaderFormatError, match="cell_id"):
            codex(tmp_path)


class TestCodexPathPolicy:
    """Discovered artifacts follow the dataset root's symlink policy."""

    @pytest.mark.parametrize("target_name", ["payload", "export_uncompensated.fcs"])
    def test_selected_link_declares_compensation_and_encoding(self, tmp_path: Path, target_name: str) -> None:
        storage = tmp_path / "storage"
        storage.mkdir()
        target = storage / target_name
        write_csv(target)
        (tmp_path / "reg001_compensated.csv").symlink_to(target)

        table = codex(tmp_path, compensation="compensated").tables["reg001_table"]

        assert table.uns["spatialdata_io_compensation"] == "compensated"
        assert table.obs["cell_id"].tolist() == [7, 2, 11]

    @pytest.mark.parametrize("kind", ["csv", "fcs"])
    def test_in_root_links_preserve_discovered_formats(self, tmp_path: Path, kind: str) -> None:
        cells = tmp_path / f"cells.{kind}"
        image = tmp_path / "stitched.tif"
        (write_csv if kind == "csv" else write_fcs)(cells)
        write_image(image)
        expected = codex(tmp_path)
        payloads = tmp_path / "payloads"
        payloads.mkdir()
        cells.symlink_to(cells.rename(payloads / "cells"))
        image.symlink_to(image.rename(payloads / "image"))

        assert_spatial_data_objects_are_identical(codex(tmp_path), expected)
        assert_spatial_data_objects_are_identical(codex(tmp_path, path_policy="relaxed"), expected)

    def test_out_of_root_symlinks_require_the_relaxed_policy(
        self, tmp_path: Path, link_outside_root: Callable[[Path], Path]
    ) -> None:
        write_csv(tmp_path / "cells.csv")
        write_image(tmp_path / "stitched.tif")
        expected = codex(tmp_path)
        link_outside_root(tmp_path / "cells.csv")
        link_outside_root(tmp_path / "stitched.tif")

        with pytest.raises(ReaderFormatError, match="path_policy='relaxed'"):
            codex(tmp_path)

        assert_spatial_data_objects_are_identical(codex(tmp_path, path_policy="relaxed"), expected)

    def test_relative_overrides_follow_the_path_policy(
        self, tmp_path: Path, link_outside_root: Callable[[Path], Path]
    ) -> None:
        write_csv(tmp_path / "first.csv")
        write_csv(tmp_path / "second.csv")
        write_image(tmp_path / "stitched.tif")
        expected = codex(tmp_path, cell_table_file="second.csv", fullres_image_file="stitched.tif")
        for name in ("second.csv", "stitched.tif"):
            link_outside_root(tmp_path / name)

        with pytest.raises(ReaderFormatError, match="path_policy='relaxed'"):
            codex(tmp_path, cell_table_file="second.csv", fullres_image_file="stitched.tif")

        relaxed = codex(
            tmp_path, cell_table_file="second.csv", fullres_image_file="stitched.tif", path_policy="relaxed"
        )
        assert_spatial_data_objects_are_identical(relaxed, expected)


class TestCodexNativeLayouts:
    """Verify discovery, optional cells, registration, and channel semantics."""

    def test_processor_markers_and_tables_across_regions(self, tmp_path: Path) -> None:
        pixels = write_processor_markers(tmp_path, "reg002")
        write_processor_markers(tmp_path, "reg001")
        write_processor_table(tmp_path, 1)
        write_processor_table(tmp_path, 2)
        write_processor_table(tmp_path, 3)
        directory = tmp_path / "processed_2019-05-01" / "stitched" / "reg002"
        (directory / "reg002_mask.tiff").touch()
        (directory / "reg002_cyc001_ch001_mask.tif").touch()
        tasks: list[str] = []

        with Callback(pretask=lambda key, *_: tasks.append(str(key))):
            result = codex(tmp_path, scale_factors=())

        assert tasks == []
        assert list(result.images) == ["reg001_fullres_image", "reg002_fullres_image"]
        assert list(result.tables) == ["reg001_table", "reg002_table", "reg003_table"]
        assert list(result.shapes) == ["reg001_cell_circles", "reg002_cell_circles", "reg003_cell_circles"]
        image = result.images["reg002_fullres_image"]
        assert isinstance(image, DataArray)
        assert image.dims == ("c", "y", "x")
        assert image.c.to_numpy().tolist() == ["DAPI", "CD45", "CD3"]
        assert image.dtype == np.dtype(np.uint16)
        np.testing.assert_array_equal(image.data.compute(), pixels)
        image_frames = get_transformation(image, get_all=True)
        assert isinstance(image_frames, dict)
        assert list(image_frames) == ["reg002_image_pixels"]
        cell_frames = get_transformation(result.shapes["reg002_cell_circles"], get_all=True)
        assert isinstance(cell_frames, dict)
        assert list(cell_frames) == ["reg002_table_pixels"]
        table = result.tables["reg002_table"]
        assert get_table_keys(table) == ("reg002_cell_circles", "region", "cell_id")
        assert table.obs["region"].tolist() == ["reg002_cell_circles"] * 3
        assert table.obs["cell_id"].tolist() == [7, 2, 11]
        assert table.var_names.tolist() == ["cyc002_ch001", "cyc001_ch002"]
        assert isinstance(table.X, sparse.csr_array)
        np.testing.assert_array_equal(table.X.data, [2, 3.25, -1.5, 5.5])

    def test_uploader_needs_explicit_montage_registration(self, tmp_path: Path) -> None:
        names = ["DAPI", "CD3", "CD45", "DAPI2", "CD8", "CD4"]
        _, pixels = write_uploader_montage(tmp_path, "reg001", labels=names)
        write_processor_table(tmp_path, 1)

        result = codex(tmp_path, table_pixel_size_um=0.4, scale_factors=())

        image = result.images["reg001_fullres_image"]
        assert isinstance(image, DataArray)
        assert image.c.to_numpy().tolist() == names
        np.testing.assert_array_equal(image.data.compute(), pixels)
        image_frames = get_transformation(image, get_all=True)
        assert isinstance(image_frames, dict)
        assert list(image_frames) == ["image_pixels"]
        cell_frames = get_transformation(result.shapes["reg001_cell_circles"], get_all=True)
        assert isinstance(cell_frames, dict)
        assert list(cell_frames) == ["global"]

        registration = Affine(np.diag([2.0, 2.0, 1.0]), input_axes=("x", "y"), output_axes=("x", "y"))
        explicit = codex(tmp_path, table_pixel_size_um=0.4, image_to_table=registration, scale_factors=())
        for data in before_and_after(result, tmp_path / "montage.zarr"):
            check_grid(data.images["reg001_fullres_image"], "image_pixels", first=(0.5, 0.5), spacing=(1, 1))
        for data in before_and_after(explicit, tmp_path / "aligned.zarr"):
            check_grid(data.images["reg001_fullres_image"], "global", first=(0.4, 0.4), spacing=(0.8, 0.8))

    def test_montages_share_sample_labels(self, tmp_path: Path, mocker: MockerFixture) -> None:
        _, third = write_uploader_montage(tmp_path, "reg003")
        _, seventh = write_uploader_montage(tmp_path, "reg007", axes="CTYX", offset=2000)
        sidecar = tmp_path / "channelNames.txt"
        sidecar.write_bytes("DAPI\r\nCD3\rF4/80\nCD3\n CD3 \nDAPI\n".encode("utf-8-sig"))
        opened = mocker.spy(type(tmp_path), "open")
        tasks: list[str] = []

        with Callback(pretask=lambda key, *_: tasks.append(str(key))):
            result = codex(tmp_path, chunks=(1, 8, 10), scale_factors=())

        assert not tasks
        assert sum(call.args[0] == sidecar for call in opened.call_args_list) == 1
        assert list(result.images) == ["reg003_fullres_image", "reg007_fullres_image"]
        for image in result.images.values():
            assert image.data.chunksize == (1, 8, 10)

        # CTYX reverses the two CD3 planes, so suffixes must follow output order.
        for data in before_and_after(result, tmp_path / "montages.zarr"):
            tc = data.images["reg003_fullres_image"]
            ct = data.images["reg007_fullres_image"]
            assert tc.c.to_numpy().tolist() == ["DAPI", "CD3", "F4/80", "CD3-1", " CD3 ", "DAPI-1"]
            assert ct.c.to_numpy().tolist() == ["DAPI", "CD3", "CD3-1", " CD3 ", "F4/80", "DAPI-1"]
            elements = json_object(data.attrs, "spatialdata_io", "elements")
            channels = json_records(json_object(elements, "reg007_fullres_image")["channels"])
            assert [ch["name"] for ch in channels] == ct.c.to_numpy().tolist()
            assert channels[2] == {"name": "CD3-1", "source_name": "CD3", "cycle": 2, "channel": 1}
            assert channels[3]["source_name"] == " CD3 "
            assert channels[5] == {"name": "DAPI-1", "source_name": "DAPI", "cycle": 3, "channel": 2}
            np.testing.assert_array_equal(tc.values, third, strict=True)
            np.testing.assert_array_equal(ct.values, seventh[[0, 3, 1, 4, 2, 5]], strict=True)

    def test_image_only_bypasses_ambiguous_tables(self, tmp_path: Path) -> None:
        write_processor_markers(tmp_path, "reg001")
        selected = write_processor_table(tmp_path, 1)
        write_processor_table(tmp_path, 1, compensation="uncompensated")

        with pytest.raises(ValueError, match="2 candidates"):
            codex(tmp_path)
        no_tables = codex(tmp_path, elements=("fullres_image",))
        assert list(no_tables.images) == ["reg001_fullres_image"]
        assert not no_tables.tables
        assert not no_tables.shapes
        explicit = codex(tmp_path, cell_table_file=selected)
        assert list(explicit.tables) == ["reg001_table"]

    def test_compensation_selects_one_signal_product_across_regions(self, tmp_path: Path) -> None:
        paired = write_processor_table(tmp_path, 1)
        write_fcs(paired.with_suffix(".fcs"))
        write_processor_table(tmp_path, 2)
        for number in (1, 2):
            raw = write_processor_table(tmp_path, number, compensation="uncompensated")
            write_csv(raw, cell_frame().assign(region=number, cyc002_ch001=[1.0, 4.0, 2.0]))
        write_processor_markers(tmp_path, "reg003")

        compensated = codex(tmp_path, compensation="compensated")
        uncompensated = codex(tmp_path, compensation="uncompensated")

        assert list(compensated.tables) == list(uncompensated.tables) == ["reg001_table", "reg002_table"]
        assert list(uncompensated.images) == ["reg003_fullres_image"]
        for name in uncompensated.tables:
            assert compensated.tables[name].uns["spatialdata_io_compensation"] == "compensated"
            assert uncompensated.tables[name].uns["spatialdata_io_compensation"] == "uncompensated"
            compensated_x = compensated.tables[name].X
            uncompensated_x = uncompensated.tables[name].X
            assert isinstance(compensated_x, sparse.csr_array)
            assert isinstance(uncompensated_x, sparse.csr_array)
            assert compensated_x.dtype == np.dtype(np.float64)
            np.testing.assert_array_equal(compensated_x.data, [2, 3.25, -1.5, 5.5])
            np.testing.assert_array_equal(uncompensated_x.data, [1, 2, 4, 2, 5.5])

    def test_missing_compensation_variant_does_not_skip_a_region(self, tmp_path: Path) -> None:
        write_processor_table(tmp_path, 1)
        write_processor_table(tmp_path, 2, compensation="uncompensated")

        with pytest.raises(ReaderFormatError, match=r"'compensated'.*reg002_uncompensated"):
            codex(tmp_path, compensation="compensated")

        selected = codex(tmp_path, regions=("reg001",), compensation="compensated")
        assert list(selected.tables) == ["reg001_table"]

    def test_uncompensated_fcs_without_images(self, tmp_path: Path) -> None:
        write_fcs(tmp_path / "reg001_uncompensated.fcs")
        (tmp_path / "reg001_compensated.csv").touch()
        (tmp_path / "reg001.qptiff").touch()

        linked = codex(tmp_path, elements=("table", "cell_circles"), compensation="uncompensated")
        circles = codex(tmp_path, elements=("cell_circles",), compensation="uncompensated")

        assert not circles.tables
        assert json_object(linked.attrs, "spatialdata_io", "elements") == {
            "reg001_table": {"region_id": "reg001", "source": {"fcs_version": "3.1"}}
        }
        assert json_object(circles.attrs, "spatialdata_io", "elements") == {
            "reg001_cell_circles": {"region_id": "reg001", "source": {"region": "1", "fcs_version": "3.1"}}
        }
        for data in (linked, circles):
            assert not data.images
            assert data.shapes["reg001_cell_circles"].index.tolist() == [7, 2, 11]
        table = linked.tables["reg001_table"]
        assert table.uns["spatialdata_io_compensation"] == "uncompensated"
        assert table.uns["spatialdata_io_source_region"] == "1"
        assert isinstance(table.X, sparse.csr_array)
        np.testing.assert_array_equal(table.X.data, np.array([2, 3.25, -1.5, 5.5], dtype=np.float32), strict=True)

    def test_cim_scan_uses_its_own_calibration(self, tmp_path: Path) -> None:
        path = tmp_path / "example_reg002.qptiff"
        pixels = write_cim(path)
        (tmp_path / "example_reg002_compensated.csv").write_text("unused")
        tasks: list[str] = []
        with Callback(pretask=lambda key, *_: tasks.append(str(key))):
            result = codex(tmp_path, elements=("fullres_image",), scale_factors=())
        assert tasks == []
        assert list(result.images) == ["reg002_fullres_image"]
        assert not result.tables
        image = result.images["reg002_fullres_image"]
        assert isinstance(image, DataArray)
        assert image.c.to_numpy().tolist() == ["DAPI", "CD3"]
        np.testing.assert_array_equal(image.data.compute(), pixels)
        transform = get_transformation(image, to_coordinate_system="global")
        assert isinstance(transform, BaseTransformation)
        np.testing.assert_allclose(transform.to_affine_matrix(("x", "y"), ("x", "y")), np.diag([0.5, 0.5, 1]))

    def test_unnamed_table_needs_unambiguous_association(self, tmp_path: Path) -> None:
        write_processor_markers(tmp_path, "reg001")
        write_csv(tmp_path / "cells.csv")
        (tmp_path / "channels.csv").write_text("description")
        result = codex(tmp_path)
        assert get_table_keys(result.tables["table"]) == ("cell_circles", "region", "cell_id")
        assert result.shapes["cell_circles"].index.tolist() == [7, 2, 11]
        write_processor_markers(tmp_path, "reg002")
        with pytest.raises(ReaderFormatError, match="possible owners"):
            codex(tmp_path, regions=("reg001",))
        selected = codex(tmp_path, regions=("reg001",), cell_table_file="cells.csv")
        assert list(selected.tables) == ["table"]

    def test_flat_table_with_cim_reference(self, tmp_path: Path) -> None:
        write_cim(tmp_path / "Sample_reg001.qptiff")
        report = tmp_path / "report.csv"
        write_csv(report)
        discovered = codex(tmp_path)
        override = report.rename(tmp_path / "Sample-channels.csv")
        explicit = codex(tmp_path, cell_table_file=override.name)
        for data in (discovered, explicit):
            assert list(data.images) == ["reg001_fullres_image"]
            assert get_table_keys(data.tables["table"]) == ("cell_circles", "region", "cell_id")
            assert data.shapes["cell_circles"].index.tolist() == [7, 2, 11]

    def test_multiple_named_flat_tables_are_separate_regions(self, tmp_path: Path) -> None:
        write_csv(tmp_path / "reg001_compensated.csv")
        write_csv(tmp_path / "export_reg002_uncompensated.csv", cell_frame().assign(region="002"))

        result = codex(tmp_path)

        assert list(result.tables) == ["reg001_table", "reg002_table"]
        assert list(result.shapes) == ["reg001_cell_circles", "reg002_cell_circles"]
        assert not result.images
        assert result.tables["reg002_table"].obs["region"].tolist() == ["reg002_cell_circles"] * 3

    def test_cim_reads_only_the_selected_variant(self, tmp_path: Path) -> None:
        standard = tmp_path / "example_reg002.qptiff"
        extended = tmp_path / "example_reg002.er.qptiff"
        # A stale companion must be irrelevant to the extended-range read.
        write_csv(tmp_path / "example_reg002_compensated.csv", cell_frame().assign(region=2))
        standard.mkdir()
        pixels = write_cim(extended)
        result = codex(tmp_path)
        image = result.images["reg002_fullres_image"]
        assert isinstance(image, DataArray)
        assert image.dtype == np.dtype(np.uint16)
        np.testing.assert_array_equal(image.data.compute(), pixels)

        standard.rmdir()
        ordinary = write_cim(standard, dtype="uint8", shape=(16, 32))
        for selected in (
            codex(standard, cell_table_file="example_reg002_compensated.csv"),
            codex(tmp_path, fullres_image_file=standard.name),
        ):
            image = selected.images["reg002_fullres_image"]
            assert isinstance(image, DataArray)
            assert image.dtype == np.dtype(np.uint8)
            np.testing.assert_array_equal(image.data.compute(), ordinary)

    def test_cim_region_selection_defers_path_validation(self, tmp_path: Path) -> None:
        write_cim(tmp_path / "reg001.qptiff")
        write_processor_table(tmp_path, 1)
        (tmp_path / "reg002.qptiff").symlink_to(tmp_path / "missing")

        assert list(codex(tmp_path, regions=["reg001"]).images) == ["reg001_fullres_image"]
        with pytest.raises(FileNotFoundError) as caught:
            codex(tmp_path, regions=["reg002"])
        assert caught.value.filename == str(tmp_path / "reg002.qptiff")

    @pytest.mark.parametrize("software", ["Fusion 1.0.5", "Fusion 2.3.1"])
    def test_fusion_requires_an_explicit_reference_and_cells(self, tmp_path: Path, software: str) -> None:
        path = tmp_path / "Slide_Scan1.qptiff"
        pixels = write_qptiff(path, software=software)
        table = tmp_path / "reg007_compensated.csv"
        write_csv(table, cell_frame().assign(region="007"))

        with pytest.raises(ReaderFormatError, match="fullres_image_file"):
            codex(path, cell_table_file=table)
        with pytest.raises(ReaderFormatError, match="akoya_qptiff"):
            codex(tmp_path, elements=("fullres_image",), fullres_image_file=path.name)

        independent = codex(table, fullres_image_file=path.name)
        assert independent.tables["reg007_table"].uns["spatialdata_io_source_region"] == "007"
        assert set(independent.coordinate_systems) == {"image_um", "table_pixels"}
        np.testing.assert_array_equal(independent.images["fullres_image"].values, pixels, strict=True)

        affine = Affine(np.array([[2.0, 0, 3], [0, 3, 1], [0, 0, 1]]), input_axes=("x", "y"), output_axes=("x", "y"))
        paired = codex(
            tmp_path,
            elements=("fullres_image", "cell_circles"),
            cell_table_file=table.name,
            fullres_image_file=path.name,
            image_to_table=affine,
        )
        assert list(paired.shapes) == ["reg007_cell_circles"]
        assert not paired.tables
        for data in before_and_after(paired, tmp_path / "aligned.zarr"):
            check_grid(data.images["fullres_image"], "table_pixels", first=(4, 2.5), spacing=(2, 3))

    def test_implicit_fusion_reference_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "Sample_reg001.qptiff"
        write_qptiff(path)
        write_csv(tmp_path / "reg001_compensated.csv")
        with pytest.raises(ReaderFormatError, match="fullres_image_file"):
            codex(tmp_path)
        assert list(codex(tmp_path, fullres_image_file=path.name).images) == ["reg001_fullres_image"]

        write_qptiff(path, software="VectraPolaris 1.0")
        with pytest.raises(ReaderFormatError, match="akoya_qptiff"):
            codex(tmp_path, fullres_image_file=path.name)

    def test_native_options_need_matching_artifacts(self, tmp_path: Path) -> None:
        path = tmp_path / "reg002.qptiff"
        write_cim(path)
        affine = Affine(np.diag([2.0, 2.0, 1.0]), input_axes=("x", "y"), output_axes=("x", "y"))
        with pytest.raises(ValueError, match="data_axes and tiff_series cannot be used with a QPTIFF"):
            codex(path, tiff_series=0)
        with pytest.raises(ReaderFormatError, match="akoya_qptiff"):
            codex(path)
        image = tmp_path / "image.tif"
        write_image(image)
        with pytest.raises(ValueError, match="one selected region with both a table and an image"):
            codex(image, image_to_table=affine)
        with pytest.raises(ValueError, match="experiment_file require a CODEX cell table"):
            codex(image, table_pixel_size_um=0.5)

    @pytest.mark.parametrize(
        ("frame", "image_xy", "mask_xy"),
        [
            ("image_um", (12501.25, 25000.75), (12502.75, 25002.25)),
            ("global", (3.75, 2.625), (5.25, 4.875)),
        ],
    )
    def test_cim_and_native_cell_table_require_explicit_registration(
        self, tmp_path: Path, frame: str, image_xy: tuple[float, float], mask_xy: tuple[float, float]
    ) -> None:
        """Map mask centre (2.5, 1.5) via image (5.5, 4.5) to stage or calibrated table XY."""
        write_cim(tmp_path / "reg001.qptiff", stage_position=(1.25, 2.5))
        write_processor_table(tmp_path, 1)
        experiment = tmp_path / "experiment.json"
        experiment.write_text(json.dumps(experiment_metadata("1.7.0.6", 250)))
        tifffile.imwrite(tmp_path / "mask.tif", np.zeros((6, 8), dtype=np.uint16))
        xy = ("x", "y")
        image_to_table = Affine(np.array([[2, 0, 10], [0, 3, 6], [0, 0, 1]]), xy, xy)
        labels_to_image = Affine(np.array([[0, -1, 7], [1, 0, 2], [0, 0, 1]]), xy, xy)

        result = codex(
            tmp_path,
            elements="all",
            label_files={"reg001": "mask.tif"},
            labels_to_image={"reg001": labels_to_image},
            image_to_table=image_to_table if frame == "global" else None,
            experiment_file=experiment,
            scale_factors=(),
        )
        # Both grids must be independent of subsequent caller edits.
        image_to_table.matrix[0, 2] = 100
        labels_to_image.matrix[1, 2] = 200

        for data in before_and_after(result, tmp_path / "cells.zarr"):
            record = json_object(data.attrs, "spatialdata_io")
            assert json_object(record, "dataset", "source", "experiment") == {"version": "1.7.0.6"}
            grid = json_object(record, "acquisitions", "reg001")
            assert grid["frame"] == frame
            assert grid["units"] == "micrometer"
            assert grid["spacing_xy_um"] == [0.5, 0.5]
            assert json_object(grid, "source")["stage_position_um"] == [12500, 25000]
            if frame == "global":
                assert grid["image_to_table"] == [[2, 0, 10], [0, 3, 6], [0, 0, 1]]
            else:
                assert "image_to_table" not in grid
            elements = json_object(record, "elements")
            assert json_object(elements, "reg001_fullres_image", "source")["description_version"] == "5"
            assert json_object(elements, "reg001_cell_labels")["labels_to_image"] == [[0, -1, 7], [1, 0, 2], [0, 0, 1]]

            image = data.images["reg001_fullres_image"]
            mask = data.labels["reg001_cell_labels"]
            assert isinstance(image, DataArray)
            assert isinstance(mask, DataArray)
            check_pixels(image, frame, [[2, 1]], [image_xy])
            check_pixels(mask, frame, [[2, 1]], [mask_xy])

    def test_only_independent_scans_warn_about_missing_spacing(self, tmp_path: Path) -> None:
        write_cim(tmp_path / "reg001.qptiff", resolution_unit="INCH")
        write_processor_table(tmp_path, 1)
        with pytest.warns(UserWarning, match="missing measured QPTIFF spacing"):
            separate = codex(tmp_path, table_pixel_size_um=0.25)
        assert set(separate.coordinate_systems) == {"image_pixels", "global"}

        xy = ("x", "y")
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*missing measured QPTIFF spacing")
            aligned = codex(tmp_path, table_pixel_size_um=0.25, image_to_table=Affine(np.eye(3), xy, xy))
        check_grid(aligned.images["reg001_fullres_image"], "global", first=(0.125, 0.125), spacing=(0.25, 0.25))

    def test_selected_native_table_verifies_declared_region(self, tmp_path: Path) -> None:
        write_processor_markers(tmp_path, "reg001")
        table = write_processor_table(tmp_path, 2)

        with pytest.raises(ReaderFormatError, match="a cell table for selected region 'reg001'"):
            codex(tmp_path, regions=("reg001",), cell_table_file=table)

    def test_native_table_only_calibration_keeps_regional_origins(self, tmp_path: Path) -> None:
        for region in (2, 1):
            write_processor_table(tmp_path, region)
        result = codex(tmp_path, table_pixel_size_um=0.4, regions=("reg002", "reg001"))
        assert list(result.tables) == ["reg002_table", "reg001_table"]
        assert list(result.shapes) == ["reg002_cell_circles", "reg001_cell_circles"]
        assert not result.images
        for data in before_and_after(result, tmp_path / "tables.zarr"):
            for region in ("reg001", "reg002"):
                frame = f"{region}_table_um"
                element = data.shapes[f"{region}_cell_circles"]
                xy = np.column_stack((element.geometry.x, element.geometry.y))
                expected = [[8, 0.6], [1, 12], [5.2, 3.2]]
                check_mapping(get_transformation(element, frame), xy, expected)
                table = data.tables[f"{region}_table"]
                assert table.uns[POSITIONS_KEY]["coordinates"]["spatial"]["frame"] == frame
                np.testing.assert_allclose(numeric_array(table.obsm["spatial"]), expected)


@pytest.mark.parametrize("unit", ["um", "pixels"])
def test_independent_scan_and_table_frames_cannot_collide(tmp_path: Path, unit: str) -> None:
    for number, stem in enumerate(("Slide", "Slide_table"), 1):
        folder = tmp_path / "stitched" / f"reg{number:03}"
        folder.mkdir(parents=True)
        write_cim(folder / f"{stem}.qptiff", slide_id=stem, resolution_unit="CENTIMETER" if unit == "um" else "INCH")
        write_processor_table(tmp_path, number)

    if unit == "um":
        result = codex(tmp_path, table_pixel_size_um=0.5)
    else:
        with pytest.warns(UserWarning, match="missing measured QPTIFF spacing"):
            result = codex(tmp_path)

    for data in before_and_after(result, tmp_path / "separate.zarr"):
        assert len(data.coordinate_systems) == 4
        for number, stem in enumerate(("Slide", "Slide_table"), 1):
            image = data.images[f"scan_{number:03}_fullres_image"]
            circles = data.shapes[f"reg{number:03}_cell_circles"]
            assert set(get_transformation(image, get_all=True)) == {f"{stem}_image_{unit}"}
            assert set(get_transformation(circles, get_all=True)) == {f"{stem}_table_{unit}"}


def test_cim_ranks_and_product_subsets(tmp_path: Path) -> None:
    first = "Patient A_Scan1"
    second = "Patient A_Scan2"
    folder = tmp_path / "stitched" / "reg017"
    folder.mkdir(parents=True)
    write_cim(folder / f"{first}.qptiff")
    write_cim(tmp_path / "Patient_reg004.qptiff")
    write_processor_table(tmp_path, 4)
    single = codex(tmp_path)
    assert set(single.images) == {"reg004_fullres_image", "fullres_image"}
    assert json_object(single.attrs, "spatialdata_io", "elements", "fullres_image")["acquisition_id"] == "scan_001"
    standard = folder / f"{second}.qptiff"
    write_cim(standard, dtype="uint8")
    write_cim(folder / f"{second}.er.qptiff")
    tifffile.imwrite(tmp_path / "mask.tif", np.ones((32, 48), np.uint16))
    masks = {second: "mask.tif"}
    result = codex(
        tmp_path,
        elements=("fullres_image", "cell_labels"),
        regions=(second,),
        label_files=masks,
        fullres_image_file=standard.relative_to(tmp_path),
    )
    assert list(result.images) == ["scan_002_fullres_image"]
    assert result.images["scan_002_fullres_image"].dtype == np.uint8
    assert list(result.labels) == ["scan_002_cell_labels"]
    source = json_object(result.attrs, "spatialdata_io", "acquisitions", "scan_002", "source")
    assert source["scan_stem"] == second
    assert source["reference_encoding"] == "ordinary"
    assert "reference" not in source
    labels = codex(tmp_path, elements=("cell_labels",), label_files=masks)
    assert list(labels.labels) == ["scan_002_cell_labels"]
    record = json_object(labels.attrs, "spatialdata_io")
    assert set(json_object(record, "elements")) == {"scan_002_cell_labels"}
    grid = json_object(record, "acquisitions", "scan_002", "source")
    assert grid["reference_encoding"] == "extended"
    assert json_object(grid, "reference")["description_version"] == "5"
    with pytest.raises(ReaderFormatError, match="akoya_qptiff"):
        codex(standard)
    images = codex(tmp_path, regions=(second, first)).images
    assert list(images) == ["scan_002_fullres_image", "scan_001_fullres_image"]
    assert images["scan_002_fullres_image"].dtype == np.uint16


def test_cim_numeric_population_requires_binding(tmp_path: Path) -> None:
    scan = tmp_path / "Slide_Scan1.qptiff"
    write_cim(scan)
    write_fcs(tmp_path / "cells.fcs")
    with pytest.raises(ReaderFormatError, match="Slide_Scan1"):
        codex(tmp_path)
    result = codex(scan, cell_table_file="cells.fcs", elements=("fullres_image", "cell_circles"))
    assert not result.tables
    assert result.shapes["cell_circles"].index.tolist() == [7, 2, 11]
    assert json_object(result.attrs, "spatialdata_io", "elements", "cell_circles") == {
        "source": {"region": "1", "fcs_version": "3.1"}
    }
    directory = codex(tmp_path, cell_table_file="cells.fcs", fullres_image_file=scan.name)
    assert directory.tables["table"].uns["spatialdata_io_source_region"] == "1"


def test_explicit_scan_and_numbered_population(tmp_path: Path) -> None:
    scan = tmp_path / "Slide_Scan1.qptiff"
    write_cim(scan)
    table = tmp_path / "reg012_compensated.csv"
    write_csv(table, cell_frame().assign(region="012"))

    with pytest.raises(ReaderFormatError, match="akoya_qptiff"):
        codex(tmp_path)
    for result in (
        codex(scan, cell_table_file=table.name),
        codex(table, fullres_image_file=scan.name),
        codex(tmp_path, cell_table_file=table.name, fullres_image_file=scan.name),
    ):
        assert list(result.images) == ["fullres_image"]
        assert result.tables["reg012_table"].uns["spatialdata_io_source_region"] == "012"
        assert set(result.coordinate_systems) == {"table_pixels", "image_um"}

    write_csv(table, cell_frame().assign(region="13"))
    for root in (scan, tmp_path):
        with pytest.raises(ReaderFormatError, match="reg012"):
            codex(root, cell_table_file=table, fullres_image_file=scan if root == tmp_path else None)


def test_all_available_products(tmp_path: Path) -> None:
    root = tmp_path / "input"
    root.mkdir()
    write_processor_markers(root, "reg001")
    write_processor_table(root, 1)
    expected = codex(root, elements=("table", "cell_circles", "fullres_image"))
    check_all_products("codex", root, tmp_path / "available.zarr", expected)


def test_all_mapped_masks(tmp_path: Path) -> None:
    write_processor_markers(tmp_path, "reg001")
    write_processor_markers(tmp_path, "reg002")
    write_processor_table(tmp_path, 1)
    tifffile.imwrite(tmp_path / "mask.tif", np.zeros((32, 40), dtype=np.uint16))

    result = codex(tmp_path, elements="all", label_files={"reg001": "mask.tif"})
    assert list(result.images) == ["reg001_fullres_image", "reg002_fullres_image"]
    assert list(result.labels) == ["reg001_cell_labels"]
    assert list(result.shapes) == ["reg001_cell_circles"]
    assert list(result.tables) == ["reg001_table"]
    assert get_table_keys(result.tables["reg001_table"])[0] == "reg001_cell_circles"


def test_docstring_codex(tmp_path: Path, run_docstring: RunDocstring) -> None:
    write_processor_table(tmp_path / "run", 1)
    run_docstring(codex)
