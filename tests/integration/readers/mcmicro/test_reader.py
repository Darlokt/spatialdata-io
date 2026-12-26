"""Preserve valid MCMICRO values while testing explicit scientific corrections."""

from __future__ import annotations

import csv
import pickle
import shutil
from typing import TYPE_CHECKING, Literal

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import tifffile
from anndata.tests.helpers import assert_equal
from click.testing import CliRunner
from dask.callbacks import Callback
from scipy import sparse
from spatialdata import get_centroids, read_zarr
from spatialdata.models import get_table_keys
from spatialdata.testing import assert_spatial_data_objects_are_identical
from spatialdata.transformations import Identity, get_transformation
from xarray import DataTree

from spatialdata_io._cli.commands.mcmicro import mcmicro_command
from spatialdata_io._positions import POSITIONS_KEY
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.image.tiff import read as tiff_reader
from spatialdata_io.readers.mcmicro import mcmicro
from tests._assertions import json_object, json_records
from tests.integration._coordinates import before_and_after, check_grid
from tests.integration._elements import check_all_products
from tests.integration.readers.mcmicro._fixtures import (
    _analytic_dataset,
    _calibrate,
    _write_large_ids,
    write_mcmicro_dataset,
    write_pipeline,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from anndata import AnnData
    from pytest_mock import MockerFixture
    from spatialdata import SpatialData

    from tests.integration._docstrings import RunDocstring


def _expression(table: AnnData) -> sparse.csr_array:
    """Narrow AnnData's broad expression union to the reader's sparse contract."""
    assert isinstance(table.X, sparse.csr_array)
    return table.X


def _frames(result: SpatialData, name: str) -> dict[str, object]:
    """Return every coordinate system of one image or labels element."""
    element = result.images[name] if name in result.images else result.labels[name]
    frames = get_transformation(element, get_all=True)
    assert isinstance(frames, dict)
    return dict(frames)


class TestMcmicro:
    """Check native values, identities, feature order and persisted measurements."""

    def test_wsi_values(self, tmp_path: Path) -> None:
        fixture = write_mcmicro_dataset(tmp_path)
        with pytest.warns(UserWarning, match="mcmicro.*incomplete.*pixels"):
            result = mcmicro(fixture.root)

        assert list(result.images) == ["registered_image"]
        assert list(result.labels) == ["mccellpose_cell_labels"]
        assert list(result.tables) == ["table"]

        image = result.images["registered_image"]
        assert image.dims == ("c", "y", "x")
        assert image.shape == (2, 64, 80)
        assert image.dtype == np.dtype(np.uint16)
        assert image.coords["c"].to_numpy().tolist() == ["CD3", "DAPI"]
        np.testing.assert_array_equal(image.data[:, :1, :2].compute(), [[[0, 1]], [[5120, 5121]]])
        # Without OME sizes the image is in pixels, so it is not placed in the micrometre frame "global".
        assert _frames(result, "registered_image") == {"image_pixels": Identity()}
        assert _frames(result, "mccellpose_cell_labels") == {"image_pixels": Identity()}

        labels = result.labels["mccellpose_cell_labels"]
        assert labels.dims == ("y", "x")
        assert labels.dtype == np.dtype(np.uint32)
        np.testing.assert_array_equal(labels.data[2:4, 2:4].compute(), np.ones((2, 2), dtype=np.uint32))

        table = result.tables["table"]
        np.testing.assert_array_equal(_expression(table).toarray(), [[10.125, 30.125], [20.5, 40.5]])
        assert table.var_names.tolist() == ["CD3", "DAPI"]
        assert table.var["marker_name"].tolist() == ["CD3", "DAPI"]
        assert table.var["cycle"].tolist() == ["1", "1"]
        assert table.obs["CellID"].tolist() == [1, 2]
        np.testing.assert_array_equal(table.obsm["spatial_pixels"], [[3.5, 3], [75.5, 60]])
        # MCQuant defines no "custom_note", "area" or suffixed intensity fields: they stay exact text.
        assert table.obs["custom_note"].tolist() == ["first", "second"]
        assert table.obs["area"].tolist() == ["12.0", "12.0"]
        assert table.obs["CD3_intensity_max"].tolist() == ["100.0", "200.0"]
        assert get_table_keys(table) == ("mccellpose_cell_labels", "region", "CellID")

    def test_tma_values(self, tmp_path: Path) -> None:
        fixture = write_mcmicro_dataset(tmp_path, mode="tma")
        result = mcmicro(fixture.root)

        assert list(result.images) == ["registered_image", "core_1_image", "core_2_image"]
        assert set(result.labels) == {
            "core_1_tissue_mask",
            "core_2_tissue_mask",
            "core_1_mccellpose_cell_labels",
            "core_2_mccellpose_cell_labels",
        }
        assert result.images["registered_image"].shape == (2, 64, 80)
        assert result.images["core_1_image"].shape == (2, 30, 40)
        assert result.images["core_2_image"].shape == (2, 21, 31)
        assert result.labels["core_1_tissue_mask"].shape == (3, 4)
        assert result.labels["core_2_tissue_mask"].shape == (2, 3)

        elements = json_object(result.attrs, "spatialdata_io", "elements")
        first = json_records(json_object(elements, "core_1_image")["channels"])
        second = json_records(json_object(elements, "core_2_image")["channels"])
        json_object(first[0], "source")["cycle"] = "edited"
        assert json_object(second[0], "source") == {"cycle": "1", "channel_number": "1"}

        np.testing.assert_array_equal(
            result.images["core_2_image"].data[:, :1, :2].compute(), [[[2000, 2001]], [[2651, 2652]]]
        )

        table = result.tables["table"]
        assert table.obs_names.tolist() == ["0", "1", "2", "3"]
        assert (
            table.obs["region"].tolist()
            == ["core_1_mccellpose_cell_labels"] * 2 + ["core_2_mccellpose_cell_labels"] * 2
        )
        assert table.obs["CellID"].tolist() == [1, 2, 1, 2]
        np.testing.assert_array_equal(_expression(table).toarray(), [[10.125, 30.125], [20.5, 40.5]] * 2)
        assert get_table_keys(table) == (
            ["core_1_mccellpose_cell_labels", "core_2_mccellpose_cell_labels"],
            "region",
            "CellID",
        )

    @pytest.mark.parametrize("mode", ["wsi", "tma"])
    def test_csv_roles_and_panel_order(self, tmp_path: Path, mode: Literal["wsi", "tma"]) -> None:
        """Reordered source columns keep panel order, nullable morphology and literal annotations."""
        fixture = write_mcmicro_dataset(tmp_path, mode=mode, duplicate_markers=True)
        panel = fixture.root / "markers.csv"
        panel.write_text("marker_name,cycle,note\nDAPI,01,007\nCD3,other,NA\nDAPI,2,\n", encoding="utf-8")
        for sample in fixture.samples:
            source = fixture.root / "quantification" / f"{sample}--mccellpose_cell.csv"
            with source.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["note", "DAPI_2", "Y_centroid", "CellID", "Area", "CD3", "X_centroid", "DAPI_1"])
                writer.writerow(["007,NA\nNULL", "0.10000000000000002", "2.5", "1", "", "-0.25", "1.5", "0"])
                writer.writerow(["", "0", "4", "2", "12.5", "0", "3.5", "2"])

        tasks: list[object] = []
        with Callback(posttask=lambda key, *_: tasks.append(key)):
            result = mcmicro(fixture.root)

        assert tasks == []
        table = result.tables["table"]
        assert isinstance(table.obs, pd.DataFrame)
        assert table.var_names.tolist() == ["DAPI_1", "CD3", "DAPI_2"]
        assert table.var["note"].tolist() == ["007", "NA", ""]
        assert table.obs["note"].tolist() == ["007,NA\nNULL", ""] * len(fixture.samples)
        assert table.obs["CellID"].tolist() == [1, 2] * len(fixture.samples)
        assert table.obs["Area"].isna().tolist() == [True, False] * len(fixture.samples)
        assert table.obs["Area"].dropna().tolist() == [12.5] * len(fixture.samples)
        np.testing.assert_array_equal(
            _expression(table).toarray(), [[0, -0.25, float("0.10000000000000002")], [2, 0, 0]] * len(fixture.samples)
        )
        np.testing.assert_array_equal(table.obsm["spatial_pixels"], [[1.5, 2.5], [3.5, 4]] * len(fixture.samples))
        assert table.var["cycle"].tolist() == ["01", "other", "2"]
        elements = json_object(result.attrs, "spatialdata_io", "elements")
        for key, image in result.images.items():
            assert image.coords["c"].to_numpy().tolist() == table.var_names.tolist()
            assert json_object(elements, key)["channels"] == [
                {"name": "DAPI_1", "source_name": "DAPI", "marker": "DAPI", "source": {"cycle": "01"}},
                {"name": "CD3", "source_name": "CD3", "marker": "CD3"},
                {"name": "DAPI_2", "source_name": "DAPI", "marker": "DAPI", "source": {"cycle": "2"}},
            ]

    @pytest.mark.parametrize(("mode", "largest"), [("wsi", 2**63 - 1), ("tma", 2**64 - 1)])
    def test_large_label_ids_remain_exact_without_pixel_tasks(
        self, tmp_path: Path, mode: Literal["wsi", "tma"], largest: int
    ) -> None:
        """IDs above float precision retain source values through public linkage to uint64 labels."""
        fixture = write_mcmicro_dataset(tmp_path, mode=mode)
        identifiers = (2**53 + 1, largest)
        _write_large_ids(fixture, identifiers)

        tasks: list[object] = []
        with Callback(posttask=lambda key, *_: tasks.append(key)):
            result = mcmicro(fixture.root)

        assert tasks == []
        assert result.tables["table"].obs["CellID"].tolist() == list(identifiers) * len(fixture.samples)
        for name, labels in result.labels.items():
            if name.endswith("_labels"):
                assert labels.dtype == np.dtype(np.uint64)

    @pytest.mark.parametrize(("mode", "storage"), [("wsi", "h5ad"), ("tma", "zarr")])
    def test_full_uint64_linkage_persists(self, tmp_path: Path, mode: Literal["wsi", "tma"], storage: str) -> None:
        fixture = write_mcmicro_dataset(tmp_path / "run", mode=mode)
        identifiers = (2**63, 2**64 - 1)
        _write_large_ids(fixture, identifiers)
        result = mcmicro(fixture.root)
        table = result.tables["table"]
        destination = tmp_path / f"roundtrip.{storage}"
        if storage == "h5ad":
            table.write_h5ad(destination)
            restored = ad.read_h5ad(destination)
        else:
            result.write(destination)
            stored = read_zarr(destination)
            restored = stored.tables["table"]
            for name, labels in stored.labels.items():
                if name.endswith("_labels"):
                    assert labels.dtype == np.dtype(np.uint64)

        assert restored.obs["CellID"].dtype == np.dtype(np.uint64)
        assert restored.obs["CellID"].tolist() == list(identifiers) * len(fixture.samples)
        actual_linkage, expected_linkage = get_table_keys(restored), get_table_keys(table)
        np.testing.assert_array_equal(actual_linkage[0], expected_linkage[0])
        assert actual_linkage[1:] == expected_linkage[1:]
        assert restored.var_names.tolist() == table.var_names.tolist()
        np.testing.assert_array_equal(restored.obsm["spatial_pixels"], table.obsm["spatial_pixels"])
        actual = restored.X
        assert isinstance(actual, sparse.csr_array | sparse.csr_matrix)
        expected = _expression(table)
        np.testing.assert_array_equal(actual.data, expected.data)
        np.testing.assert_array_equal(actual.indices, expected.indices)
        np.testing.assert_array_equal(actual.indptr, expected.indptr)


class TestMcmicroPositions:
    def test_independent_mcquant_regionprops_origin(self, tmp_path: Path) -> None:
        native = _analytic_dataset(tmp_path)
        result = mcmicro(tmp_path)
        table = result.tables["table"]
        np.testing.assert_array_equal(table.obsm["spatial_pixels"], native)
        np.testing.assert_array_equal(table.obsm["spatial"], (native + 0.5) * [2, 3])
        np.testing.assert_array_equal(table.obs["Area"], [3, 1, 6])
        np.testing.assert_array_equal(table.obs["Orientation"], [0.125, -0.25, np.nan])
        np.testing.assert_array_equal(table.obs["MajorAxisLength"], [2, 0, 4])
        np.testing.assert_array_equal(table.obs["Eccentricity"], [0, 0.5, 1])
        element = result.labels["mccellpose_cell_labels"]
        np.testing.assert_array_equal(element.coords["x"], np.arange(80) + 0.5)
        np.testing.assert_array_equal(element.coords["y"], np.arange(64) + 0.5)
        independent = get_centroids(element, coordinate_system="global").compute()
        matched = independent.loc[[11, 2, 7], ["x", "y"]].to_numpy()
        np.testing.assert_allclose(matched, [[53 / 3, 37 / 2], [5, 4.5], [11, 12]], rtol=0, atol=4e-15)
        np.testing.assert_allclose((native + 0.5) * [2, 3], matched, rtol=0, atol=4e-15)

    def test_multiple_methods_share_their_core_frame(self, tmp_path: Path) -> None:
        write_mcmicro_dataset(tmp_path, mode="tma", multiple_methods=True)
        _calibrate(tmp_path / "registration/sample_part_7.ome.tif", (2.0, 3.0))
        result = mcmicro(tmp_path, elements=("table",), core_ids=(2, 1))
        table = result.tables["table"]
        regions = json_object(result.attrs, "spatialdata_io", "elements")
        expected = [
            "core_1_mccellpose_cell_labels",
            "core_1_unmicst_cell_labels",
            "core_2_mccellpose_cell_labels",
            "core_2_unmicst_cell_labels",
        ]
        assert set(regions) == set(expected)
        assert table.obs["region"].tolist() == [key for key in expected for _ in range(2)]
        assert table.obs["spatial_frame"].tolist() == ["core_1"] * 4 + ["core_2"] * 4
        assert table.obs["spatial_pixel_frame"].tolist() == (
            ["core_1_regionprops_indices"] * 4 + ["core_2_regionprops_indices"] * 4
        )
        np.testing.assert_array_equal(table.obsm["spatial"][1::2], [[72, 79.5]] * 2 + [[54, 52.5]] * 2)
        assert json_object(regions, "core_2_unmicst_cell_labels") == {
            "method": "unmicst",
            "source": {"mask": "cell.ome.tif", "product": "cell"},
            "compartment": "unknown",
            "grid_role": "core_image",
            "core_id": "2",
            "parent_grid_role": "registered_image",
        }

    @pytest.mark.parametrize("storage", ["h5ad", "anndata_zarr", "spatialdata_zarr"])
    def test_physical_and_native_positions_persist(self, tmp_path: Path, storage: str) -> None:
        root = tmp_path / "input"
        write_mcmicro_dataset(root, mode="tma", multiple_methods=True)
        _calibrate(root / "registration/sample_part_7.ome.tif", (2.0, 3.0))
        result = mcmicro(root)
        table = result.tables["table"]
        path = tmp_path / storage
        if storage == "h5ad":
            table.write_h5ad(path)
            restored = ad.read_h5ad(path)
        elif storage == "anndata_zarr":
            table.write_zarr(path)
            restored = ad.read_zarr(path)
        else:
            result.write(path)
            restored = read_zarr(path).tables["table"]
        assert isinstance(restored.obs, pd.DataFrame)
        assert isinstance(table.obs, pd.DataFrame)
        for key in ("spatial", "spatial_pixels"):
            np.testing.assert_array_equal(restored.obsm[key], table.obsm[key], strict=True)
        assert_equal(restored.uns[POSITIONS_KEY], table.uns[POSITIONS_KEY], exact=True)
        for name in ("spatial_frame", "spatial_pixel_frame", "region"):
            pd.testing.assert_series_equal(restored.obs[name], table.obs[name], check_exact=True)
        for number, selection in enumerate(([6, 0, 3], np.asarray([True, False] * 4), np.empty(0, dtype=np.int64))):
            selected = restored[selection].copy()
            for key in ("spatial", "spatial_pixels"):
                np.testing.assert_array_equal(selected.obsm[key], table.obsm[key][selection], strict=True)
            assert_equal(selected.uns[POSITIONS_KEY], table.uns[POSITIONS_KEY], exact=True)
            selected.write_h5ad(tmp_path / f"slice-{number}.h5ad")
            sliced = ad.read_h5ad(tmp_path / f"slice-{number}.h5ad")
            assert_equal(sliced.obsm, selected.obsm, exact=True)
            assert_equal(sliced.uns[POSITIONS_KEY], selected.uns[POSITIONS_KEY], exact=True)

    def test_label_metadata_does_not_complete_partial_source_image(self, tmp_path: Path) -> None:
        write_mcmicro_dataset(tmp_path)
        _calibrate(tmp_path / "registration" / "sample_part_7.ome.tif", (2.0, None))
        _calibrate(tmp_path / "segmentation" / "mccellpose-sample_part_7" / "cell.ome.tif", (2.0, 3.0))
        table = mcmicro(tmp_path).tables["table"]
        assert "spatial" not in table.obsm
        np.testing.assert_array_equal(table.obsm["spatial_pixels"], [[3.5, 3], [75.5, 60]])

    def test_graphs_serialize_and_pyramids_stay_lazy(self, tmp_path: Path) -> None:
        fixture = write_mcmicro_dataset(tmp_path, mode="tma")
        result = mcmicro(fixture.root, scale_factors=(2,), chunks=(1, 8, 8))
        image = result.images["core_1_image"]
        assert isinstance(image, DataTree)
        data = image["scale0"]["image"].data
        assert data.chunks[1:] == ((8, 8, 8, 6), (8, 8, 8, 8, 8))
        restored = pickle.loads(pickle.dumps(data))  # noqa: S301, RUF100 - Only deserialize this test's own graph.
        np.testing.assert_array_equal(restored.compute(), data.compute())


class TestMcmicroPathPolicy:
    """Discovered artifacts follow the dataset root's symlink policy."""

    def test_out_of_root_symlinks_require_the_relaxed_policy(
        self, tmp_path: Path, link_outside_root: Callable[[Path], Path]
    ) -> None:
        fixture = write_mcmicro_dataset(tmp_path)
        expected = mcmicro(fixture.root)
        link_outside_root(fixture.root / "markers.csv")
        link_outside_root(fixture.root / "registration" / "sample_part_7.ome.tif")

        with pytest.raises(ReaderFormatError, match="path_policy='relaxed'"):
            mcmicro(fixture.root)

        assert_spatial_data_objects_are_identical(mcmicro(fixture.root, path_policy="relaxed"), expected)


@pytest.mark.parametrize(("nf", "tma"), [(True, False), (True, True), (False, True), (False, False)])
def test_corrected_grid_and_retained_markers(tmp_path: Path, *, nf: bool, tma: bool) -> None:
    root = tmp_path / "run"
    write_pipeline(root, nf=nf, tma=tma, corrected=True)
    with pytest.warns(UserWarning, match="Backsub"):
        full = mcmicro(root)
    with pytest.warns(UserWarning, match="Backsub"):
        selected = mcmicro(root, elements=("table",))

    assert not selected.images
    key = ("core_1_" if tma else "") + ("mesmer_nucleus_labels" if nf else "unmicst_cell_labels")
    assert set(selected.labels) == {key}
    metadata = json_object(full.attrs, "spatialdata_io", "elements")
    assert json_object(selected.attrs, "spatialdata_io", "elements") == {key: metadata[key]}

    retained = [("A", "1"), ("C", "3" if nf else "2")]
    panels = {
        "registered_image": [("A", "1"), ("B", "2"), ("C", "3")],
        "background_subtracted_image": retained,
    }
    if tma:
        panels["core_1_image"] = retained
        assert full.images["core_1_image"].shape == (2, 8, 10)
        assert _frames(full, "core_1_tissue_mask") == {"core_1_mask_pixels": Identity()}
    assert_equal(selected.tables["table"], full.tables["table"], exact=True)

    full.write(tmp_path / "store.zarr")
    shutil.rmtree(root)
    reopened = read_zarr(tmp_path / "store.zarr")
    for result in (full, reopened):
        table = result.tables["table"]
        assert table.var_names.tolist() == ["A", "C"]
        assert table.var["channel_number"].tolist() == [number for _, number in retained]
        values = table.X
        assert isinstance(values, sparse.csr_array | sparse.csr_matrix)
        np.testing.assert_array_equal(values.data, np.array([33.5, 513.5]) + (41 if tma else 0))
        assert get_table_keys(table) == (key, "region", "CellID")
        np.testing.assert_allclose(np.asarray(table.obsm["spatial"]), [[1.6, 1.6]])

        elements = json_object(result.attrs, "spatialdata_io", "elements")
        assert set(result.images) == set(panels)
        assert set(elements) == panels.keys() | result.labels.keys()
        # Registration declares 0.4 by 0.8 µm. Backsub repeats X for Y and the crop has no scale.
        for name, expected in panels.items():
            image = result.images[name]
            assert image.c.to_numpy().tolist() == [marker for marker, _ in expected]
            channels = json_records(json_object(elements, name)["channels"])
            assert [(ch["name"], json_object(ch, "source")["channel_number"]) for ch in channels] == expected
            frame = "core_1" if name == "core_1_image" else "global"
            check_grid(image, frame, first=(0.2, 0.4), spacing=(0.4, 0.8))
        check_grid(result.labels[key], "core_1" if tma else "global", first=(0.2, 0.4), spacing=(0.4, 0.8))

        mask = json_object(elements, key)
        assert mask["compartment"] == "nucleus"
        assert mask["grid_role"] == ("core_image" if tma else "background_subtracted_image")
        if tma:
            check_grid(result.labels["core_1_tissue_mask"], "core_1_mask_pixels", first=(0.5, 0.5), spacing=(1, 1))
            for product in (mask, json_object(elements, "core_1_image")):
                assert product["core_id"] == "1"
                assert product["parent_grid_role"] == "background_subtracted_image"


@pytest.mark.parametrize("spacing", [(650.0, "nm"), None])
def test_backsub_rewrites_units_or_fills_missing_size(tmp_path: Path, spacing: tuple[float, str] | None) -> None:
    write_pipeline(tmp_path, corrected=True, spacing=spacing)
    with pytest.warns(UserWarning, match="Backsub"):
        result = mcmicro(tmp_path, elements=("background_subtracted_image", "table"))
    if spacing:
        np.testing.assert_allclose(np.asarray(result.tables["table"].obsm["spatial"]), [[2.6, 1.6]])
    else:
        assert "spatial" not in result.tables["table"].obsm
        assert set(result.coordinate_systems) == {"image_pixels"}


def test_uncalibrated_cores_and_independent_mask(tmp_path: Path) -> None:
    root = tmp_path / "run"
    write_pipeline(root, corrected=True, tma=True, spacing=None)
    _calibrate(root / "tma_dearray/masks/1_mask.tif", (4, 6))
    with pytest.warns(UserWarning, match="Backsub"):
        data = mcmicro(root)
    for result in before_and_after(data, tmp_path / "cores.zarr"):
        for name in ("registered_image", "background_subtracted_image"):
            check_grid(result.images[name], "tma_map_pixels", first=(0.5, 0.5), spacing=(1, 1))
        for raster in (result.images["core_1_image"], result.labels["core_1_mesmer_nucleus_labels"]):
            check_grid(raster, "core_1_pixels", first=(0.5, 0.5), spacing=(1, 1))
        check_grid(result.labels["core_1_tissue_mask"], "core_1_mask", first=(2, 3), spacing=(4, 6))
        table = result.tables["table"]
        assert "spatial" not in table.obsm
        np.testing.assert_array_equal(table.obsm["spatial_pixels"], [[3.5, 1.5]])


def test_corrected_only_detects_swapped_sheet_and_grid(tmp_path: Path) -> None:
    write_pipeline(tmp_path, corrected=True)
    (tmp_path / "prelude/markers_markersheet_mqc.tsv").unlink()
    with pytest.warns(UserWarning, match="Backsub"):
        result = mcmicro(tmp_path, elements=("background_subtracted_image",))
    elements = json_object(result.attrs, "spatialdata_io", "elements")
    assert set(elements) == {"background_subtracted_image"}
    channels = json_records(json_object(elements, "background_subtracted_image")["channels"])
    assert [channel["name"] for channel in channels] == ["A", "C"]

    sheet = tmp_path / "backsub/patient-2_backsub.csv"
    # The numbers remain valid. Only the TIFF's channel names expose the swap.
    sheet.write_text("marker_name,channel_number,cycle_number\nC,1,1\nA,3,1\n")
    with pytest.warns(UserWarning, match="Backsub"), pytest.raises(ReaderFormatError, match="channel names"):
        mcmicro(tmp_path, elements=("background_subtracted_image",))
    _calibrate(tmp_path / "backsub/patient-2_backsub.ome.tif", (0.4, 0.9))
    with pytest.raises(ReaderFormatError, match="calibration"):
        mcmicro(tmp_path, elements=("segmentations",))


def test_unmeasured_and_empty_peers(tmp_path: Path) -> None:
    write_mcmicro_dataset(tmp_path, mode="tma")
    empty = tmp_path / "quantification/2--mccellpose_cell.csv"
    header = empty.read_text().splitlines()[0]
    empty.write_text(header + "\n")
    result = mcmicro(tmp_path, elements=("table",), scale_factors=(24,))
    assert set(result.labels) == {"core_1_mccellpose_cell_labels"}
    assert set(json_object(result.attrs, "spatialdata_io", "elements")) == set(result.labels)
    with pytest.raises(ValueError, match="exceed"):
        mcmicro(tmp_path, elements=("table", "segmentations"), scale_factors=(24,))
    both = mcmicro(tmp_path, elements=("table", "segmentations"))
    assert set(both.labels) == {"core_1_mccellpose_cell_labels", "core_2_mccellpose_cell_labels"}
    assert get_table_keys(both.tables["table"])[0] == "core_1_mccellpose_cell_labels"
    with pytest.raises(ReaderFormatError, match="empty measurements"):
        mcmicro(tmp_path, elements=("table",), core_ids=(1, 2))
    empty.write_text(header + ",extra\n")
    with pytest.raises(ReaderFormatError, match="schema"):
        mcmicro(tmp_path, elements=("table",))
    empty.unlink()
    assert not mcmicro(tmp_path, core_ids=(2,)).tables
    with pytest.raises(ReaderFormatError, match="empty table"):
        mcmicro(tmp_path, elements=("table",), core_ids=(1, 2))


def test_s3_products_keep_independent_regions(tmp_path: Path) -> None:
    root = tmp_path / "run"
    write_pipeline(root, nf=False)
    directory = root / "segmentation/unmicst-patient-2"
    csv = root / "quantification/patient-2--unmicst_cell.csv"
    for product in ("nuclei", "cellRing", "cyto", "cytoRing", "nucleiRing"):
        shutil.copy(directory / "cell.ome.tif", directory / f"{product}.ome.tif")
        shutil.copy(csv, csv.with_name(f"patient-2--unmicst_{product}.csv"))
        if product == "nuclei":
            paired = mcmicro(root)
            assert paired.tables["table"].obs["region"].tolist() == ["unmicst_cell_labels", "unmicst_nucleus_labels"]
            records = json_object(paired.attrs, "spatialdata_io", "elements")
            assert {json_object(records, key)["compartment"] for key in paired.labels} == {"nucleus"}
            assert json_object(records, "unmicst_cell_labels", "source")["product"] == "cell"
    (root / "qc/params.yml").write_text(
        "workflow: {tma: false}\noptions: {s3seg: '--segmentCytoplasm segmentCytoplasm'}"
    )
    result = mcmicro(root, elements=("segmentations",))
    assert not result.tables
    result.write(tmp_path / "s3.zarr")
    restored = read_zarr(tmp_path / "s3.zarr")
    records = json_object(restored.attrs, "spatialdata_io", "elements")
    products = ["cell", "nucleus", "cell_ring", "cytoplasm", "cytoplasm_ring", "nucleus_ring"]
    assert set(records) == set(restored.labels) == {f"unmicst_{name}_labels" for name in products}
    assert json_object(records, "unmicst_cell_labels")["compartment"] == "cell"
    assert json_object(records, "unmicst_nucleus_ring_labels", "source")["mask"] == "nucleiRing.ome.tif"


@pytest.mark.cli
def test_cli_staged_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, link_outside_root: Callable[[Path], Path]
) -> None:
    root = tmp_path / "run"
    write_mcmicro_dataset(root)
    monkeypatch.chdir(tmp_path)
    (root / "markers.csv").rename(root / "panel.csv")
    (tmp_path / "panel.csv").write_text("marker_name\nDAPI\nCD3\n")
    link_outside_root(root / "registration/sample_part_7.ome.tif")
    output = tmp_path / "sample.zarr"
    args = [
        "-i",
        str(root),
        "-o",
        str(output),
        "--elements",
        "registered_image",
        "--elements",
        "table",
        "--markers-file",
        "panel.csv",
    ]
    runner = CliRunner()
    assert runner.invoke(mcmicro_command, args).exit_code != 0
    assert not output.exists()
    result = runner.invoke(mcmicro_command, [*args, "--path-policy", "relaxed"])
    assert result.exit_code == 0, result.exception
    python = mcmicro(root, elements=("registered_image", "table"), markers_file="panel.csv", path_policy="relaxed")
    stored = read_zarr(output)
    assert "mcmicro" not in stored.attrs
    assert stored.attrs["spatialdata_io"] == python.attrs["spatialdata_io"]
    elements = json_object(stored.attrs, "spatialdata_io", "elements")
    channels = json_records(json_object(elements, "registered_image")["channels"])
    assert [channel["marker"] for channel in channels] == ["CD3", "DAPI"]
    assert json_object(elements, "mccellpose_cell_labels")["grid_role"] == "registered_image"
    assert stored.images["registered_image"].c.to_numpy().tolist() == ["CD3", "DAPI"]
    assert get_table_keys(stored.tables["table"]) == ("mccellpose_cell_labels", "region", "CellID")
    np.testing.assert_array_equal(
        stored.tables["table"].obsm["spatial_pixels"], python.tables["table"].obsm["spatial_pixels"]
    )
    expression = stored.tables["table"].X
    assert isinstance(expression, sparse.csr_array | sparse.csr_matrix)
    np.testing.assert_array_equal(expression.data, _expression(python.tables["table"]).data)


@pytest.mark.cli
def test_cli_missing_and_empty_requests(tmp_path: Path) -> None:
    write_mcmicro_dataset(tmp_path, mode="tma")
    source = tmp_path / "quantification/2--mccellpose_cell.csv"
    source.write_text(source.read_text().splitlines()[0] + "\n")
    output = tmp_path / "out.zarr"
    for _ in range(2):
        result = CliRunner().invoke(
            mcmicro_command,
            ["-i", str(tmp_path), "-o", str(output), "--elements", "table", "--core-ids", "1", "--core-ids", "2"],
        )
        assert result.exit_code != 0
        assert isinstance(result.exception, ReaderFormatError)
        assert not output.exists()
        source.unlink(missing_ok=True)


def test_selection_skips_unrelated_artifacts_and_secrets(tmp_path: Path, recwarn: pytest.WarningsRecorder) -> None:
    write_mcmicro_dataset(tmp_path, mode="tma")
    (tmp_path / "qc/metadata.yml").write_text("githubTag: v2.1\nprivate_data: /secret")
    (tmp_path / "markers.csv").write_text("malformed")
    (tmp_path / "registration/sample_part_7.ome.tif").write_bytes(b"bad")
    number = 2**53 + 1
    masks = tmp_path / "dearray/masks"
    (masks / "2_mask.tif").rename(masks / f"{number}_mask.tif")
    result = mcmicro(tmp_path, elements=("tissue_masks",), core_ids=(number,), pipeline="labsyspharm")
    metadata = json_object(result.attrs, "spatialdata_io")
    assert metadata["dataset"] == {
        "dataset_id": "sample_part_7",
        "source": {"pipeline": "labsyspharm", "revision": "v2.1"},
    }
    key = f"core_{number}_tissue_mask"
    assert metadata["elements"] == {key: {"core_id": str(number)}}
    assert set(result.labels) == {key}
    assert _frames(result, key) == {f"core_{number}_mask_pixels": Identity()}
    assert not any("mcmicro" in str(w.message) for w in recwarn)


def test_image_only_names_never_become_table_properties(tmp_path: Path) -> None:
    write_mcmicro_dataset(tmp_path)
    (tmp_path / "markers.csv").write_text("marker_name\nArea\nperimeter\n")
    (tmp_path / "qc/params.yml").write_text("workflow: {tma: false}\noptions: {mcquant: '--mask_props perimeter'}")
    (tmp_path / "quantification/sample_part_7--mccellpose_cell.csv").write_text(
        "CellID,Area,perimeter,X_centroid,Y_centroid\n1,12,10,1,1\n"
    )
    with pytest.raises(ReaderFormatError, match="overlap"):
        mcmicro(tmp_path)
    result = mcmicro(tmp_path, elements=("registered_image",))
    assert result.images["registered_image"].c.to_numpy().tolist() == ["Area", "perimeter"]


def test_lazy_tiled_selection(tmp_path: Path, mocker: MockerFixture) -> None:
    write_mcmicro_dataset(tmp_path)
    image = np.arange(2 * 256 * 320, dtype=np.uint16).reshape(2, 256, 320)
    tifffile.imwrite(
        tmp_path / "registration/sample_part_7.ome.tif",
        image,
        metadata={"axes": "CYX"},
        tile=(32, 32),
        compression="deflate",
        photometric="minisblack",
    )
    tiles = mocker.spy(tiff_reader, "read_single_tile")
    tasks: list[object] = []
    with Callback(pretask=lambda key, *_: tasks.append(key)):
        slide = mcmicro(tmp_path, elements=("registered_image",), chunks=(1, 32, 32), scale_factors=())
    assert not tasks
    tiles.assert_not_called()
    actual = slide.images["registered_image"].data[1, 65:70, 100:110].compute(scheduler="single-threaded")
    np.testing.assert_array_equal(actual, image[1, 65:70, 100:110])
    assert tiles.call_count == 1
    assert tiles.spy_return is not None
    assert tiles.spy_return.size <= 32 * 32


def test_derived_grids_require_matching_extents_and_all_planes(tmp_path: Path) -> None:
    write_pipeline(tmp_path, tma=True, corrected=True)
    mask = tmp_path / "segmentation/deepcell_mesmer/patient-2_1_mask.tif"
    _calibrate(mask, (0.4, 0.4))
    with pytest.warns(UserWarning, match="Backsub"):
        result = mcmicro(tmp_path, elements=("table",))
    np.testing.assert_array_equal(result.tables["table"].obsm["spatial"], [[1.6, 1.6]])
    tifffile.imwrite(tmp_path / "tma_dearray/1.tif", np.ones((8, 10), dtype=np.uint16), imagej=True)
    with pytest.warns(UserWarning, match="Backsub"), pytest.raises(ReaderFormatError, match="parent channels"):
        mcmicro(tmp_path, elements=("table",))
    tifffile.imwrite(
        tmp_path / "backsub/patient-2_backsub.ome.tif",
        np.ones((2, 12, 19), dtype=np.uint16),
        photometric="minisblack",
        metadata={"axes": "CYX"},
    )
    with pytest.raises(ReaderFormatError, match="original grid") as error:
        mcmicro(tmp_path, elements=("segmentations",))
    assert sum("patient-2_backsub.ome.tif" in note for note in error.value.__notes__) == 1


def test_table_only_checks_measured_panel_and_skips_unmeasured_masks(tmp_path: Path) -> None:
    write_mcmicro_dataset(tmp_path)
    (tmp_path / "segmentation/mccellpose-sample_part_7/nucleus.ome.tif").write_bytes(b"corrupt")
    result = mcmicro(tmp_path, elements=("table",), segmentation_methods=("mccellpose",))
    assert set(result.labels) == {"mccellpose_cell_labels"}
    (tmp_path / "markers.csv").write_text("marker_name\nCD3\n")
    with pytest.raises(ReaderFormatError, match="2 channels for 1 markers"):
        mcmicro(tmp_path, elements=("table",))


def test_all_available_products(tmp_path: Path) -> None:
    root = tmp_path / "input"
    root.mkdir()
    write_mcmicro_dataset(root)
    expected = mcmicro(root, elements=("registered_image", "segmentations", "table"))
    stored = check_all_products("mcmicro", root, tmp_path / "available.zarr", expected)
    for result in (expected, stored):
        for raster in (result.images["registered_image"], result.labels["mccellpose_cell_labels"]):
            check_grid(raster, "image_pixels", first=(0.5, 0.5), spacing=(1, 1))
        assert "spatial" not in result.tables["table"].obsm


def test_docstring_mcmicro(tmp_path: Path, run_docstring: RunDocstring) -> None:
    write_pipeline(tmp_path / "run")
    run_docstring(mcmicro)
