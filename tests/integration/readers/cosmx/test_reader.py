"""Public CosMx workflows: profiles, landmark geometry, laziness, and round trips."""

from __future__ import annotations

import gzip
import pickle
import shutil
import subprocess
import sys
from typing import TYPE_CHECKING, Literal

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import tifffile
from dask.callbacks import Callback
from scipy import sparse
from spatialdata import read_zarr
from spatialdata.models import get_table_keys
from spatialdata.testing import assert_spatial_data_objects_are_identical
from spatialdata.transformations import BaseTransformation, get_transformation
from xarray import DataArray

from spatialdata_io import __version__
from spatialdata_io._positions import POSITIONS_KEY
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.cosmx import _transcripts, cosmx
from tests._assertions import json_object, numeric_array
from tests.integration._coordinates import check_grid, check_mapping
from tests.integration._elements import check_all_products
from tests.integration.readers.cosmx._fixtures import (
    HEIGHT,
    LANDMARKS,
    POSITIONS,
    global_xy,
    local_xy,
    write_assignment_dataset,
    write_cosmx_dataset,
    write_extreme_cosmx_dataset,
    write_uint64_dataset,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from anndata import AnnData
    from dask.dataframe import DataFrame as DaskDataFrame
    from pytest_mock import MockerFixture
    from spatialdata import SpatialData
    from xarray import DataTree

    from tests.integration._docstrings import RunDocstring

_AXES = ("x", "y")
_FRAMES = ["fov_2_pixels", "fov_2_pixels", "fov_10_pixels", "fov_10_pixels"]


def _keys(result: SpatialData) -> set[str]:
    return {name for _, name, _ in result.gen_elements()}


def _expression(table: AnnData) -> sparse.csr_array:
    """Narrow AnnData's broad expression union to the reader's sparse contract."""
    assert isinstance(table.X, sparse.csr_array)
    return table.X


def _transform(element: DataArray | DataTree | DaskDataFrame, frame: str) -> np.ndarray:
    transform = get_transformation(element, frame)
    assert isinstance(transform, BaseTransformation)
    return transform.to_affine_matrix(input_axes=_AXES, output_axes=_AXES)


def _labels(result: SpatialData, fov: int) -> DataArray:
    labels = result.labels[f"fov_{fov}_cell_labels"]
    assert isinstance(labels, DataArray)
    return labels


class TestCosmx:
    """Assemble supported exports through the public reader."""

    @pytest.mark.parametrize("storage", ["plain", "grouped-gzip", "split-gzip"])
    def test_long_records_keep_their_values_across_storage_and_partitions(
        self, tmp_path: Path, mocker: MockerFixture, storage: str
    ) -> None:
        fixture = write_cosmx_dataset(tmp_path, rasters=False)
        header = b"target,fov,cell_ID,x_local_px,y_local_px,x_global_px,y_global_px,ignored\n"
        first = b"GeneA,2,1,2,5,1002,5005.5," + b"a" * 900_000 + b"\n"
        second = b"GeneB,10,1,2,5,3002.25,7005," + b"b" * 1_300_000 + b"\n"
        source = fixture.root / "Run_1_tx_file.csv"
        if storage == "plain":
            source.write_bytes(header + first + second)
        else:
            members = (gzip.compress(header + first, mtime=0), gzip.compress(second, mtime=0))
            if storage == "split-gzip":
                mocker.patch.object(_transcripts, "_GZIP_RANGE_BYTES", len(members[0]))
            source.unlink()
            source.with_suffix(".csv.gz").write_bytes(b"".join(members))

        tasks: list[object] = []
        with Callback(posttask=lambda *args: tasks.append(args)):
            points = cosmx(fixture.root).points["transcripts"]
        assert not tasks
        assert (points.npartitions > 1) == (storage == "split-gzip")
        computed = points.compute()
        assert "ignored" not in computed
        assert computed["target"].tolist() == ["GeneA", "GeneB"]
        assert computed["fov"].tolist() == [2, 10]
        np.testing.assert_array_equal(computed[["x", "y"]].to_numpy(), [[1002, 5005.5], [3002.25, 7005]])

    def test_strict_symlinks_use_discovered_encodings(self, tmp_path: Path) -> None:
        fixture = write_cosmx_dataset(tmp_path, compressed=True)
        original = cosmx(fixture.root)
        names = sorted(tmp_path.glob("*.csv.gz")) + sorted((tmp_path / "CellComposite").glob("*.png"))
        for index, path in enumerate(names):
            target = tmp_path / f"payload_{index}"
            path.rename(target)
            path.symlink_to(target)

        result = cosmx(fixture.root)
        assert_spatial_data_objects_are_identical(original, result)

    def test_position_only_fov_places_unassigned_transcripts(self, tmp_path: Path) -> None:
        fixture = write_cosmx_dataset(tmp_path, rasters=False)
        with (tmp_path / "Run_1_fov_positions_file.csv").open("a", encoding="utf-8") as positions:
            positions.write("99,10000,20000\n")
        with (tmp_path / "Run_1_tx_file.csv").open("a", encoding="utf-8") as transcripts:
            transcripts.write("99,0,10001,20002,1,2,0,GeneA,0\n")

        tasks: list[object] = []
        with Callback(posttask=lambda *args: tasks.append(args)):
            points = cosmx(fixture.root).points["transcripts"]
        assert not tasks
        frame = points.compute()
        assert frame.loc[frame["fov"].eq(99), "cell_ID"].tolist() == [0]
        np.testing.assert_array_equal(_transform(points, "fov_99_pixels"), [[1, 0, -10000], [0, 1, -20000], [0, 0, 1]])

    def test_position_half_width_does_not_round_twice(self, tmp_path: Path) -> None:
        (tmp_path / "Run_exprMat_file.csv").write_text("fov,cell_ID,A\n1,1,1\n1,2,2\n")
        (tmp_path / "Run_metadata_file.csv").write_text(
            "fov,cell_ID,CenterX_local_px,CenterY_local_px,CenterX_global_px,CenterY_global_px\n"
            "1,1,0.0,1.0,50000000000000029360128.0,11.0\n"
            "1,2,99999999999999991611392.0,3.0,150000000000000020971520.0,13.0\n"
        )
        (tmp_path / "Run_fov_positions_file.csv").write_text("fov,x_px,y_px\n1,0e23,10.0\n")
        # Even with float round-off allowance, the cell interval starts one float
        # above 5e22. Rounding 10**23 before halving spuriously admits that point.
        (tmp_path / "Run_tx_file.csv").write_text("fov,cell_ID,x_local_px,y_local_px,x_global_px,y_global_px,target\n")
        with pytest.raises(ReaderFormatError, match="outside cell-derived") as exc:
            cosmx(tmp_path)
        assert any("Run_fov_positions_file.csv" in note for note in exc.value.__notes__)
        assert any("Run_metadata_file.csv" in note for note in exc.value.__notes__)

    @pytest.mark.parametrize(
        ("profile", "storage"), [("flat_2021", "plain"), ("flat_2021", "single_gzip"), ("atomx", "member_gzip")]
    )
    def test_profiles_and_compression_preserve_complete_values(
        self,
        capsys: pytest.CaptureFixture[str],
        tmp_path: Path,
        profile: Literal["flat_2021", "atomx"],
        storage: str,
    ) -> None:
        fixture = write_cosmx_dataset(
            tmp_path, profile=profile, compressed=storage != "plain", rasters=profile == "flat_2021"
        )
        if storage == "single_gzip":
            for path in fixture.root.glob("*.csv.gz"):
                path.write_bytes(gzip.compress(gzip.decompress(path.read_bytes()), mtime=0))
        result = cosmx(fixture.root)
        table = result.tables["table"]
        assert isinstance(table.X, sparse.csr_array)
        assert isinstance(table.X, sparse.sparray)
        assert not isinstance(table.X, sparse.spmatrix)
        assert table.X.has_canonical_format
        assert table.X.dtype == np.float32
        assert table.var_names.tolist() == list(fixture.features)
        expected = [[1, 0, 2, 0], [0, 3, 0, 0], [4, 0, 0, 0], [0, 0, 7, 1]]
        if profile == "atomx":
            expected = [[*row, row[-1]] for row in expected]
        np.testing.assert_array_equal(table.X.toarray(), expected)
        assert table.obs["fov"].tolist() == [2, 2, 10, 10]
        assert table.obs["cell_ID"].tolist() == [1, 2, 1, 2]
        assert table.obs["note"].tolist() == ["01", "02", "01", "02"]
        assert table.obs["Mean.DAPI"].isna().tolist() == [False, False, False, True]
        assert table.obs_names.tolist() == (
            ["0", "1", "2", "3"] if profile == "flat_2021" else ["c_1_2_1", "c_1_2_2", "c_1_10_1", "c_1_10_2"]
        )
        np.testing.assert_array_equal(table.obsm["spatial_pixels"], [[2, 5], [6, 2], [2, 5], [6, 2]])
        global_centers = (
            [[1002, 5005.5], [1006, 5002.5], [3002.25, 7005], [3006.25, 7002]]
            if profile == "flat_2021"
            else [[1002, 4995.5], [1006, 4998.5], [3002.25, 6995], [3006.25, 6998]]
        )
        np.testing.assert_array_equal(table.obsm["spatial_global_pixels"], global_centers)
        points = result.points["transcripts"].compute()
        assert capsys.readouterr().out == ""
        assert points["CellComp"].tolist() == ["Nuclear", "0" if profile == "flat_2021" else "None", "Nuclear"] * 2
        assert points["target"].cat.categories.tolist() == list(fixture.features)
        assert points["fov"].tolist() == [2, 2, 2, 10, 10, 10]
        assert points["cell_ID"].tolist() == [1, 0, 2, 1, 0, 2]
        assert points["z_raw"].tolist() == [0, -1, 2, 0, -1, 2]
        np.testing.assert_array_equal(points["x"], [1002, 1002.25, 1006.5, 3002.25, 3002.5, 3006.75])
        np.testing.assert_array_equal(
            points["y"],
            [5005.625, 5005.625, 5002.625, 7005.125, 7005.125, 7002.125]
            if profile == "flat_2021"
            else [4995.375, 4995.375, 4998.375, 6994.875, 6994.875, 6997.875],
        )
        np.testing.assert_array_equal(points["x_local"], [2, 2.25, 6.5, 2, 2.25, 6.5])
        np.testing.assert_array_equal(points["y_local"], [5.125, 5.125, 2.125, 5.125, 5.125, 2.125])
        if profile == "atomx":
            assert "region" not in table.obs
            assert "cell_id" not in table.obs
            assert "spatialdata_attrs" not in table.uns
            np.testing.assert_array_equal(
                _transform(result.points["transcripts"], "fov_2_pixels"), [[1, 0, -1000], [0, -1, 5000.5], [0, 0, 1]]
            )
            assert points["cell"].tolist() == ["c_1_2_1", "", "c_1_2_2", "c_1_10_1", "", "c_1_10_2"]

    def test_flat_2021_public_contract(self, tmp_path: Path) -> None:
        fixture = write_cosmx_dataset(tmp_path)
        tasks: list[object] = []
        with Callback(posttask=lambda *args: tasks.append(args)):
            result = cosmx(fixture.root)
        assert not tasks
        assert list(result.images) == ["fov_2_composite_image", "fov_10_composite_image"]
        assert list(result.labels) == ["fov_2_cell_labels", "fov_10_cell_labels"]
        assert list(result.points) == ["transcripts"]
        assert result.attrs == {
            "spatialdata_io": {
                "reader": "cosmx",
                "package_version": __version__,
                "dataset": {"source": {"file_prefix": "Run_1"}},
                "elements": {"transcripts": {"source": {"targets": list(fixture.features)}}},
            }
        }
        # Without calibration nothing is in global, which always means micrometres.
        assert sorted(result.coordinate_systems) == ["fov_10_pixels", "fov_2_pixels", "global_pixels"]
        assert result.images["fov_2_composite_image"].coords["c"].to_numpy().tolist() == ["r", "g", "b"]
        assert get_table_keys(result.tables["table"]) == (
            ["fov_2_cell_labels", "fov_10_cell_labels"],
            "region",
            "cell_ID",
        )

    @pytest.mark.parametrize(("storage", "compressed"), [("h5ad", False), ("spatialdata", True)])
    def test_full_uint64_keys_link_and_persist(self, tmp_path: Path, storage: str, *, compressed: bool) -> None:
        fixture = write_uint64_dataset(tmp_path, compressed=compressed)
        result = cosmx(fixture.root, pixel_size_um=0.5)
        table = result.tables["table"]
        expected_ids = [2**64 - 2, 2**64 - 1] * 2
        assert table.obs["cell_ID"].dtype == table.obs["fov"].dtype == np.dtype(np.uint64)
        assert table.obs["cell_ID"].tolist() == expected_ids
        assert table.obs["fov"].tolist() == [2**64 - 1, 2**64 - 1, 2**64 - 2, 2**64 - 2]
        assert table.obs_names.name is None
        expected_regions = [f"fov_{2**64 - 2}_cell_labels", f"fov_{2**64 - 1}_cell_labels"]
        assert get_table_keys(table) == (expected_regions, "region", "cell_ID")
        assert table.obs["region"].cat.categories.tolist() == expected_regions
        for label in result.labels.values():
            assert label.dtype == np.dtype(np.uint64)
        if storage == "h5ad":
            target = tmp_path / "table.h5ad"
            table.write_h5ad(target)
            restored = ad.read_h5ad(target)
        else:
            target = tmp_path / "spatialdata.zarr"
            result.write(target)
            stored = read_zarr(target)
            restored = stored.tables["table"]
            assert stored.points["transcripts"].compute()["cell_ID"].tolist() == [
                2**64 - 2, 0, 2**64 - 1, 2**64 - 2, 0, 2**64 - 1
            ]  # fmt: skip
        for name in ("spatial", "spatial_pixels", "spatial_global_pixels"):
            np.testing.assert_array_equal(restored.obsm[name], table.obsm[name])
        assert restored.uns[POSITIONS_KEY]["coordinates"]["spatial"]["frame"] == "global"
        assert restored.var_names.tolist() == list(fixture.features)
        assert restored.obs["Mean.DAPI"].isna().tolist() == [False, False, False, True]
        assert sparse.issparse(restored.X)
        for buffer in ("indices", "data", "indptr"):
            np.testing.assert_array_equal(getattr(restored.X, buffer), getattr(table.X, buffer))
        assert restored.obs["cell_ID"].tolist() == expected_ids
        assert restored.obs["cell_ID"].dtype == np.dtype(np.uint64)
        assert restored.obs["fov"].tolist() == table.obs["fov"].tolist()
        regions, region_key, instance_key = get_table_keys(restored)
        assert list(regions) == expected_regions
        assert (region_key, instance_key) == ("region", "cell_ID")

    @pytest.mark.parametrize("pixel_size_um", [None, 0.5])
    def test_landmark_pixels_map_to_their_evidenced_local_and_global_coordinates(
        self, tmp_path: Path, pixel_size_um: float | None
    ) -> None:
        fixture = write_cosmx_dataset(tmp_path)
        data = cosmx(fixture.root, pixel_size_um=pixel_size_um)
        store = tmp_path / "fields.zarr"
        data.write(store)
        frame = "global_pixels" if pixel_size_um is None else "global"
        scale = 1 if pixel_size_um is None else pixel_size_um
        for result in (data, read_zarr(store)):
            dataset = json_object(result.attrs, "spatialdata_io", "dataset")
            assert dataset.get("pixel_size_um") == pixel_size_um
            table = result.tables["table"]
            points = result.points["transcripts"]
            events = points.compute()
            frames = get_transformation(points, get_all=True)
            assert isinstance(frames, dict)
            for fov, (x, y) in POSITIONS.items():
                local = f"fov_{fov}_pixels"
                labels = _labels(result, fov)
                # The first TIFF row is at local Y = height. Each following row moves down one pixel.
                for raster in (result.images[f"fov_{fov}_composite_image"], labels):
                    check_grid(raster, local, first=(0, HEIGHT), spacing=(1, -1))
                    check_grid(raster, frame, first=(x * scale, (y + HEIGHT) * scale), spacing=(scale, -scale))
                pixels = labels.data.compute()
                for cell, index in LANDMARKS.items():
                    np.testing.assert_array_equal(np.argwhere(pixels == cell), [index])
                rows = table.obs["fov"].to_numpy() == fov
                np.testing.assert_array_equal(
                    table.obsm["spatial_pixels"][rows], [local_xy(cell) for cell in LANDMARKS]
                )
                centres = np.array([global_xy(fov, cell, "flat_2021") for cell in LANDMARKS])
                np.testing.assert_array_equal(table.obsm["spatial_global_pixels"][rows], centres)
                if pixel_size_um is not None:
                    np.testing.assert_array_equal(table.obsm["spatial"][rows], centres * scale)
                selected = events[events["fov"] == fov]
                xy = selected[["x", "y"]].to_numpy()
                local_xy_px = selected[["x_local", "y_local"]].to_numpy(dtype=np.float64)
                check_mapping(frames[local], xy, local_xy_px)
                check_mapping(frames[frame], xy, (local_xy_px + np.array([x, y])) * scale)

    def test_rasters_in_a_reversed_axis_export_fail(self, tmp_path: Path) -> None:
        fixture = write_cosmx_dataset(tmp_path, profile="atomx")
        with pytest.raises(ReaderFormatError, match="global axes are reversed"):
            cosmx(fixture.root)

    def test_labels_must_cover_every_fov_with_cells(self, tmp_path: Path) -> None:
        fixture = write_cosmx_dataset(tmp_path)
        (fixture.root / "CellLabels" / "CellLabels_F010.tif").unlink()
        partial = cosmx(fixture.root, elements=("cell_labels",))
        assert list(partial.labels) == ["fov_2_cell_labels"]
        # Coverage fails before parsing an invalid count payload.
        (fixture.root / "Run_1_exprMat_file.csv").write_text("fov,cell_ID,A\nunread\n")
        tasks: list[object] = []
        with (
            Callback(posttask=lambda *args: tasks.append(args)),
            pytest.raises(ReaderFormatError, match=r"no labels for FOVs \[10\]") as caught,
        ):
            cosmx(fixture.root)
        assert any(str(fixture.root / "CellLabels") in note for note in caught.value.__notes__)
        assert not tasks

    def test_wholly_cell_empty_export_cannot_establish_dataset_signs(self, tmp_path: Path) -> None:
        fixture = write_cosmx_dataset(tmp_path, rasters=False)
        for suffix in ("metadata", "exprMat"):
            path = fixture.root / f"Run_1_{suffix}_file.csv"
            pd.read_csv(path).iloc[:0].to_csv(path, index=False)
        with pytest.raises(ReaderFormatError, match="at least one positive cell"):
            cosmx(fixture.root, elements=("table",))

    def test_ids_must_fit_their_own_fov_label_dtype_without_reading_pixels(self, tmp_path: Path) -> None:
        fixture = write_cosmx_dataset(tmp_path)
        path = fixture.root / "Run_1_metadata_file.csv"
        frame = pd.read_csv(path)
        frame.loc[frame["cell_ID"] == 1, "cell_ID"] = 70000
        frame.to_csv(path, index=False)
        wide = fixture.root / "CellLabels" / "CellLabels_F002.tif"
        pixels = np.zeros((6, 8), dtype=np.uint32)
        pixels[1, 2] = 70000
        pixels[4, 6] = 2
        tifffile.imwrite(wide, pixels, photometric="minisblack")
        tasks: list[object] = []
        with (
            Callback(posttask=lambda *args: tasks.append(args)),
            pytest.raises(ReaderFormatError, match=r"70000.*uint16"),
        ):
            cosmx(fixture.root, elements=("cell_labels",))
        assert not tasks
        frame.loc[(frame["fov"] == 10) & (frame["cell_ID"] == 70000), "cell_ID"] = 1
        frame.to_csv(path, index=False)
        masks = cosmx(fixture.root, elements=("cell_labels",))
        assert _labels(masks, 2).dtype == np.uint32
        assert _labels(masks, 10).dtype == np.uint16

    def test_nonfinite_placement_fails_before_element_construction(self, tmp_path: Path) -> None:
        root = write_extreme_cosmx_dataset(tmp_path)
        tasks: list[object] = []
        with (
            np.errstate(all="raise"),
            Callback(posttask=lambda *args: tasks.append(args)),
            pytest.raises(ReaderFormatError, match="inconsistent with any translation"),
        ):
            cosmx(root)
        assert not tasks

    def test_graphs_serialize_and_pyramids_stay_lazy(self, tmp_path: Path) -> None:
        fixture = write_cosmx_dataset(tmp_path)
        result = cosmx(fixture.root, scale_factors=(2,), chunks=(3, 4, 4))
        data = result.images["fov_2_composite_image"]["scale0"]["image"].data
        restored = pickle.loads(pickle.dumps(data))  # noqa: S301, RUF100 - Only deserialize this test's own graph.
        np.testing.assert_array_equal(restored.compute(), data.compute())

    @pytest.mark.parametrize("chunk_size", [16, 32])
    def test_compressed_tiff_composition_reads_only_selected_model_chunks(
        self, tmp_path: Path, mocker: MockerFixture, chunk_size: int
    ) -> None:
        fixture = write_cosmx_dataset(tmp_path)
        height, width = 64, 80
        yy, xx = np.indices((height, width), dtype=np.uint16)
        image = np.stack([(yy * 7 + xx * 3) % 256, xx % 256, yy % 256], axis=-1).astype(np.uint8)
        labels = np.zeros((height, width), dtype=np.uint16)
        for cell, (row, column) in LANDMARKS.items():
            labels[row, column] = cell
        for fov in POSITIONS:
            (fixture.root / "CellComposite" / f"CellComposite_F{fov:03d}.png").unlink()
            tifffile.imwrite(
                fixture.root / "CellComposite" / f"CellComposite_F{fov:03d}.tif",
                image,
                photometric="rgb",
                compression="deflate",
                tile=(16, 16),
            )
            tifffile.imwrite(
                fixture.root / "CellLabels" / f"CellLabels_F{fov:03d}.tif",
                labels,
                photometric="minisblack",
                compression="deflate",
                tile=(16, 16),
            )
        # Keep the same landmark row indices and the evidenced local Y = H - row convention.
        for suffix, columns in (
            ("metadata", ("CenterY_local_px", "CenterY_global_px")),
            ("tx", ("y_local_px", "y_global_px")),
        ):
            path = fixture.root / f"Run_1_{suffix}_file.csv"
            frame = pd.read_csv(path)
            for column in columns:
                frame[column] += height - 6
            frame.to_csv(path, index=False)

        tasks: list[object] = []
        with Callback(posttask=lambda *args: tasks.append(args)):
            result = cosmx(fixture.root, chunks=(3, chunk_size, chunk_size), scale_factors=())
        assert not tasks
        actual_image = result.images["fov_2_composite_image"]
        assert isinstance(actual_image, DataArray)
        actual_labels = _labels(result, 2)
        assert actual_image.dims == ("c", "y", "x")
        assert actual_labels.dims == ("y", "x")
        assert actual_image.shape == (3, height, width)
        assert actual_labels.shape == (height, width)
        assert actual_image.dtype == np.dtype(np.uint8)
        assert actual_labels.dtype == np.dtype(np.uint16)
        assert actual_image.coords["c"].to_numpy().tolist() == ["r", "g", "b"]
        restored_image, restored_labels = pickle.loads(  # noqa: S301, RUF100 - Deserialize this test's own graphs.
            pickle.dumps((actual_image.data, actual_labels.data))
        )

        # Observe compressed payload reads, so the bound measures source I/O rather than graph size.
        payloads: dict[str, tuple[tuple[int, int], ...]] = {}
        for path in (
            fixture.root / "CellComposite" / "CellComposite_F002.tif",
            fixture.root / "CellLabels" / "CellLabels_F002.tif",
        ):
            with tifffile.TiffFile(path) as tiff:
                page = tiff.pages[0]
                payloads[path.name] = tuple(
                    (start, start + count) for start, count in zip(page.dataoffsets, page.databytecounts, strict=True)
                )
        reads: dict[str, list[tuple[int, int]]] = {name: [] for name in payloads}
        original_read = tifffile.FileHandle.read

        def tracked_read(handle: tifffile.FileHandle, size: int = -1, /) -> bytes:
            start = handle.tell()
            value = original_read(handle, size)
            if handle.name in reads:
                reads[handle.name].append((start, start + len(value)))
            return value

        mocker.patch.object(tifffile.FileHandle, "read", new=tracked_read)
        np.testing.assert_array_equal(
            restored_image[:, 1:5, 2:7].compute(scheduler="synchronous"), image[1:5, 2:7].transpose(2, 0, 1)
        )
        np.testing.assert_array_equal(restored_labels[1:5, 2:7].compute(scheduler="synchronous"), labels[1:5, 2:7])
        expected_tiles = {0} if chunk_size == 16 else {0, 1, 5, 6}
        for name, ranges in payloads.items():
            observed = {
                index
                for index, (start, stop) in enumerate(ranges)
                if any(max(start, low) < min(stop, high) for low, high in reads[name])
            }
            assert observed == expected_tiles
        center = np.array([2.5, 1.5, 1.0])
        for raster in (actual_image, actual_labels):
            np.testing.assert_array_equal(
                (_transform(raster, "global_pixels") @ center)[:2],
                result.tables["table"].obsm["spatial_global_pixels"][0],
            )

    def test_unassigned_gap_and_repeated_events(self, tmp_path: Path) -> None:
        fixture = write_assignment_dataset(tmp_path)
        result = cosmx(fixture.root, elements=("transcripts",))
        assert set(result.coordinate_systems) == {"fov_2_pixels", "fov_4_pixels", "global_pixels"}
        events = result.points["transcripts"].compute()
        assert events["cell"].tolist() == ["opaque", "opaque", "NA"]
        assert events["cell_ID"].tolist() == [1, 1, 0]
        assert events["target"].cat.categories.tolist() == list(fixture.features)

    @pytest.mark.parametrize(("fov", "cell", "positions"), [(3, 1, False), (3, 1, True), (4, 2**64 - 2, False)])
    def test_invalid_assignments_fail_lazily(self, tmp_path: Path, fov: int, cell: int, *, positions: bool) -> None:
        fixture = write_assignment_dataset(tmp_path)
        if positions:
            (tmp_path / "Gap_fov_positions_file.csv").write_text("FOV,x_global_px,y_global_px,X_mm,Y_mm\n3,15,15,0,0\n")
        with (tmp_path / "Gap_tx_file.csv").open("a") as tx:
            tx.write(f"{fov},{cell},1,2,16,17,A,opaque\n")
        result = cosmx(fixture.root, elements=("transcripts",) if positions else None)
        assert ("fov_3_pixels" in result.coordinate_systems) == positions
        with pytest.raises(ReaderFormatError, match=rf"unknown owner \({fov}, {cell}\)"):
            result.points["transcripts"].compute()

    @pytest.mark.parametrize(("replacement", "match"), [("c_1_10_1", "conflicting cell"), ("c_1_2_1\x00", "NUL")])
    def test_vendor_id_checked_at_computation(self, tmp_path: Path, replacement: str, match: str) -> None:
        write_cosmx_dataset(tmp_path, profile="atomx", rasters=False)
        path = tmp_path / "Run_1_tx_file.csv"
        content = path.read_text().replace("c_1_2_1", replacement)
        path.with_suffix(".csv.gz").write_bytes(gzip.compress(content.encode(), mtime=0))
        path.unlink()
        points = cosmx(tmp_path, elements=("transcripts",)).points["transcripts"]
        with pytest.raises(ReaderFormatError, match=match):
            points.compute()

    def test_table_alone_accepts_native_centres_but_checks_precision(self, tmp_path: Path) -> None:
        write_cosmx_dataset(tmp_path)
        path = tmp_path / "Run_1_metadata_file.csv"
        path.write_text(path.read_text().replace("1002.0", "12345.0"))
        with pytest.raises(ReaderFormatError, match="inconsistent"):
            cosmx(tmp_path)
        table = cosmx(tmp_path, elements=("table",)).tables["table"]
        assert table.obsm["spatial_global_pixels"][0, 0] == 12345
        path.write_text(path.read_text().replace("12345.0", "0e-400"))
        with pytest.raises(ReaderFormatError, match="underflow"):
            cosmx(tmp_path, elements=("table",))

    def test_table_only_skips_placement_and_unselected_artifacts(self, tmp_path: Path) -> None:
        fixture = write_cosmx_dataset(tmp_path, file_prefix="_")
        for role in ("tx", "fov_positions"):
            (fixture.root / f"__{role}_file.csv").write_bytes(b"bad")
        (tmp_path / "CellComposite" / "bad").touch()
        for role in ("exprMat", "metadata"):
            path = fixture.root / f"__{role}_file.csv"
            frame = pd.read_csv(path)
            frame.loc[frame["fov"].eq(2) & frame["cell_ID"].eq(1)].to_csv(path, index=False)
        result = cosmx(tmp_path, elements=("table",))
        assert _keys(result) == {"table"}
        table = result.tables["table"]
        assert "region" not in table.obs
        assert "spatialdata_attrs" not in table.uns
        np.testing.assert_array_equal(_expression(table).toarray(), [[1, 0, 2, 0]])
        np.testing.assert_array_equal(table.obsm["spatial_global_pixels"], [[1002, 5005.5]])
        record = json_object(result.attrs, "spatialdata_io")
        assert record["dataset"] == {"source": {"file_prefix": "_"}}
        assert "elements" not in record

    def test_independent_raster_families(self, tmp_path: Path) -> None:
        write_cosmx_dataset(tmp_path)
        (tmp_path / "Run_1_exprMat_file.csv").unlink()
        (tmp_path / "Run_1_tx_file.csv").unlink()
        path = tmp_path / "Run_1_metadata_file.csv"
        frame = pd.read_csv(path)
        frame["cell"] = ""
        frame["Area"] = -1
        frame.to_csv(path, index=False)
        images = cosmx(tmp_path, elements=("composite_images",), pixel_size_um=0.25)
        assert _keys(images) == {"fov_2_composite_image", "fov_10_composite_image"}
        record = json_object(images.attrs, "spatialdata_io")
        assert record["dataset"] == {"source": {"file_prefix": "Run_1"}, "pixel_size_um": 0.25}
        assert "elements" not in record
        (tmp_path / "CellComposite" / "bad").touch()
        masks = cosmx(tmp_path, elements=("cell_labels",))
        assert _keys(masks) == {"fov_2_cell_labels", "fov_10_cell_labels"}

    def test_positions_place_extra_mask_without_adding_a_region(self, tmp_path: Path) -> None:
        write_cosmx_dataset(tmp_path)
        extra = tmp_path / "CellLabels" / "mask_F99.tif"
        tifffile.imwrite(extra, np.zeros((6, 8), dtype=np.uint16))
        with pytest.raises(ReaderFormatError, match="without cells"):
            cosmx(tmp_path)
        with (tmp_path / "Run_1_fov_positions_file.csv").open("a") as positions:
            positions.write("99,100,200\n")
        result = cosmx(tmp_path)
        assert "fov_99_cell_labels" in result.labels
        assert get_table_keys(result.tables["table"])[0] == ["fov_2_cell_labels", "fov_10_cell_labels"]

    def test_transcripts_scan_only_identity_and_required_fields(self, tmp_path: Path) -> None:
        write_cosmx_dataset(tmp_path, rasters=False)
        path = tmp_path / "Run_1_metadata_file.csv"
        meta = pd.read_csv(path)
        meta["region"] = "reserved"
        meta["Area"] = "invalid"
        meta.to_csv(path, index=False)
        path = tmp_path / "Run_1_exprMat_file.csv"
        counts = pd.read_csv(path)
        counts["GeneA"] = "bad"
        counts.to_csv(path, index=False)
        result = cosmx(tmp_path, elements=("transcripts",))
        assert _keys(result) == {"transcripts"}
        assert len(result.points["transcripts"].compute()) == 6
        counts.loc[0, "cell_ID"] = 404
        counts.to_csv(path, index=False)
        with pytest.raises(ReaderFormatError, match=r"missing .*10, 2.*unexpected .*10, 404") as error:
            cosmx(tmp_path, elements=("transcripts",))
        assert "exprMat_file" in str(error.value)
        assert any("metadata_file" in note for note in error.value.__notes__)

    def test_nondefault_chunks_without_default_rasters(self, tmp_path: Path) -> None:
        write_cosmx_dataset(tmp_path, rasters=False)
        with pytest.raises(ValueError, match="require"):
            cosmx(tmp_path, chunks=64)

    def test_reserved_dask_category_is_rejected_without_a_scan(self, tmp_path: Path) -> None:
        write_cosmx_dataset(tmp_path, rasters=False)
        path = tmp_path / "Run_1_exprMat_file.csv"
        frame = pd.read_csv(path)
        frame["__UNKNOWN_CATEGORIES__"] = 0
        frame.to_csv(path, index=False)
        with (tmp_path / "Run_1_tx_file.csv").open("a") as tx:
            tx.write("bad,row\n")
        assert "__UNKNOWN_CATEGORIES__" in cosmx(tmp_path, elements=("table",)).tables["table"].var_names
        tasks: list[object] = []
        with (
            Callback(pretask=lambda *args: tasks.append(args)),
            pytest.raises(ReaderFormatError, match="known categorical") as exc,
        ):
            cosmx(tmp_path)
        assert any(str(path) in note for note in exc.value.__notes__)
        assert not tasks

    @pytest.mark.parametrize(("profile", "rows"), [("flat_2021", 0), ("atomx", 0), ("atomx", 1)])
    def test_points_only_persistence(self, tmp_path: Path, profile: Literal["flat_2021", "atomx"], rows: int) -> None:
        fixture = write_cosmx_dataset(tmp_path / "data", profile=profile, rasters=False)
        path = fixture.root / "Run_1_tx_file.csv"
        pd.read_csv(path).iloc[:rows].to_csv(path, index=False)
        tasks: list[object] = []
        with Callback(pretask=lambda *args: tasks.append(args)):
            result = cosmx(fixture.root, elements=("transcripts",))
        assert not tasks
        points = result.points["transcripts"]
        before = points.compute()
        assert before["target"].cat.categories.tolist() == list(fixture.features)
        store = tmp_path / "events.zarr"
        result.write(store)
        fixture.root.rename(tmp_path / "unavailable")
        reopened = read_zarr(store)
        assert not reopened.tables
        record = json_object(reopened.attrs, "spatialdata_io")
        assert record["dataset"] == {"source": {"file_prefix": "Run_1"}}
        assert record["elements"] == {"transcripts": {"source": {"targets": list(fixture.features)}}}
        restored = reopened.points["transcripts"]
        after = restored.compute()
        assert len(after) == rows
        assert list(after) == list(before)
        np.testing.assert_array_equal(_transform(points, "fov_10_pixels"), _transform(restored, "fov_10_pixels"))
        if rows:
            pd.testing.assert_frame_equal(
                before.reset_index(drop=True), after.reset_index(drop=True), check_dtype=False
            )

    def test_point_indexes_survive_table_mutation(self, tmp_path: Path) -> None:
        write_cosmx_dataset(tmp_path, profile="atomx", rasters=False)
        result = cosmx(tmp_path)
        table = result.tables["table"]
        table.obs["cell"] = "edited"
        table.obs["fov"] = 99
        table.obs_names = ["a", "b", "c", "d"]
        table.var_names = ["a", "b", "c", "d", "e"]
        events = result.points["transcripts"].compute()
        assert events["cell"].iloc[0] == "c_1_2_1"
        assert events["target"].iloc[0] == "GeneA"

    @pytest.mark.cli
    def test_staged_selection_matches_python(self, tmp_path: Path) -> None:
        fixture = write_cosmx_dataset(tmp_path / "export", file_prefix="Lung 5", compressed=True)
        result = cosmx(fixture.root, elements=("cell_labels", "table"), file_prefix="Lung 5")
        result.write(tmp_path / "python-cells.zarr")
        staged = fixture.root / "Lung 5_metadata_file.csv.gz"
        payload = staged.rename(tmp_path / "payload")
        staged.symlink_to(payload)
        completed = _cli(
            tmp_path,
            "--elements",
            "table",
            "--elements",
            "cell_labels",
            "--file-prefix",
            "Lung 5",
            "--path-policy",
            "relaxed",
        )
        assert completed.returncode == 0, completed.stderr
        fixture.root.rename(tmp_path / "moved")
        payload.unlink()
        expected = read_zarr(tmp_path / "python-cells.zarr")
        actual = read_zarr(tmp_path / "cli-cells.zarr")
        assert_spatial_data_objects_are_identical(actual, expected)
        assert _keys(actual) == {"table", "fov_2_cell_labels", "fov_10_cell_labels"}
        assert json_object(actual.attrs, "spatialdata_io", "dataset") == {"source": {"file_prefix": "Lung 5"}}
        table = actual.tables["table"]
        assert list(get_table_keys(table)[0]) == ["fov_2_cell_labels", "fov_10_cell_labels"]
        assert table.obs["region"].tolist() == ["fov_2_cell_labels"] * 2 + ["fov_10_cell_labels"] * 2
        np.testing.assert_array_equal(_labels(actual, 2).data.compute()[1, 2], 1)

    @pytest.mark.cli
    def test_points_cli_keeps_unused_categories(self, tmp_path: Path) -> None:
        fixture = write_cosmx_dataset(tmp_path / "export", profile="atomx", rasters=False)
        completed = _cli(tmp_path, "--elements", "transcripts")
        assert completed.returncode == 0, completed.stderr
        fixture.root.rename(tmp_path / "hidden")
        restored = read_zarr(tmp_path / "cli-cells.zarr")
        assert _keys(restored) == {"transcripts"}
        frame = restored.points["transcripts"].compute()
        assert frame["target"].cat.categories.tolist() == list(fixture.features)
        assert frame["cell"].tolist() == ["c_1_2_1", "", "c_1_2_2", "c_1_10_1", "", "c_1_10_2"]

    @pytest.mark.cli
    @pytest.mark.parametrize(("product", "match"), [("cell_labels", "CellLabels"), ("transcripts", "unknown owner")])
    def test_cli_fails_on_missing_and_deferred_inputs(self, tmp_path: Path, product: str, match: str) -> None:
        fixture = write_cosmx_dataset(tmp_path / "export", rasters=False)
        with (fixture.root / "Run_1_tx_file.csv").open("a") as tx:
            tx.write("10,999,1,2,3,4,0,GeneA,0\n")
        completed = _cli(tmp_path, "--elements", product)
        assert completed.returncode != 0
        assert match in completed.stderr


def _cli(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - Fixed local Python command and fixture paths.
        [sys.executable, "-m", "spatialdata_io", "cosmx", "-i", "export", "-o", "cli-cells.zarr", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


class TestCosmxCalibration:
    """Use one supplied metric after the independently accepted placement mapping."""

    def test_physical_positions(self, tmp_path: Path) -> None:
        fixture = write_cosmx_dataset(tmp_path)
        tasks: list[str] = []
        with Callback(pretask=lambda key, *_: tasks.append(str(key))):
            result = cosmx(fixture.root, pixel_size_um=0.5)
        assert not tasks
        table = result.tables["table"]
        np.testing.assert_array_equal(
            table.obsm["spatial"], [[501, 2502.75], [503, 2501.25], [1501.125, 3502.5], [1503.125, 3501]]
        )
        np.testing.assert_array_equal(table.obsm["spatial_pixels"], [[2, 5], [6, 2], [2, 5], [6, 2]])
        np.testing.assert_array_equal(
            table.obsm["spatial_global_pixels"], [[1002, 5005.5], [1006, 5002.5], [3002.25, 7005], [3006.25, 7002]]
        )
        assert table.obs["spatial_pixel_frame"].tolist() == _FRAMES
        assert isinstance(table.obs["spatial_pixel_frame"].dtype, pd.CategoricalDtype)
        assert table.obs["spatial_pixel_frame"].cat.categories.tolist() == ["fov_2_pixels", "fov_10_pixels"]
        assert table.uns[POSITIONS_KEY]["coordinates"]["spatial_global_pixels"]["frame"] == "global_pixels"
        assert table.uns[POSITIONS_KEY]["coordinates"]["spatial"]["frame"] == "global"
        # Calibrated elements are in global micrometres only, never also in the pixel frame.
        assert set(result.coordinate_systems) == {"fov_2_pixels", "fov_10_pixels", "global"}
        for elements, key in ((result.images, "fov_2_composite_image"), (result.labels, "fov_2_cell_labels")):
            element = elements[key]
            transform = get_transformation(element, to_coordinate_system="global")
            assert isinstance(transform, BaseTransformation)
            # Source landmark at row 1, column 2; raster centers are corner-based.
            actual = transform.to_affine_matrix(("x", "y"), ("x", "y")) @ [2.5, 1.5, 1]
            np.testing.assert_array_equal(actual, [501, 2502.75, 1])
        points = result.points["transcripts"]
        transform = get_transformation(points, to_coordinate_system="global")
        assert isinstance(transform, BaseTransformation)
        np.testing.assert_array_equal(transform.to_affine_matrix(("x", "y"), ("x", "y")), np.diag([0.5, 0.5, 1]))
        np.testing.assert_array_equal(points.compute()[["x", "y"]].to_numpy()[0], [1002, 5005.625])

    @pytest.mark.parametrize("pixel_size_um", [None, 0.5])
    def test_coarse_positions_compose_with_cell_bounds_and_point_frames(
        self, tmp_path: Path, pixel_size_um: float | None
    ) -> None:
        fixture = write_cosmx_dataset(tmp_path)
        # Whole-pixel origins straddle the true origins: above FOV 2 Y and below FOV 10 X.
        (fixture.root / "Run_1_fov_positions_file.csv").write_text("fov,x_px,y_px\n2,1000,5001\n10,3000,7000\n")
        result = cosmx(fixture.root, pixel_size_um=pixel_size_um)
        scale = 1.0 if pixel_size_um is None else pixel_size_um
        table = result.tables["table"]
        points = result.points["transcripts"]
        events = points.compute()
        pixels = numeric_array(table.obsm["spatial_global_pixels"])
        np.testing.assert_array_equal(
            pixels,
            [global_xy(fov, cell, "flat_2021") for fov in POSITIONS for cell in LANDMARKS],
        )
        global_frame = "global_pixels" if pixel_size_um is None else "global"
        if pixel_size_um is not None:
            np.testing.assert_array_equal(table.obsm["spatial"], pixels * scale)
        for index, fov in enumerate(POSITIONS):
            # Bounds combine the half printed units of the local and global cell centers.
            half = np.array([0.1 if fov == 2 else 0.055, 0.1])
            for cell, (row, column) in LANDMARKS.items():
                center = np.array([column + 0.5, row + 0.5, 1.0])
                expected = pixels[index * 2 + cell - 1]
                for raster in (result.images[f"fov_{fov}_composite_image"], result.labels[f"fov_{fov}_cell_labels"]):
                    observed = (_transform(raster, global_frame) @ center)[:2] / scale
                    assert np.all(np.abs(observed - expected) <= half)
                    np.testing.assert_array_equal(
                        (_transform(raster, f"fov_{fov}_pixels") @ center)[:2], local_xy(cell)
                    )
            selected = events[events["fov"] == fov]
            native = np.column_stack([selected["x"], selected["y"], np.ones(len(selected))])
            local = (_transform(points, f"fov_{fov}_pixels") @ native.T).T[:, :2]
            assert np.all(np.abs(local - selected[["x_local", "y_local"]].to_numpy()) <= half)
            global_points = (_transform(points, global_frame) @ native.T).T[:, :2]
            np.testing.assert_array_equal(global_points, native[:, :2] * scale)

    def test_current_pancreas_grid_is_not_a_translation(self, tmp_path: Path) -> None:
        # Original manufacturer S0_metadata_file.csv.gz first ten XY rows:
        # https://objects.liquidweb.services/smi-public/wtx_manuscript/pancreas_discovery/index_pancreas.html
        fixture = write_cosmx_dataset(tmp_path, rasters=False, positions=False)
        coordinates = [
            (705, 23, 58294, 80841),
            (995, 25, 58583, 80839),
            (779, 45, 58368, 80819),
            (4056, 38, 61637, 80826),
            (885, 28, 58474, 80836),
            (1060, 30, 58648, 80834),
            (1674, 42, 59261, 80822),
            (4097, 64, 61678, 80800),
            (4164, 70, 61745, 80794),
            (850, 50, 58439, 80814),
        ]
        metadata = pd.DataFrame(
            coordinates, columns=["CenterX_local_px", "CenterY_local_px", "CenterX_global_px", "CenterY_global_px"]
        )
        metadata.insert(0, "cell_ID", range(1, 11))
        metadata.insert(0, "fov", 1)
        metadata.to_csv(fixture.root / "Run_1_metadata_file.csv", index=False)
        with pytest.raises(ReaderFormatError, match="inconsistent with any translation"):
            cosmx(fixture.root, pixel_size_um=0.120280945)

    def test_signed_table_only_and_stage_only_positions(self, tmp_path: Path) -> None:
        fixture = write_cosmx_dataset(tmp_path, profile="atomx", rasters=False)
        result = cosmx(fixture.root, pixel_size_um=0.5)
        np.testing.assert_array_equal(
            result.tables["table"].obsm["spatial"],
            [[501, 2497.75], [503, 2499.25], [1501.125, 3497.5], [1503.125, 3499]],
        )

    def test_physical_overflow(self, tmp_path: Path) -> None:
        fixture = write_cosmx_dataset(tmp_path, rasters=False)
        with np.errstate(over="ignore"), pytest.raises(ValueError, match="nonfinite physical"):
            cosmx(fixture.root, pixel_size_um=1e308)

    @pytest.mark.parametrize("raster_mode", ["images", "labels"])
    def test_raster_affine_overflow_fails_even_with_finite_physical_cells(
        self, tmp_path: Path, raster_mode: str
    ) -> None:
        fixture = write_cosmx_dataset(tmp_path, positions=False)
        shutil.rmtree(fixture.root / ("CellLabels" if raster_mode == "images" else "CellComposite"))
        path = fixture.root / "Run_1_metadata_file.csv"
        metadata = pd.read_csv(path)
        local = np.array([-1e308, -9e307] * 2)
        global_ = np.array([0, 1e307] * 2)
        # Both rows determine a positive finite offset near 1e308. Scaling
        # the small global cell positions is safe, but scaling that offset is not.
        assert np.isfinite(global_ * 2).all()
        metadata["CenterX_local_px"] = [f"{value:.1f}" for value in local]
        metadata["CenterX_global_px"] = [f"{value:.1f}" for value in global_]
        metadata.to_csv(path, index=False)
        tasks: list[object] = []
        with (
            np.errstate(all="raise"),
            Callback(posttask=lambda *args: tasks.append(args)),
            pytest.raises(ReaderFormatError, match="nonfinite global raster affine"),
        ):
            cosmx(fixture.root, pixel_size_um=2)
        assert not tasks


class TestCosmxPathPolicy:
    """Discovered artifacts follow the dataset root's symlink policy."""

    def test_out_of_root_symlinks_require_the_relaxed_policy(
        self, tmp_path: Path, link_outside_root: Callable[[Path], Path]
    ) -> None:
        fixture = write_cosmx_dataset(tmp_path)
        expected = cosmx(fixture.root)
        link_outside_root(fixture.root / f"{fixture.file_prefix}_exprMat_file.csv")
        link_outside_root(fixture.root / "CellComposite" / "CellComposite_F002.png")

        with pytest.raises(ReaderFormatError, match="path_policy='relaxed'"):
            cosmx(fixture.root)

        assert_spatial_data_objects_are_identical(cosmx(fixture.root, path_policy="relaxed"), expected)


class TestCosmxMetadataColumns:
    """Metadata header names SpatialData cannot store are sanitized once, with one warning."""

    def test_unusable_names_are_repaired_and_round_trip(self, tmp_path: Path) -> None:
        fixture = write_cosmx_dataset(tmp_path / "input")
        path = fixture.root / "Run_1_metadata_file.csv"
        metadata = pd.read_csv(path)
        metadata["Mean.CD45 RO"] = [1.5, 2.5, 3.5, 4.5]
        metadata["Region"] = ["a", "b", "c", "d"]
        metadata.to_csv(path, index=False)
        with pytest.warns(UserWarning, match="cell metadata CSV") as caught:
            result = cosmx(fixture.root)
        assert len(caught) == 1
        table = result.tables["table"]
        assert table.obs["Mean.CD45_RO"].tolist() == [1.5, 2.5, 3.5, 4.5]
        assert table.obs["Region_1"].tolist() == ["a", "b", "c", "d"]
        assert get_table_keys(table) == (["fov_2_cell_labels", "fov_10_cell_labels"], "region", "cell_ID")
        result.write(tmp_path / "output.zarr")
        restored = read_zarr(tmp_path / "output.zarr").tables["table"]
        assert restored.obs["Mean.CD45_RO"].tolist() == [1.5, 2.5, 3.5, 4.5]
        assert restored.obs["Region_1"].tolist() == ["a", "b", "c", "d"]


def test_all_available_products(tmp_path: Path) -> None:
    root = tmp_path / "input"
    root.mkdir()
    write_cosmx_dataset(root)
    expected = cosmx(root, elements=("table", "transcripts", "composite_images", "cell_labels"))
    check_all_products("cosmx", root, tmp_path / "available.zarr", expected)


def test_all_partial_export(tmp_path: Path) -> None:
    write_cosmx_dataset(tmp_path, rasters=False)
    (tmp_path / "Run_1_tx_file.csv").unlink()
    result = cosmx(tmp_path, elements="all")
    assert list(result.tables) == ["table"]
    assert not result.points
    assert not result.labels
    (tmp_path / "Run_1_exprMat_file.csv").unlink()
    with pytest.raises(ReaderFormatError, match="no available"):
        cosmx(tmp_path, elements="all")


def test_docstring_cosmx(tmp_path: Path, run_docstring: RunDocstring) -> None:
    write_cosmx_dataset(tmp_path / "export", file_prefix="Lung 5")
    run_docstring(cosmx)
