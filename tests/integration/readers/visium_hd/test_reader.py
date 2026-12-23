"""Synthetic public-reader contracts for supported Space Ranger layouts."""

from __future__ import annotations

import errno
import json
import shutil
from pathlib import Path
from traceback import format_exception_only
from typing import TYPE_CHECKING, Literal

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import tifffile
from anndata.tests.helpers import assert_equal
from dask.callbacks import Callback
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import csr_array, csr_matrix, spmatrix
from spatialdata import read_zarr
from spatialdata.models import get_table_keys
from spatialdata.testing import assert_spatial_data_objects_are_identical
from spatialdata.transformations import BaseTransformation, get_transformation
from xarray import DataArray

from spatialdata_io import visium_hd
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.visium_hd import _metadata, _reader
from tests._assertions import json_object, numeric_array
from tests._fixtures.positions import assert_position_roundtrip
from tests.integration._coordinates import before_and_after, check_grid, check_mapping
from tests.integration._elements import check_all_products
from tests.integration._tables import assert_table_roundtrip
from tests.integration.readers.visium_hd._fixtures import (
    CELL_IDS,
    GENOMES,
    HOMOGRAPHY,
    MICRONS_PER_PIXEL,
    _write_png,
    double_pixel_size,
    invalidate_polygons,
    write_bundle,
    write_counts,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from pytest_mock import MockerFixture
    from spatialdata import SpatialData

    from tests.integration._docstrings import RunDocstring


# A native site (col, row) lands at microscope pixel (4 + 4 col, 80 - 4 row).
# At 0.5 µm per pixel the first site is (2, 40) µm and Y decreases down the array.
_REFLECTED = np.array([[4, 0, 4], [0, -4, 80], [0, 0, 1]], dtype=np.float64)


@pytest.mark.parametrize("null_pair", [None, "microscope"])
def test_slide_landmarks(tmp_path: Path, null_pair: Literal["microscope"] | None) -> None:
    root = tmp_path / "run"
    write_bundle(root, sizes=(2, 8), images=True, fullres="root", microscope=_REFLECTED, null_pair=null_pair)
    data = visium_hd(root, fullres_image_file="tissue_image.tif", elements="all")
    for result in before_and_after(data, tmp_path / "slide.zarr"):
        for name, pitch in (("fullres_image", 0.5), ("hires_image", 1), ("lowres_image", 2)):
            check_grid(result.images[name], "global", first=(pitch / 2, pitch / 2), spacing=(pitch, pitch))
        # CytAssist (2, 3) is the same site, so its 48-pixel footprint spans Y = 43 to -5 µm.
        check_grid(result.images["cytassist_image"], "global", first=(0.5, -4.5), spacing=(1, 1))
        for name, first, size in (("square_002um", (2, 40), 2), ("square_008um", (5, 37), 8)):
            check_grid(result.labels[name], "global", first=first, spacing=(size, -size))
            table = result.tables[name + "_table"]
            xy = np.column_stack((table.obs["array_col"], table.obs["array_row"]))
            assert_allclose(numeric_array(table.obsm["spatial"]), first + xy * (size, -size))
        for kind in ("cell", "nucleus"):
            table = result.tables[kind + "_table"]
            shapes = result.shapes[kind + "_boundaries"]
            centres = shapes.loc[table.obs["instance_id"].to_numpy()].geometry.centroid
            expected = [[10, 10], [5, 10]]
            assert_allclose(numeric_array(table.obsm["spatial"]), expected)
            check_mapping(get_transformation(shapes, "global"), np.column_stack((centres.x, centres.y)), expected)


class TestSourcePoints:
    """Check supplied image positions without extrapolating a physical grid."""

    @staticmethod
    def _check_unregistered(data: SpatialData) -> None:
        record = json_object(data.attrs, "spatialdata_io")
        assert "elements" not in record
        dataset = json_object(record, "dataset")
        assert dataset["bin_geometry"] == "source_points"
        assert dataset["registration"] == {
            "transform_source": "unregistered",
            "frame": "fullres_pixels",
            "units": "pixel",
        }

    def test_auto_multiple_sizes(self, tmp_path: Path, recwarn: pytest.WarningsRecorder) -> None:
        bundle = write_bundle(tmp_path, sizes=(16, 6, 8), segmented=False, microscope=_REFLECTED)

        with pytest.warns(UserWarning, match="no native 2 µm grid.*6 µm grid") as caught:
            result = visium_hd(tmp_path)
        assert len([w for w in caught if "no native" in str(w.message)]) == 1
        assert result.coordinate_systems == ["global"]
        assert list(result.labels) == ["square_006um", "square_008um", "square_016um"]

        for size in (6, 8, 16):
            name = f"square_{size:03d}um"
            table = result.tables[name + "_table"]
            assert get_table_keys(table) == (name, "region", "instance_id")
            assert isinstance(table.X, csr_array)
            assert_array_equal(table.X.toarray(), bundle.raw[size][bundle.filtered_rows[size]])

        for data in before_and_after(result, tmp_path / "coarse.zarr"):
            record = json_object(data.attrs, "spatialdata_io")
            assert "elements" not in record
            dataset = json_object(record, "dataset")
            assert dataset["bin_geometry"] == "labels"
            assert dataset["bin_counts"] == "filtered"
            assert dataset["registration"] == {
                "transform_source": "coarse_positions",
                "frame": "global",
                "units": "micrometer",
                "reference_bin_size_um": 6,
                "image_affine_max_residual_um": pytest.approx(0, abs=1e-10),
                "image_affine_rms_residual_um": pytest.approx(0, abs=1e-10),
            }
            source = json_object(dataset, "source")
            assert source["microns_per_pixel"] == MICRONS_PER_PIXEL
            for size in (6, 8, 16):
                assert json_object(source, "bins", f"square_{size:03d}um") == {
                    "bin_size_um": size,
                    "tissue_hires_scalef": 0.5,
                    "tissue_lowres_scalef": 0.25,
                }
                first = (1 + size / 2, 41 - size / 2)
                check_grid(data.labels[f"square_{size:03d}um"], "global", first=first, spacing=(size, -size))

        explicit = visium_hd(tmp_path, bin_geometry="source_points")
        assert explicit.coordinate_systems == ["fullres_pixels"]
        assert list(explicit.points) == list(result.labels)
        assert list(explicit.tables) == list(result.tables)
        for name, points in explicit.points.items():
            table = explicit.tables[name + "_table"]
            assert get_table_keys(table) == (name, "region", "instance_id")
            assert table.obs_names.equals(result.tables[name + "_table"].obs_names)
            assert_array_equal(points.compute().index, table.obs["instance_id"], strict=True)
        assert not any("no native" in str(w.message) for w in recwarn)

        with pytest.warns(UserWarning, match="16 µm grid"):
            raw = visium_hd(tmp_path, elements=("bins",), bin_sizes=(16,), bin_counts="raw", bin_geometry="squares")
        shape = raw.shapes["square_016um"]
        assert_allclose(shape.geometry.area, 256)
        xy = numeric_array(raw.tables["square_016um_table"].obsm["spatial"])
        assert_allclose(np.linalg.norm(xy[1] - xy[0]), 16)
        assert_allclose(xy, np.column_stack((shape.geometry.centroid.x, shape.geometry.centroid.y)))

        matrix = raw.tables["square_016um_table"].X
        assert isinstance(matrix, csr_array)
        assert_array_equal(matrix.toarray(), bundle.raw[16])

    @pytest.mark.parametrize(("elements", "rows"), [(None, [0, 1, 6, 7]), ("all", [0, 1, 2, 3, 4, 5])])
    def test_insufficient_landmarks(
        self, tmp_path: Path, elements: Literal["all"] | None, rows: list[int], mocker: MockerFixture
    ) -> None:
        # A 2 x 2 grid has no spare landmark. A 1 x 6 grid has no second dimension.
        bundle = write_bundle(tmp_path, sizes=(6,), segmented=False)
        path = tmp_path / "binned_outputs/square_006um"
        positions = path / "spatial/tissue_positions.parquet"
        subset = pq.read_table(positions).take(rows)
        pq.write_table(subset, positions, write_statistics=False)
        write_counts(
            path / "filtered_feature_bc_matrix.h5", bundle.raw[6][[0]], subset["barcode"][:1].to_pylist(), "4.1.0"
        )

        reads = mocker.spy(pq.ParquetFile, "iter_batches")
        with pytest.warns(UserWarning, match="too few independent sites.*fullres_pixels"):
            result = visium_hd(tmp_path, elements=elements)
        assert [call.kwargs["columns"] for call in reads.call_args_list] == [
            ["array_row", "array_col"],
            ["barcode", "in_tissue", "array_row", "array_col", "pxl_row_in_fullres", "pxl_col_in_fullres"],
        ]
        assert list(result.points) == ["square_006um"]
        for data in before_and_after(result, tmp_path / "unregistered.zarr"):
            self._check_unregistered(data)
            points = data.points["square_006um"]
            assert data.coordinate_systems == ["fullres_pixels"]
            assert "spatial" not in data.tables["square_006um_table"].obsm
            xy = points.compute()[["x", "y"]].to_numpy()
            source = [[subset[key][0].as_py() for key in ("pxl_col_in_fullres", "pxl_row_in_fullres")]]
            check_mapping(get_transformation(points, "fullres_pixels"), xy, source)

        with pytest.raises(ReaderFormatError, match="more than four sites"):
            visium_hd(tmp_path, elements=elements, bin_geometry="labels")

    @pytest.mark.parametrize("problem", ["shift", "extent"])
    def test_cross_resolution_validation(self, tmp_path: Path, problem: str, recwarn: pytest.WarningsRecorder) -> None:
        bundle = write_bundle(tmp_path, sizes=(6, 16), segmented=False)
        directory = tmp_path / "binned_outputs/square_016um"
        path = directory / "spatial/tissue_positions.parquet"
        source = pq.read_table(path)

        if problem == "extent":
            source = source.take([0])
            write_counts(
                directory / "filtered_feature_bc_matrix.h5", bundle.raw[16][[0]], source["barcode"].to_pylist(), "4.1.0"
            )
        else:
            field = "pxl_col_in_fullres"
            source = source.set_column(
                source.schema.get_field_index(field), source.schema.field(field), pa.array(source[field].to_numpy() + 1)
            )

        pq.write_table(source, path)
        with pytest.raises(ReaderFormatError, match="common native extent" if problem == "extent" else "cross-bin"):
            visium_hd(tmp_path)
        assert not any("Fitted registration" in str(w.message) for w in recwarn)

        # Both grids are internally valid and can report their measured pixels independently.
        pixels = visium_hd(tmp_path, bin_geometry="source_points")
        assert list(pixels.points) == ["square_006um", "square_016um"]
        rows = [0] if problem == "extent" else bundle.filtered_rows[16]
        assert_array_equal(pixels.points["square_016um"].compute()["x"], source["pxl_col_in_fullres"].take(rows))

    def test_auto_preserves_required_products(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, sizes=(16,), segmented=False)

        with pytest.raises(FileNotFoundError) as missing:
            visium_hd(tmp_path, elements=("bins", "hires_image"))
        assert missing.value.errno == errno.ENOENT
        assert missing.value.filename == str(tmp_path / "binned_outputs/square_002um")
        with pytest.raises(ReaderFormatError, match="missing sizes"):
            visium_hd(tmp_path, bin_sizes=(2, 16))

        (tmp_path / "binned_outputs/square_002um").mkdir()
        with pytest.raises(FileNotFoundError) as caught:
            visium_hd(tmp_path, bin_sizes=(16,))
        assert caught.value.filename == str(tmp_path / "binned_outputs/square_002um/spatial/tissue_positions.parquet")

    @pytest.mark.parametrize("statistics", [True, False])
    def test_selected_pixel_rows(self, tmp_path: Path, *, statistics: bool) -> None:
        bundle = write_bundle(tmp_path, sizes=(8,), segmented=False)
        (tmp_path / "feature_slice.h5").unlink()
        base = tmp_path / "binned_outputs/square_008um"
        (base / "raw_feature_bc_matrix.h5").unlink()
        path = base / "spatial/tissue_positions.parquet"
        source = pq.read_table(path)
        # Full-resolution positions may have no physical registration evidence.
        x = np.arange(len(source), dtype=np.float64) * 1.25 + 3
        y = x / 2 + 17
        for field, values in (("pxl_col_in_fullres", x), ("pxl_row_in_fullres", y)):
            source = source.set_column(
                source.schema.get_field_index(field), source.schema.field(field), pa.array(values)
            )
        pq.write_table(source.take(list(reversed(range(len(source))))), path, write_statistics=statistics)
        result = visium_hd(tmp_path, elements=("bins",), bin_sizes=(8,), bin_geometry="source_points")
        assert result.coordinate_systems == ["fullres_pixels"]
        table = result.tables["square_008um_table"]
        selected = bundle.filtered_rows[8]
        assert isinstance(table.X, csr_array)
        assert_array_equal(table.X.toarray(), bundle.raw[8][selected])
        assert_array_equal(table.obs_names, source["barcode"].take(selected).to_pylist())
        for data in before_and_after(result, tmp_path / "source.zarr"):
            self._check_unregistered(data)
            points = data.points["square_008um"]
            table = data.tables["square_008um_table"]
            rows = points.compute()
            assert_array_equal(table.obs["instance_id"], rows.index)
            xy = rows[["x", "y"]].to_numpy()
            assert_array_equal(xy, np.column_stack((x, y))[selected])
            check_mapping(get_transformation(points, "fullres_pixels"), xy, xy)
            assert_array_equal(table.obsm["spatial_pixels"], xy)
            assert "spatial" not in table.obsm
            assert table.uns["spatialdata_io_positions"]["coordinates"]["spatial_pixels"]["units"] == "pixel"
        with pytest.raises(ReaderFormatError):
            visium_hd(tmp_path, elements=("bins",), bin_sizes=(8,), bin_geometry="squares")
        (tmp_path / "binned_outputs/square_002um").touch()
        (tmp_path / "feature_slice.h5").touch()
        again = visium_hd(tmp_path, elements=("bins",), bin_sizes=(8,), bin_geometry="source_points")
        assert_spatial_data_objects_are_identical(result, again)

    @pytest.mark.parametrize("problem", ["hole", "duplicate", "nan", "scale", "missing_scale", "missing_barcode"])
    def test_integrity(self, tmp_path: Path, problem: str) -> None:
        write_bundle(tmp_path, sizes=(8,), segmented=False)
        base = tmp_path / "binned_outputs/square_008um"
        path = base / "spatial/tissue_positions.parquet"
        source = pq.read_table(path)
        if problem == "hole":
            pq.write_table(source.take([0, *range(2, len(source))]), path)
        elif problem == "duplicate":
            pq.write_table(source.take([0, 2, *range(2, len(source))]), path)
        elif problem == "nan":
            column = source.schema.get_field_index("pxl_row_in_fullres")
            values = source.column(column).to_pylist()
            values[1] = np.nan
            pq.write_table(source.set_column(column, source.schema.field(column), pa.array(values)), path)
        elif problem == "missing_barcode":
            with h5py.File(base / "filtered_feature_bc_matrix.h5", "r+") as h:
                h["matrix/barcodes"][0] = b"s_008um_00008_00009-1"
        elif problem == "scale":
            (base / "spatial/scalefactors_json.json").write_text("{}")
        else:
            (base / "spatial/scalefactors_json.json").unlink()
        with pytest.raises(FileNotFoundError if problem == "missing_scale" else ReaderFormatError) as caught:
            visium_hd(tmp_path, elements=("bins",), bin_sizes=(8,), bin_geometry="source_points")
        if problem in {"missing_barcode", "nan"}:
            source_path = base / "filtered_feature_bc_matrix.h5" if problem == "missing_barcode" else path
            assert any(str(source_path) in note for note in caught.value.__notes__)


class TestVisiumHD:
    @pytest.mark.parametrize(
        ("version", "segmented", "sizes", "prefix", "feature_slice_name", "null_pair"),
        [
            ("3.0.0", False, (2, 8, 16), "", "hd_feature_slice.h5", None),
            ("3.1.0", False, (2, 8, 16), "", "feature_slice.h5", None),
            ("4.0.1", True, (2, 8, 16), "", "feature_slice.h5", None),
            ("4.1.0", True, (2, 6), "", "feature_slice.h5", None),
            ("4.1.0", False, (2, 8), "sample_", "feature_slice.h5", None),
            ("4.1.0", False, (2, 8), "", "feature_slice.h5", "microscope"),
            ("4.1.0", False, (2, 8), "", "feature_slice.h5", "cytassist"),
        ],
    )
    def test_layouts(  # noqa: PLR0913, RUF100 - Parametrized layout and version contract.
        self,
        tmp_path: Path,
        *,
        version: str,
        segmented: bool,
        sizes: tuple[int, ...],
        prefix: str,
        feature_slice_name: Literal["feature_slice.h5", "hd_feature_slice.h5"],
        null_pair: Literal["microscope", "cytassist"] | None,
    ) -> None:
        bundle = write_bundle(
            tmp_path,
            version=version,
            segmented=segmented,
            sizes=sizes,
            prefix=prefix,
            feature_slice_name=feature_slice_name,
            null_pair=null_pair,
        )
        if null_pair == "microscope":
            with pytest.warns(UserWarning, match="null microscope transforms.*Fitted"):
                result = visium_hd(bundle.root, bin_geometry="squares")
            registration = "positions"
        else:
            result = visium_hd(bundle.root, bin_geometry="squares")
            registration = "feature_slice"
        record = json_object(result.attrs, "spatialdata_io")
        assert "format_version" not in record
        assert "elements" not in record
        dataset = json_object(record, "dataset")
        assert json_object(dataset, "registration")["transform_source"] == registration
        bin_names = {f"square_{size:03d}um" for size in sizes}
        assert set(result.tables) == {f"{name}_table" for name in bin_names} | ({"cell_table"} if segmented else set())
        assert set(result.shapes) == bin_names | ({"cell_boundaries", "nucleus_boundaries"} if segmented else set())
        assert result.coordinate_systems == ["global"]
        assert "library_id" not in dataset
        assert dataset["bin_geometry"] == "squares"
        assert dataset["source"] == {
            "spaceranger_version": version,
            "spaceranger_version_labels": [f"spaceranger-{version}"],
            "count_matrix": {"format_versions": [2]},
            "feature_slice": {"format_version": "0.1.0"},
            "microns_per_pixel": MICRONS_PER_PIXEL,
        }
        for size in sizes:
            table = result.tables[f"square_{size:03d}um_table"]
            assert isinstance(table.X, csr_array)
            assert not isinstance(table.X, spmatrix)
            assert_array_equal(table.X.toarray(), bundle.raw[size][bundle.filtered_rows[size]])
            assert table.var_names.tolist() == ["Gene", "Gene-1", "Other"]
            assert table.var["genome"].tolist() == ["mouse", "human", "mouse"]
            assert table.var["feature_types"].tolist() == ["Gene Expression"] * 3
            assert numeric_array(table.obsm["spatial"]).dtype == np.float64
            assert table.uns["spatialdata_io_positions"]["coordinates"]["spatial"]["position"] == "nominal bin centre"
            transforms = get_transformation(result.shapes[f"square_{size:03d}um"], get_all=True)
            assert isinstance(transforms, dict)
            assert set(transforms) == {"global"}
        if segmented:
            table = result.tables["cell_table"]
            assert table.obs_names.tolist() == [CELL_IDS[1], CELL_IDS[0]]
            assert table.obs["instance_id"].dtype == np.uint32
            assert result.shapes["cell_boundaries"].index.dtype == np.uint32
            assert result.shapes["nucleus_boundaries"].index.dtype == np.uint32
            assert isinstance(table.X, csr_array)
            assert_array_equal(table.X.toarray(), bundle.cells[[1, 0]])

    def test_public_bin_selection_is_sorted_and_skips_unselected_counts(self, tmp_path: Path) -> None:
        bundle = write_bundle(tmp_path, segmented=False)
        (bundle.root / "binned_outputs/square_002um/filtered_feature_bc_matrix.h5").unlink()
        selected = [16, 8]

        result = visium_hd(bundle.root, bin_sizes=selected, bin_geometry="squares")

        assert selected == [16, 8]
        assert list(result.tables) == ["square_008um_table", "square_016um_table"]
        assert list(result.shapes) == ["square_008um", "square_016um"]
        assert not result.labels
        assert not result.images

    def test_empty_product_selection(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, segmented=False)
        with pytest.raises(ValueError, match="cannot be empty"):
            visium_hd(tmp_path, elements=())

    def test_round_trip(self, tmp_path: Path) -> None:
        bundle = write_bundle(tmp_path / "source")
        result = visium_hd(
            bundle.root, elements=("bins", "cell_table", "nucleus_table"), bin_sizes=(8,), bin_geometry="squares"
        )
        destination = tmp_path / "output.zarr"
        result.write(destination)
        restored = read_zarr(destination)
        assert restored.attrs == result.attrs
        assert set(restored.tables) == set(result.tables)
        assert set(restored.shapes) == set(result.shapes)
        for name, shapes in result.shapes.items():
            assert restored.shapes[name].index.dtype == shapes.index.dtype == np.uint32
            assert_array_equal(restored.shapes[name].index, shapes.index)
        for name, table in result.tables.items():
            assert restored.tables[name].obs["instance_id"].dtype == table.obs["instance_id"].dtype == np.uint32
            assert_array_equal(restored.tables[name].obs["instance_id"], table.obs["instance_id"])
            assert_equal(
                restored.tables[name].uns["spatialdata_io_positions"], table.uns["spatialdata_io_positions"], exact=True
            )
            assert_position_roundtrip(table, tmp_path / name)
            assert isinstance(table.X, csr_array)
            restored_x = restored.tables[name].X
            assert isinstance(restored_x, (csr_array, csr_matrix))
            assert_array_equal(restored_x.toarray(), table.X.toarray())
            assert restored.tables[name].obs_names.equals(table.obs_names)


class TestNucleusCounts:
    @pytest.mark.parametrize("kind", ["raw", "filtered"])
    def test_nucleus_population_and_raw_counts(self, tmp_path: Path, kind: Literal["raw", "filtered"]) -> None:
        bundle = write_bundle(tmp_path)
        result = visium_hd(bundle.root, elements=("cell_table", "nucleus_table"), cell_counts=kind)
        indices = [0, 1, 2] if kind == "raw" else [1, 0]
        table = result.tables["nucleus_table"]
        assert table.obs_names.tolist() == [CELL_IDS[i] for i in indices]
        assert isinstance(table.X, csr_array)
        assert_array_equal(table.X.toarray(), bundle.nuclei[indices])
        cell_x = result.tables["cell_table"].X
        assert isinstance(cell_x, csr_array)
        assert_array_equal(cell_x.toarray(), bundle.cells[indices])
        cells = result.tables["cell_table"]
        cells.var_names = ["A", "B", "C"]
        cells.obs["score"] = 1
        assert table.var_names.tolist() == ["Gene", "Gene-1", "Other"]
        assert "score" not in table.obs

    def test_nuclei_without_cell_polygons(self, tmp_path: Path) -> None:
        bundle = write_bundle(tmp_path, sizes=(2,))
        (tmp_path / "segmented_outputs/cell_segmentations.geojson").unlink()
        result = visium_hd(tmp_path, elements=("nucleus_table",))
        assert set(result.shapes) == {"nucleus_boundaries"}
        assert set(result.tables) == {"nucleus_table"}
        table = result.tables["nucleus_table"]
        assert isinstance(table.X, csr_array)
        assert_array_equal(table.X.toarray(), bundle.nuclei[[1, 0]])

    @pytest.mark.parametrize("version", ["4.0.1", "4.1.0"])
    def test_reordered_nullable_mapping_with_bin_labels(self, tmp_path: Path, version: str) -> None:
        bundle = write_bundle(tmp_path, version=version, sizes=(2,))
        mapping = tmp_path / "segmented_outputs/barcode_mappings.parquet"
        source = pq.read_table(mapping)
        # Remove the first cell's sole nucleus assignment without removing its
        # cell population; the second cell still receives its out-of-tissue bin.
        assigned = source["cell_id"].to_pylist()
        assigned[1] = None
        source = source.set_column(source.schema.get_field_index("cell_id"), "cell_id", pa.array(assigned))
        for name in ("in_cell", "in_nucleus"):
            values = source[name].to_numpy().copy()
            values[1] = False
            source = source.set_column(source.schema.get_field_index(name), name, pa.array(values))
        pq.write_table(source.take(pa.array(list(reversed(range(source.num_rows))))), mapping, row_group_size=13)

        result = visium_hd(
            bundle.root, elements=("bins", "cell_table", "nucleus_table"), bin_sizes=(2,), bin_geometry="labels"
        )

        assert set(result.tables) == {"square_002um_table", "cell_table", "nucleus_table"}
        assert set(result.labels) == {"square_002um"}
        assert result.coordinate_systems == ["global"]
        table = result.tables["nucleus_table"]
        assert table.obs_names.tolist() == [CELL_IDS[1], CELL_IDS[0]]
        assert table.obs["instance_id"].tolist() == [2, 1]
        assert table.var_names.tolist() == ["Gene", "Gene-1", "Other"]
        assert get_table_keys(table) == ("nucleus_boundaries", "region", "instance_id")
        assert isinstance(table.X, csr_array)
        assert table.X.dtype == np.dtype(np.float32)
        assert_array_equal(table.X.toarray(), [[0, 0, 4], [0, 0, 0]])
        bins = result.tables["square_002um_table"]
        assert numeric_array(bins.obsm["spatial"]).dtype == np.dtype(np.float64)
        assert_array_equal(bins.obs["instance_id"], [1, 2, 3, 4])

    @pytest.mark.parametrize(
        ("source_dtype", "first", "second", "expected"),
        [("int32", 2**24, 1, 2**24 + 1), ("uint32", 2**32 - 1, 2, 2**32 + 1)],
    )
    def test_distinct_h5_bins_feed_exact_nucleus_reconstruction(
        self, tmp_path: Path, source_dtype: str, first: int, second: int, expected: int
    ) -> None:
        bundle = write_bundle(tmp_path, sizes=(2,))
        baseline = visium_hd(bundle.root, elements=("cell_table", "nucleus_table")).tables["nucleus_table"]
        positions = numeric_array(baseline.obsm["spatial"])
        path = bundle.root / "binned_outputs/square_002um/raw_feature_bc_matrix.h5"
        with h5py.File(path, "r+") as handle:
            data = handle["matrix/data"][:].astype(source_dtype)
            indptr = handle["matrix/indptr"][:]
            # Distinct raw bins 0 and 1 contribute to one nucleus. Each
            # stores Gene-1 once, so aggregation is across source barcodes.
            data[int(indptr[0]) + 1] = second
            data[int(indptr[1])] = first
            del handle["matrix/data"]
            handle.create_dataset("matrix/data", data=data)
        mapping_path = bundle.root / "segmented_outputs/barcode_mappings.parquet"
        mapping = pq.read_table(mapping_path)
        members = mapping["in_nucleus"].to_pylist()
        members[0] = True
        pq.write_table(
            mapping.set_column(mapping.schema.get_field_index("in_nucleus"), "in_nucleus", pa.array(members)),
            mapping_path,
        )

        result = visium_hd(bundle.root, elements=("cell_table", "nucleus_table"))

        table = result.tables["nucleus_table"]
        assert isinstance(table.X, csr_array)
        assert table.X.dtype == np.dtype(np.float64)
        assert table.X.has_canonical_format
        assert_array_equal(table.X.toarray(), [[0, 0, 4], [1, expected, 0]])
        assert table.obs_names.tolist() == [CELL_IDS[1], CELL_IDS[0]]
        assert table.var_names.tolist() == ["Gene", "Gene-1", "Other"]
        assert get_table_keys(table) == ("nucleus_boundaries", "region", "instance_id")
        assert table.obs["instance_id"].tolist() == result.shapes["nucleus_boundaries"].index.tolist()
        assert_array_equal(table.obsm["spatial"], positions)
        cell_expression = result.tables["cell_table"].X
        assert isinstance(cell_expression, csr_array)
        assert_array_equal(cell_expression.toarray(), bundle.cells[[1, 0]])

    @pytest.mark.parametrize(
        ("artifact", "key"),
        [
            ("binned_outputs/square_002um/raw_feature_bc_matrix.h5", "square_002um_table"),
            ("segmented_outputs/filtered_feature_cell_matrix.h5", "cell_table"),
        ],
    )
    def test_nucleus_feature_columns_name_the_incomplete_source(self, tmp_path: Path, artifact: str, key: str) -> None:
        write_bundle(tmp_path, sizes=(2,))
        path = tmp_path / artifact
        with h5py.File(path, "r+") as handle:
            del handle["matrix/features/genome"]
            handle["matrix/features/Genome"] = np.asarray(GENOMES, dtype="S")
            handle["matrix/features/probe ids"] = [True, False, True]

        # Both inputs remain usable on their own. Only aggregation needs a genome.
        repairs = "'Genome' -> 'Genome_1', 'probe ids' -> 'probe_ids_1'"
        with pytest.warns(UserWarning, match=repairs):
            result = visium_hd(tmp_path, elements=("bins", "cell_table"), bin_counts="raw")
        var = result.tables[key].var
        assert list(var) == ["gene_ids", "feature_types", "Genome_1", "probe_ids_1"]
        assert var["probe_ids_1"].tolist() == [True, False, True]

        with (
            pytest.warns(UserWarning, match=repairs),
            pytest.raises(ReaderFormatError, match=r"missing feature columns.*genome") as caught,
        ):
            visium_hd(tmp_path, elements=("cell_table", "nucleus_table"))

        assert any(str(path) in note for note in caught.value.__notes__)

    def test_nucleus_aggregation_compares_only_the_source_genome(self, tmp_path: Path) -> None:
        """Changing an extra tag must neither block a match nor hide a genuine mismatch."""
        bundle = write_bundle(tmp_path, sizes=(2,))
        cells = tmp_path / "segmented_outputs/filtered_feature_cell_matrix.h5"
        raw = tmp_path / "binned_outputs/square_002um/raw_feature_bc_matrix.h5"
        with h5py.File(cells, "r+") as handle:
            handle["matrix/features/Genome"] = [b"cell"] * 3
        with h5py.File(raw, "r+") as handle:
            handle["matrix/features/Genome"] = [b"bin"] * 3

        with pytest.warns(UserWarning, match="'Genome' -> 'Genome_1'") as caught:
            result = visium_hd(tmp_path, elements=("bins", "cell_table", "nucleus_table"), bin_counts="raw")
        assert len(caught) == 2
        for key, tag in (("cell_table", "cell"), ("square_002um_table", "bin")):
            var = result.tables[key].var
            assert var["genome"].tolist() == list(GENOMES)
            assert var["Genome_1"].tolist() == [tag] * 3
        counts = result.tables["nucleus_table"].X
        assert isinstance(counts, csr_array)
        assert_array_equal(counts.toarray(), bundle.nuclei[[1, 0]])
        assert_table_roundtrip(result, tmp_path)

        with h5py.File(raw, "r+") as handle:
            handle["matrix/features/Genome"][:] = [b"cell"] * 3
            handle["matrix/features/genome"][0] = b"wrong"
        with (
            pytest.warns(UserWarning, match="'Genome' -> 'Genome_1'"),
            pytest.raises(ReaderFormatError, match="different feature IDs/order") as error,
        ):
            visium_hd(tmp_path, elements=("cell_table", "nucleus_table"))
        assert any(str(raw) in note for note in error.value.__notes__)

    @pytest.mark.parametrize("field", ["id", "genome", "feature_type"])
    def test_feature_mismatch_before_geometry_drops(self, tmp_path: Path, field: str) -> None:
        write_bundle(tmp_path, sizes=(2,))
        raw = tmp_path / "binned_outputs/square_002um/raw_feature_bc_matrix.h5"
        with h5py.File(raw, "r+") as handle:
            handle[f"matrix/features/{field}"][0] = b"wrong"
        invalidate_polygons(tmp_path, "cell", (1, 2, 3))
        with pytest.raises(ReaderFormatError, match="feature IDs") as error:
            visium_hd(tmp_path, elements=("cell_table", "nucleus_table"), invalid_geometries="drop")
        assert any(str(raw) in note for note in error.value.__notes__)

    def test_outside_grid_despite_matching_mapping(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, sizes=(2,))
        raw = tmp_path / "binned_outputs/square_002um/raw_feature_bc_matrix.h5"
        mapping = tmp_path / "segmented_outputs/barcode_mappings.parquet"
        outside = "s_002um_99999_99999-1"
        with h5py.File(raw, "r+") as data:
            data["matrix/barcodes"][1] = outside.encode()
        table = pq.read_table(mapping)
        names = table.column(0).to_pylist()
        names[1] = outside
        pq.write_table(table.set_column(0, table.field(0), pa.array(names)), mapping)
        with pytest.raises(ReaderFormatError, match="within grid") as error:
            visium_hd(tmp_path, elements=("nucleus_table",))
        assert any(str(raw) in note for note in error.value.__notes__)


class TestSegmentation:
    def test_default_raw_cell_population(self, tmp_path: Path) -> None:
        bundle = write_bundle(tmp_path, sizes=(2,))
        result = visium_hd(tmp_path, cell_counts="raw")
        cells = result.tables["cell_table"]
        assert cells.obs_names.tolist() == list(CELL_IDS)
        assert isinstance(cells.X, csr_array)
        assert_array_equal(cells.X.toarray(), bundle.cells)
        assert "nucleus_table" not in result.tables

        matrix = tmp_path / "segmented_outputs/raw_feature_cell_matrix.h5"
        matrix.unlink()
        with pytest.raises(FileNotFoundError) as error:
            visium_hd(tmp_path, cell_counts="raw")
        assert error.value.errno == errno.ENOENT
        assert error.value.filename == str(matrix)

    def test_raw_cell_counts_require_linked_nuclei_without_cell_polygons(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, sizes=(2,))
        (tmp_path / "segmented_outputs/cell_segmentations.geojson").unlink()
        with pytest.raises(ValueError, match="cell_counts requires cell_table or nucleus_table"):
            visium_hd(tmp_path, cell_counts="raw")

        result = visium_hd(tmp_path, elements="all", cell_counts="raw")
        assert "cell_table" not in result.tables
        assert result.tables["nucleus_table"].obs_names.tolist() == list(CELL_IDS)

    def test_unlinked_nuclei_follow_file_order_and_source_owners(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, sizes=(2,))
        path = tmp_path / "segmented_outputs/nucleus_segmentations.geojson"
        document = json.loads(path.read_text())
        document["features"].reverse()
        path.write_text(json.dumps(document))
        invalidate_polygons(tmp_path, "cell", (2,))

        result = visium_hd(tmp_path, elements=("cell_table", "nucleus_boundaries"), invalid_geometries="drop")

        assert result.tables["cell_table"].obs_names.tolist() == [CELL_IDS[0]]
        # Cell 3 has a valid polygon but no filtered expression row.
        assert result.shapes["nucleus_boundaries"].index.name == "cell_id"
        assert result.shapes["nucleus_boundaries"].index.tolist() == [3, 1]

    def test_distinct_drops_keep_reordered_centroids_and_counts_aligned(self, tmp_path: Path) -> None:
        bundle = write_bundle(tmp_path, sizes=(2,))
        original = visium_hd(tmp_path, elements=("cell_table", "nucleus_table"), cell_counts="raw")
        for kind, order in (("cell", (2, 0, 1)), ("nucleus", (1, 2, 0))):
            path = tmp_path / f"segmented_outputs/{kind}_segmentations.geojson"
            document = json.loads(path.read_text())
            document["features"] = [document["features"][i] for i in order]
            path.write_text(json.dumps(document))
        invalidate_polygons(tmp_path, "cell", (1,))
        invalidate_polygons(tmp_path, "nucleus", (3,))

        result = visium_hd(
            tmp_path, elements=("cell_table", "nucleus_table"), cell_counts="raw", invalid_geometries="drop"
        )

        for kind, rows, counts in (("cell", [1, 2], bundle.cells), ("nucleus", [1], bundle.nuclei)):
            table = result.tables[f"{kind}_table"]
            shapes = result.shapes[f"{kind}_boundaries"]
            assert table.obs_names.tolist() == [CELL_IDS[i] for i in rows]
            assert shapes.index.name == "instance_id"
            assert_array_equal(shapes.index, np.array(rows) + 1)
            assert_array_equal(table.obs["instance_id"], shapes.index)
            assert isinstance(table.X, csr_array)
            assert_array_equal(table.X.toarray(), counts[rows])
            expected = numeric_array(original.tables[f"{kind}_table"].obsm["spatial"])
            assert_allclose(numeric_array(table.obsm["spatial"]), expected[rows])

    def test_unknown_nucleus_owner_before_drop(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, sizes=(2,))
        path = tmp_path / "segmented_outputs/nucleus_segmentations.geojson"
        data = json.loads(path.read_text())
        data["features"][-1]["properties"]["cell_id"] = 999
        path.write_text(json.dumps(data))
        invalidate_polygons(tmp_path, "nucleus", (999,))
        with pytest.raises(ReaderFormatError, match=r"nucleus owner.*999") as error:
            visium_hd(tmp_path, elements=("cell_table", "nucleus_boundaries"), invalid_geometries="drop")
        assert any(str(path) in note for note in error.value.__notes__)

    def test_drop_cell_propagates_to_both_tables_and_nucleus(self, tmp_path: Path) -> None:
        bundle = write_bundle(tmp_path)
        invalidate_polygons(tmp_path, "cell", (2,))
        result = visium_hd(tmp_path, elements=("cell_table", "nucleus_table"), invalid_geometries="drop")
        assert result.shapes["cell_boundaries"].index.tolist() == [1]
        assert result.shapes["nucleus_boundaries"].index.tolist() == [1]
        assert result.tables["cell_table"].obs_names.tolist() == [CELL_IDS[0]]
        assert result.tables["nucleus_table"].obs_names.tolist() == [CELL_IDS[0]]
        cell_x, nucleus_x = result.tables["cell_table"].X, result.tables["nucleus_table"].X
        assert isinstance(cell_x, csr_array)
        assert isinstance(nucleus_x, csr_array)
        np.testing.assert_array_equal(cell_x.toarray(), bundle.cells[[0]])
        np.testing.assert_array_equal(nucleus_x.toarray(), bundle.nuclei[[0]])
        assert result.tables["cell_table"].obsm["spatial"].shape == (1, 2)

    def test_drop_nucleus_preserves_cell_population(self, tmp_path: Path) -> None:
        write_bundle(tmp_path)
        invalidate_polygons(tmp_path, "nucleus", (1,))
        result = visium_hd(tmp_path, elements=("cell_table", "nucleus_table"), invalid_geometries="drop")
        assert result.shapes["cell_boundaries"].index.tolist() == [2, 1]
        assert result.shapes["nucleus_boundaries"].index.tolist() == [2]
        assert result.tables["cell_table"].obs_names.tolist() == [CELL_IDS[1], CELL_IDS[0]]
        assert result.tables["nucleus_table"].obs_names.tolist() == [CELL_IDS[1]]

    def test_drop_rejects_empty_linkage(self, tmp_path: Path) -> None:
        write_bundle(tmp_path)
        invalidate_polygons(tmp_path, "cell", (1, 2, 3))
        with pytest.raises(ReaderFormatError, match="empty boundary selection"):
            visium_hd(tmp_path, elements=("cell_table", "nucleus_boundaries"), invalid_geometries="drop")

    def test_drop_rejects_geometry_without_matrix_cells(self, tmp_path: Path) -> None:
        # Filtered counts hold cells 2 and 1; dropping both leaves only the matrix-free cell 3.
        write_bundle(tmp_path)
        invalidate_polygons(tmp_path, "cell", (1, 2))
        with pytest.raises(ReaderFormatError, match="empty selected population"):
            visium_hd(tmp_path, elements=("cell_table",), invalid_geometries="drop")

    def test_drop_rejects_disjoint_retained_cells_and_nuclei(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, sizes=(2,))
        invalidate_polygons(tmp_path, "cell", (1,))
        invalidate_polygons(tmp_path, "nucleus", (2,))
        with pytest.raises(ReaderFormatError, match="empty selected population") as error:
            visium_hd(tmp_path, elements=("cell_table", "nucleus_table"), invalid_geometries="drop")
        assert any(
            str(tmp_path / "segmented_outputs/nucleus_segmentations.geojson") in note for note in error.value.__notes__
        )

    def test_default_keep_and_raise(self, tmp_path: Path) -> None:
        write_bundle(tmp_path)
        invalidate_polygons(tmp_path, "cell", (1,))
        kept = visium_hd(tmp_path, elements=("cell_table", "nucleus_boundaries"))
        assert not kept.shapes["cell_boundaries"].loc[1].geometry.is_valid
        assert kept.tables["cell_table"].obs_names.tolist() == [CELL_IDS[1], CELL_IDS[0]]
        with pytest.raises(ReaderFormatError, match="invalid"):
            visium_hd(tmp_path, elements=("cell_table", "nucleus_boundaries"), invalid_geometries="raise")

    def test_raise_policy_accepts_valid_geometry(self, tmp_path: Path) -> None:
        write_bundle(tmp_path)
        result = visium_hd(tmp_path, elements=("cell_table",), invalid_geometries="raise")
        assert result.shapes["cell_boundaries"].index.tolist() == [2, 1]

    def test_missing_source_polygon_raises_before_linkage(self, tmp_path: Path) -> None:
        write_bundle(tmp_path)
        path = tmp_path / "segmented_outputs/cell_segmentations.geojson"
        document = json.loads(path.read_text())
        document["features"] = document["features"][1:]
        path.write_text(json.dumps(document))
        with pytest.raises(ReaderFormatError, match="matrix IDs absent from polygons"):
            visium_hd(tmp_path, elements=("cell_table", "nucleus_boundaries"))

    def test_nucleus_without_centroid_does_not_inherit_cell_positions(self, tmp_path: Path) -> None:
        write_bundle(tmp_path)
        path = tmp_path / "segmented_outputs/nucleus_segmentations.geojson"
        document = json.loads(path.read_text())
        for feature in document["features"]:
            feature["properties"].pop("nucleus_centroid")
        path.write_text(json.dumps(document))
        result = visium_hd(tmp_path, elements=("cell_table", "nucleus_table"))
        assert "spatial" in result.tables["cell_table"].obsm
        assert "spatialdata_io_positions" in result.tables["cell_table"].uns
        assert "spatial" not in result.tables["nucleus_table"].obsm
        assert "spatialdata_io_positions" not in result.tables["nucleus_table"].uns

    def test_nuclei_only_and_older_centroid_absence(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, version="4.0.1")
        result = visium_hd(tmp_path, elements=("nucleus_boundaries",))
        assert set(result.shapes) == {"nucleus_boundaries"}
        assert not result.tables
        assert result.shapes["nucleus_boundaries"].index.tolist() == [1, 2, 3]
        result = visium_hd(tmp_path, elements=("cell_table",))
        assert set(result.tables) == {"cell_table"}
        assert "spatial" not in result.tables["cell_table"].obsm

    def test_cell_feature_names_can_stay_duplicated(self, tmp_path: Path) -> None:
        write_bundle(tmp_path)
        result = visium_hd(tmp_path, elements=("cell_table",), make_var_names_unique=False)
        assert result.tables["cell_table"].var_names.tolist() == ["Gene", "Gene", "Other"]


class TestRegistration:
    @pytest.mark.parametrize(
        ("sizes", "geometry"), [((8, 16), "auto"), ((2, 8, 16), "auto"), ((2, 8, 16), "source_points")]
    )
    def test_selected_grids_require_consistent_scales(
        self, tmp_path: Path, sizes: tuple[int, ...], geometry: Literal["auto", "source_points"]
    ) -> None:
        write_bundle(tmp_path, sizes=sizes, segmented=False)
        path = double_pixel_size(tmp_path, 16)

        with pytest.raises(ReaderFormatError, match="same microns_per_pixel") as error:
            visium_hd(tmp_path, bin_sizes=(8, 16), bin_geometry=geometry)
        assert any(str(path) in note for note in error.value.__notes__)

    def test_unselected_grid_can_disagree_with_native_scale(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, sizes=(2, 8, 16), segmented=False)
        double_pixel_size(tmp_path, 16)

        result = visium_hd(tmp_path, bin_sizes=(8,))
        assert list(result.labels) == ["square_008um"]
        source = json_object(result.attrs, "spatialdata_io", "dataset", "source")
        assert source["microns_per_pixel"] == MICRONS_PER_PIXEL

    @pytest.mark.parametrize("geometry", ["auto", "source_points"])
    def test_reads_only_required_scales_once(
        self, tmp_path: Path, mocker: MockerFixture, geometry: Literal["auto", "source_points"]
    ) -> None:
        write_bundle(tmp_path, sizes=(2, 6, 8, 16), segmented=False)
        reads = mocker.spy(_metadata, "read_json_object")
        visium_hd(tmp_path, bin_sizes=(8, 16), bin_geometry=geometry)
        sizes = (2, 8, 16) if geometry == "auto" else (8, 16)
        assert [call.args[0] for call in reads.call_args_list] == [
            tmp_path / f"binned_outputs/square_{size:03d}um/spatial/scalefactors_json.json" for size in sizes
        ]

    def test_native_bins_align_during_calibration(self, tmp_path: Path, mocker: MockerFixture) -> None:
        bundle = write_bundle(tmp_path, sizes=(2,), segmented=False)
        reads = mocker.spy(pq.ParquetFile, "iter_batches")

        result = visium_hd(bundle.root, bin_sizes=(2,), bin_geometry="squares")

        assert result.tables["square_002um_table"].obs_names.tolist() == [
            "s_002um_00001_00003-1",
            "s_002um_00000_00000-1",
            "s_002um_00001_00000-1",
            "s_002um_00000_00005-1",
        ]
        projected = [call.kwargs["columns"] for call in reads.call_args_list]
        assert projected == [
            ["barcode", "in_tissue", "array_row", "array_col", "pxl_row_in_fullres", "pxl_col_in_fullres"],
            ["array_row", "array_col", "pxl_row_in_fullres", "pxl_col_in_fullres"],
        ]

    @pytest.mark.parametrize(
        ("kind", "size", "version"),
        [("filtered", 6, "4.1.0"), ("filtered", 8, "3.1.2"), ("raw", 8, "4.1.0"), ("filtered", 16, "4.1.0")],
    )
    def test_contradictory_bin_registration(
        self, tmp_path: Path, kind: Literal["filtered", "raw"], size: int, version: str
    ) -> None:
        write_bundle(tmp_path, sizes=(2, size), segmented=False, version=version)
        path = tmp_path / f"binned_outputs/square_{size:03d}um/spatial/tissue_positions.parquet"
        source = pq.read_table(path)
        values = source["pxl_col_in_fullres"].to_numpy().copy()
        # This partial last-row bin is absent from every filtered fixture matrix.
        values[-2] += 1_000_000
        pq.write_table(source.set_column(5, source.schema.field(5), pa.array(values)), path)

        with pytest.raises(ReaderFormatError, match="cross-bin registration residual") as error:
            visium_hd(tmp_path, bin_sizes=(size,), bin_counts=kind)
        assert any(str(path) in note for note in error.value.__notes__)

    def test_bins_without_feature_slice(self, tmp_path: Path) -> None:
        bundle = write_bundle(tmp_path, segmented=False)
        (tmp_path / "feature_slice.h5").unlink()
        with pytest.warns(UserWarning, match="missing feature slice.*Fitted.*spatialdata_io.*dataset.*registration"):
            result = visium_hd(bundle.root, bin_sizes=(8,), bin_geometry="squares")
        dataset = json_object(result.attrs, "spatialdata_io", "dataset")
        assert json_object(dataset, "registration")["transform_source"] == "positions"
        assert "feature_slice" not in json_object(dataset, "source")
        table = result.tables["square_008um_table"]
        assert isinstance(table.X, csr_array)
        assert_array_equal(table.X.toarray(), bundle.raw[8][bundle.filtered_rows[8]])

    @pytest.mark.parametrize("problem", ["shift", "horizon"])
    def test_declared_microscope_registration_must_match_native_positions(self, tmp_path: Path, problem: str) -> None:
        write_bundle(tmp_path, segmented=False, version="3.1.2")
        with h5py.File(tmp_path / "feature_slice.h5", "r+") as source:
            metadata = json.loads(source.attrs["metadata_json"])
            matrix = HOMOGRAPHY.copy()
            if problem == "shift":
                matrix[0, 2] += 5.0
            else:
                matrix[2] = [1, 0, -1]
            transforms = metadata["transform_matrices"]
            transforms["spot_colrow_to_microscope_colrow"] = matrix.tolist()
            transforms["microscope_colrow_to_spot_colrow"] = np.linalg.inv(matrix).tolist()
            source.attrs["metadata_json"] = json.dumps(metadata)

        with pytest.raises(ReaderFormatError, match="declared microscope") as error:
            visium_hd(tmp_path, bin_sizes=(8,))
        diagnostic = "".join(format_exception_only(error.value))
        assert "3.1.2" in diagnostic
        assert str(tmp_path / "binned_outputs/square_002um/spatial/tissue_positions.parquet") in diagnostic
        assert error.value.__cause__ is None

    def test_selected_bin_calibration_rejected_before_fitting(self, tmp_path: Path, mocker: MockerFixture) -> None:
        write_bundle(tmp_path, segmented=False)
        path = tmp_path / "binned_outputs/square_008um/spatial/scalefactors_json.json"
        calibration = json.loads(path.read_text())
        calibration["bin_size_um"] = 16
        path.write_text(json.dumps(calibration))
        fit = mocker.patch.object(_reader, "fit_slide_frame", side_effect=AssertionError("calibration before fitting"))
        with pytest.raises(ReaderFormatError, match="bin_size_um") as error:
            visium_hd(tmp_path, bin_sizes=(8,))
        assert any(str(path) in note for note in error.value.__notes__)
        fit.assert_not_called()

    def test_coarse_bin_cannot_reuse_native_calibration(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, segmented=False)
        native = tmp_path / "binned_outputs/square_002um/spatial/scalefactors_json.json"
        coarse = tmp_path / "binned_outputs/square_008um/spatial/scalefactors_json.json"
        coarse.unlink()
        coarse.symlink_to(native)
        with pytest.raises(ReaderFormatError, match="bin_size_um=8") as error:
            visium_hd(tmp_path, bin_sizes=(8,))
        assert any(str(native) in note for note in error.value.__notes__)

    def test_cytassist_requires_feature_slice_even_with_bin_counts(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, sizes=(2,), images=True, segmented=False)
        feature = tmp_path / "feature_slice.h5"
        feature.unlink()
        with pytest.raises(FileNotFoundError) as caught:
            visium_hd(tmp_path, elements=("bins", "cytassist_image"))
        assert caught.value.filename == str(feature)

    def test_null_cytassist_transform(self, tmp_path: Path, mocker: MockerFixture) -> None:
        write_bundle(tmp_path, sizes=(2,), images=True, null_pair="cytassist")
        result = visium_hd(tmp_path, elements=("hires_image",))
        assert set(result.images) == {"hires_image"}
        assert "elements" not in json_object(result.attrs, "spatialdata_io")
        reads = mocker.spy(pq.ParquetFile, "iter_batches")
        with pytest.raises(ReaderFormatError, match="null CytAssist") as error:
            visium_hd(tmp_path, elements=("cytassist_image",))
        reads.assert_not_called()
        assert any(str(tmp_path / "feature_slice.h5") in note for note in error.value.__notes__)


class TestImagesAndLabels:
    def test_standalone_preview_extent_must_fit_in_full_resolution_pixels(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, sizes=(2,), images=True)
        spatial = tmp_path / "binned_outputs/square_002um/spatial"
        path = spatial / "scalefactors_json.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "tissue_hires_scalef": 1e-308}))

        with pytest.raises(ReaderFormatError, match="finite preview extent") as error:
            visium_hd(tmp_path, elements=("hires_image",))
        assert any(str(spatial / "tissue_hires_image.png") in note for note in error.value.__notes__)

    @pytest.mark.parametrize("bins", ["canonical", "flat", "wrapped"])
    def test_extracted_downloads(self, tmp_path: Path, bins: str) -> None:
        root = tmp_path / "source"
        write_bundle(root, version="3.1.0", sizes=(2, 8), segmented=False, images=True, prefix="slide_")
        selected = ("bins", "hires_image", "lowres_image", "cytassist_image")
        reference = visium_hd(shutil.copytree(root, tmp_path / "canonical"), elements=selected)
        spatial = root / "slide_spatial/spatial"
        spatial.mkdir(parents=True)
        binned = root / "binned_outputs"
        for path in (binned / "square_002um/spatial").iterdir():
            if path.suffix in {".png", ".tiff"}:
                path.rename(spatial / path.name)
        if bins == "flat":
            for grid in binned.iterdir():
                grid.rename(root / grid.name)
            binned.rmdir()
        elif bins == "wrapped":
            (root / "slide_binned_outputs").mkdir()
            binned.rename(root / "slide_binned_outputs/binned_outputs")
        assert set(visium_hd(root).images) == {"hires_image", "lowres_image"}
        result = visium_hd(root, elements="all")
        assert set(result.images) == {"hires_image", "lowres_image", "cytassist_image"}
        assert [table.shape for table in result.tables.values()] == [(4, 3), (4, 3)]
        assert_spatial_data_objects_are_identical(result, reference)
        if bins == "wrapped":
            output = tmp_path / "all.zarr"
            check_all_products("visium-hd", root, output, reference)
            root.rename(tmp_path / "moved")
            reopened = read_zarr(output)
            assert_array_equal(reopened.images["hires_image"].data[:, 0, 0].compute(), [0, 1, 2])

    @pytest.mark.parametrize("split", [False, True], ids=["empty-root", "split-root-and-bin"])
    def test_partial_root_spatial_keeps_available_images(self, tmp_path: Path, *, split: bool) -> None:
        write_bundle(tmp_path, segmented=False, images=True)
        root_spatial = tmp_path / "spatial"
        root_spatial.mkdir()
        if split:
            _write_png(root_spatial / "tissue_hires_image.png", np.full((48, 48, 3), 43, dtype=np.uint8))
        result = visium_hd(
            tmp_path, elements=("bins", "hires_image", "lowres_image", "cytassist_image"), bin_sizes=(8,)
        )
        assert set(result.images) == {"hires_image", "lowres_image", "cytassist_image"}
        hires = result.images["hires_image"]
        lowres = result.images["lowres_image"]
        assert isinstance(hires, DataArray)
        assert isinstance(lowres, DataArray)
        assert hires.dims == lowres.dims == ("c", "y", "x")
        assert hires.shape == (3, 48, 48)
        assert lowres.shape == (3, 24, 24)
        assert hires.dtype == lowres.dtype == np.uint8
        assert_array_equal(hires.data[:, 0, 0].compute(), [43, 43, 43] if split else [0, 1, 2])
        assert_array_equal(lowres.data[:, 0, 0].compute(), [0, 0, 0])

    def test_channel_names_and_frames_end_to_end(self, tmp_path: Path) -> None:
        bundle = write_bundle(tmp_path / "outs", sizes=(2, 8), segmented=False, images=True, fullres="root")
        names = ["DAPI", "CD3", "CD8", "PanCK"]
        values = np.arange(4 * 96 * 96, dtype=np.uint16).reshape(4, 96, 96)
        tifffile.imwrite(
            bundle.root / "tissue_image.tif",
            values,
            ome=True,
            photometric="minisblack",
            metadata={"axes": "CYX", "Channel": {"Name": names}},
        )
        result = visium_hd(
            bundle.root,
            elements=("bins", "fullres_image", "hires_image", "lowres_image", "cytassist_image"),
            bin_sizes=(8,),
            fullres_image_file="tissue_image.tif",
        )

        expected = {
            "fullres_image": names,
            "hires_image": ["r", "g", "b"],
            "lowres_image": ["r", "g", "b"],
            "cytassist_image": ["r", "g", "b"],
        }
        assert {name: image.coords["c"].to_numpy().tolist() for name, image in result.images.items()} == expected
        assert result.coordinate_systems == ["global"]
        for element in (*result.images.values(), result.labels["square_008um"]):
            transforms = get_transformation(element, get_all=True)
            assert isinstance(transforms, dict)
            assert set(transforms) == {"global"}
        assert_array_equal(result.images["fullres_image"].data.compute(), values)

        result.write(tmp_path / "result.zarr")
        restored = read_zarr(tmp_path / "result.zarr")
        assert {name: image.coords["c"].to_numpy().tolist() for name, image in restored.images.items()} == expected

    def test_labels_encode_table_order_bins(self, tmp_path: Path) -> None:
        bundle = write_bundle(tmp_path, sizes=(2, 8), segmented=False)
        squares = visium_hd(bundle.root, bin_sizes=(8,), bin_geometry="squares")
        tasks: list[object] = []
        with Callback(pretask=lambda key, _dsk, _state: tasks.append(key)):
            result = visium_hd(bundle.root, bin_sizes=(8,), bin_geometry="labels", chunks=(1, 2, 3))
        assert not tasks
        labels = result.labels["square_008um"]
        assert isinstance(labels, DataArray)
        assert labels.dtype == np.uint32
        assert labels.shape == (5, 5)
        table = result.tables["square_008um_table"]
        obs = table.obs
        assert isinstance(obs, pd.DataFrame)
        rows = obs["array_row"].to_numpy(dtype=np.int64)
        cols = obs["array_col"].to_numpy(dtype=np.int64)
        values = labels.data.compute()
        assert_array_equal(values[rows, cols], obs["instance_id"].to_numpy())
        assert np.count_nonzero(values) == table.n_obs
        assert_array_equal(table.obsm["spatial"], squares.tables["square_008um_table"].obsm["spatial"])
        assert not result.shapes
        assert labels.data.chunks == ((2, 2, 1), (3, 2))
        store = tmp_path / "bin_labels.zarr"
        result.write(store)
        restored = read_zarr(store)
        restored_labels = restored.labels["square_008um"]
        assert isinstance(restored_labels, DataArray)
        assert_array_equal(restored_labels.data.compute(), values)
        axes = ("x", "y")
        original_transform = get_transformation(labels, "global")
        restored_transform = get_transformation(restored_labels, "global")
        assert isinstance(original_transform, BaseTransformation)
        assert isinstance(restored_transform, BaseTransformation)
        assert_allclose(
            restored_transform.to_affine_matrix(axes, axes), original_transform.to_affine_matrix(axes, axes)
        )
        restored_table = restored.tables["square_008um_table"]
        assert get_table_keys(restored_table) == get_table_keys(table)
        assert_array_equal(restored_table.obs["instance_id"], table.obs["instance_id"])


class TestPathPolicy:
    def test_relaxed_policy_reads_bins_beneath_a_linked_directory(self, tmp_path: Path) -> None:
        bundle = write_bundle(tmp_path / "dataset", sizes=(2, 8), images=True)
        expected = visium_hd(bundle.root, bin_geometry="squares")
        bins = bundle.root / "binned_outputs"
        target = bins.rename(tmp_path / "outside_bins")
        bins.symlink_to(target, target_is_directory=True)

        with pytest.raises(ReaderFormatError, match="path_policy='relaxed'"):
            visium_hd(bundle.root, bin_geometry="squares")
        assert_spatial_data_objects_are_identical(
            visium_hd(bundle.root, path_policy="relaxed", bin_geometry="squares"), expected
        )

    def test_strict_policy_uses_the_supplied_png_suffix(self, tmp_path: Path) -> None:
        bundle = write_bundle(tmp_path, sizes=(2,), images=True)
        microscope = bundle.root / "microscope_image"
        microscope.mkdir()
        image = microscope / "scan.PNG"
        _write_png(image, np.arange(96 * 96 * 3, dtype=np.uint8).reshape(96, 96, 3))
        expected = visium_hd(bundle.root, fullres_image_file="microscope_image/scan.PNG")
        target = image.rename(bundle.root / "image-content")
        image.symlink_to(target)

        assert_spatial_data_objects_are_identical(
            visium_hd(bundle.root, fullres_image_file="microscope_image/scan.PNG"), expected
        )

    def test_out_of_root_symlinks_require_the_relaxed_policy(
        self, tmp_path: Path, link_outside_root: Callable[[Path], Path]
    ) -> None:
        bundle = write_bundle(tmp_path, sizes=(2, 8), images=True)
        expected = visium_hd(bundle.root)
        bins = bundle.root / "binned_outputs"
        linked = [
            bins / "square_002um" / "filtered_feature_bc_matrix.h5",
            bins / "square_008um" / "spatial" / "tissue_positions.parquet",
            bundle.root / "segmented_outputs" / "cell_segmentations.geojson",
            *sorted(bundle.root.rglob("tissue_hires_image.png")),
        ]
        for artifact in linked:
            link_outside_root(artifact)

        with pytest.raises(ReaderFormatError, match="path_policy='relaxed'"):
            visium_hd(bundle.root)

        assert_spatial_data_objects_are_identical(visium_hd(bundle.root, path_policy="relaxed"), expected)


@pytest.mark.parametrize("null_pair", [None, "microscope"])
def test_all_available_products(tmp_path: Path, null_pair: Literal["microscope"] | None) -> None:
    root = tmp_path / "input"
    write_bundle(root, images=True, null_pair=null_pair)
    expected = visium_hd(
        root,
        elements=(
            "bins",
            "cell_table",
            "nucleus_table",
            "nucleus_boundaries",
            "hires_image",
            "lowres_image",
            "cytassist_image",
        ),
    )
    output = tmp_path / "available.zarr"
    check_all_products("visium-hd", root, output, expected)
    pixels = expected.images["cytassist_image"].data.compute()
    root.rename(tmp_path / "moved")
    reopened = read_zarr(output)
    record = json_object(reopened.attrs, "spatialdata_io")
    assert record["elements"] == {"cytassist_image": {"interpolation": "bilinear"}}
    assert "visium_hd" not in reopened.attrs
    # Independent least-squares fit over all 17 x 17 sites of the projective fixture.
    assert json_object(record, "dataset", "registration") == {
        "transform_source": "positions" if null_pair else "feature_slice",
        "frame": "global",
        "units": "micrometer",
        "reference_bin_size_um": 2,
        "image_affine_max_residual_um": pytest.approx(0.004426093405),
        "image_affine_rms_residual_um": pytest.approx(0.001436777761),
    }
    assert_array_equal(reopened.images["cytassist_image"].data.compute(), pixels, strict=True)


@pytest.mark.parametrize("extra", ["preview", "segmentation"])
def test_all_coarse_calibration_requires_bins_alone(tmp_path: Path, extra: str) -> None:
    write_bundle(tmp_path, sizes=(8,), segmented=False)
    with pytest.warns(UserWarning, match="no native"):
        calibrated = visium_hd(tmp_path, elements="all")
    assert calibrated.coordinate_systems == ["global"]
    assert list(calibrated.labels) == ["square_008um"]
    points = visium_hd(tmp_path, elements="all", bin_geometry="source_points")
    assert points.coordinate_systems == ["fullres_pixels"]
    if extra == "preview":
        (tmp_path / "spatial").mkdir()
        _write_png(tmp_path / "spatial/tissue_hires_image.png", np.zeros((4, 4, 3), dtype=np.uint8))
    else:
        (tmp_path / "segmented_outputs").mkdir()
        (tmp_path / "segmented_outputs/cell_segmentations.geojson").touch()
    with pytest.raises(ReaderFormatError, match="native 2"):
        visium_hd(tmp_path, elements="all")
    with pytest.warns(UserWarning, match="no native"):
        assert visium_hd(tmp_path, elements=("bins",)).labels


@pytest.mark.parametrize(
    "missing",
    [
        "segmented_outputs/barcode_mappings.parquet",
        "binned_outputs/square_002um/raw_feature_bc_matrix.h5",
        "segmented_outputs/filtered_feature_cell_matrix.h5",
    ],
)
def test_optional_nucleus_counts(tmp_path: Path, missing: str) -> None:
    write_bundle(tmp_path)
    if missing.endswith("cell_matrix.h5"):
        (tmp_path / "segmented_outputs/cell_segmentations.geojson").unlink()
    (tmp_path / missing).unlink()

    result = visium_hd(tmp_path, elements="all")
    assert "nucleus_boundaries" in result.shapes
    assert "nucleus_table" not in result.tables
    with pytest.raises(FileNotFoundError) as caught:
        visium_hd(tmp_path, elements=("nucleus_table",))
    assert Path(caught.value.filename).name == Path(missing).name


def test_all_native_grid_can_supply_only_calibration(tmp_path: Path) -> None:
    write_bundle(tmp_path, sizes=(2,), segmented=False, images=True)
    matrix = tmp_path / "binned_outputs/square_002um/filtered_feature_bc_matrix.h5"
    matrix.unlink()

    result = visium_hd(tmp_path, elements="all")
    assert set(result.images) == {"cytassist_image", "hires_image", "lowres_image"}
    assert not result.tables

    (matrix.parent / "spatial/cytassist_image.tiff").unlink()
    previews = visium_hd(tmp_path, elements="all")
    assert set(previews.images) == {"hires_image", "lowres_image"}
    assert "elements" not in json_object(previews.attrs, "spatialdata_io")

    with pytest.raises(ValueError, match="bin_geometry requires available bins"):
        visium_hd(tmp_path, elements="all", bin_geometry="labels")
    with pytest.raises(ValueError, match="cell_counts requires"):
        visium_hd(tmp_path, elements="all", cell_counts="raw")
    with pytest.raises(FileNotFoundError) as caught:
        visium_hd(tmp_path, elements="all", bin_sizes=(2,))
    assert caught.value.filename == str(matrix)
    with pytest.raises(FileNotFoundError) as caught:
        visium_hd(tmp_path)
    assert caught.value.filename == str(matrix)


def test_docstring_visium_hd(tmp_path: Path, run_docstring: RunDocstring) -> None:
    write_bundle(tmp_path / "outs", segmented=False)
    run_docstring(visium_hd)
