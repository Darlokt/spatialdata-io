"""Synthetic public-reader contracts for supported Space Ranger layouts."""

from __future__ import annotations

import json
import shutil
import warnings
from typing import TYPE_CHECKING, Literal

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import tifffile
from anndata.tests.helpers import assert_equal
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import csr_array, csr_matrix, spmatrix
from spatialdata import read_zarr
from spatialdata.models import get_table_keys
from spatialdata.testing import assert_spatial_data_objects_are_identical
from spatialdata.transformations import BaseTransformation, get_transformation
from xarray import DataArray

from spatialdata_io import visium_hd
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers.visium_hd import _counts, _metadata, _reader
from tests.integration.readers.visium_hd._fixtures import (
    CELL_IDS,
    HOMOGRAPHY,
    PROBE_COUNTS,
    PROBE_IDS,
    PROBE_NAMES,
    PROBE_ROWS,
    _write_png,
    barcode,
    write_bundle,
    write_probe_counts,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from pytest_mock import MockerFixture


def _library(path: Path, value: str) -> None:
    with h5py.File(path, "r+") as source:
        source.attrs["library_ids"] = np.asarray([value], dtype="S32")


def _version(path: Path, value: str | None) -> None:
    with h5py.File(path, "r+") as source:
        if value is None:
            del source.attrs["software_version"]
        else:
            source.attrs["software_version"] = f"spaceranger-{value}"


def _remove_counts(root: Path) -> None:
    for path in root.glob("**/*matrix.h5"):
        path.unlink()


def _invalidate(root: Path, kind: str, ids: tuple[int, ...]) -> None:
    path = root / f"segmented_outputs/{kind}_segmentations.geojson"
    # This is fixture-owned JSON; its shape is already specified by write_bundle.
    document = json.loads(path.read_text())
    for feature in document["features"]:
        if feature["properties"]["cell_id"] in ids:
            feature["geometry"]["coordinates"] = [[[7, 17], [13, 23], [7, 23], [13, 17], [7, 17]]]
    path.write_text(json.dumps(document))


class TestVisiumHD:
    """Supported layouts and linked products agree with independent source truth."""

    @pytest.mark.parametrize(
        "artifact",
        ["binned_outputs/square_002um/raw_feature_bc_matrix.h5", "segmented_outputs/filtered_feature_cell_matrix.h5"],
    )
    def test_nucleus_feature_columns_name_the_incomplete_source(self, tmp_path: Path, artifact: str) -> None:
        write_bundle(tmp_path, sizes=(2,))
        path = tmp_path / artifact
        with h5py.File(path, "r+") as handle:
            del handle["matrix/features/genome"]

        with pytest.raises(ReaderFormatError, match="genome") as caught:
            visium_hd(tmp_path, elements=("cell_table", "nucleus_table"))

        assert caught.value.path == path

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
        ("source_dtype", "first", "second", "output_dtype"),
        [("int32", 2**24, 1, "float32"), ("uint32", 2**32 - 1, 2, "float64")],
    )
    def test_large_h5_bin_counts_preserve_order_positions_and_linkage(
        self, tmp_path: Path, source_dtype: str, first: int, second: int, output_dtype: str
    ) -> None:
        bundle = write_bundle(tmp_path, sizes=(2,), segmented=False)
        baseline = visium_hd(bundle.root, bin_sizes=(2,), bin_geometry="squares").tables["square_002um_table"]
        positions = baseline.obsm["spatial"]
        assert isinstance(positions, np.ndarray)
        path = bundle.root / "binned_outputs/square_002um/filtered_feature_bc_matrix.h5"
        with h5py.File(path, "r+") as handle:
            data = handle["matrix/data"][:].astype(source_dtype)
            data[:2] = [first, second]
            del handle["matrix/data"]
            handle.create_dataset("matrix/data", data=data)

        result = visium_hd(bundle.root, bin_sizes=(2,), bin_geometry="squares")

        table = result.tables["square_002um_table"]
        assert isinstance(table.X, csr_array)
        assert table.X.dtype == np.dtype(output_dtype)
        assert table.X.has_canonical_format
        truth = bundle.raw[2][bundle.filtered_rows[2]].astype(output_dtype)
        truth[0] = [first, 0, second]
        assert_array_equal(table.X.toarray(), truth)
        assert table.obs_names.tolist() == [
            "s_002um_00001_00003-1",
            "s_002um_00000_00000-1",
            "s_002um_00001_00000-1",
            "s_002um_00000_00005-1",
        ]
        assert table.var_names.tolist() == ["Gene", "Gene-1", "Other"]
        assert get_table_keys(table) == ("square_002um", "region", "instance_id")
        assert table.obs["instance_id"].tolist() == result.shapes["square_002um"].index.tolist()
        assert_array_equal(table.obsm["spatial"], positions)

    @pytest.mark.parametrize(
        ("source_dtype", "first", "second", "expected"),
        [("int32", 2**24, 1, 2**24 + 1), ("uint32", 2**32 - 1, 2, 2**32 + 1)],
    )
    def test_distinct_h5_bins_feed_exact_nucleus_reconstruction(
        self, tmp_path: Path, source_dtype: str, first: int, second: int, expected: int
    ) -> None:
        bundle = write_bundle(tmp_path, sizes=(2,))
        baseline = visium_hd(bundle.root, elements=("cell_table", "nucleus_table")).tables["nucleus_table"]
        positions = baseline.obsm["spatial"]
        assert isinstance(positions, np.ndarray)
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

    @pytest.mark.parametrize("kind", ["filtered", "raw"])
    def test_repeated_h5_coordinates_rejected(self, tmp_path: Path, kind: str) -> None:
        bundle = write_bundle(tmp_path, sizes=(2,))
        path = bundle.root / f"binned_outputs/square_002um/{kind}_feature_bc_matrix.h5"
        with h5py.File(path, "r+") as handle:
            handle["matrix/indices"][1] = handle["matrix/indices"][0]

        with pytest.raises(ReaderFormatError, match=r"repeated \(barcode, feature\)") as caught:
            visium_hd(bundle.root, elements=("bins",) if kind == "filtered" else ("nucleus_table",))

        assert caught.value.path == path
        assert caught.value.context.reader == "visium_hd"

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
        result = visium_hd(bundle.root, bin_geometry="squares")
        bin_names = {f"square_{size:03d}um" for size in sizes}
        assert set(result.tables) == {f"{name}_table" for name in bin_names} | ({"cell_table"} if segmented else set())
        assert set(result.shapes) == bin_names | ({"cell_boundaries", "nucleus_boundaries"} if segmented else set())
        assert result.coordinate_systems == ["global"]
        assert result.attrs["visium_hd"]["library_id"] is None
        assert "spatialdata_io_format_version" not in result.attrs
        assert result.attrs["visium_hd"]["spaceranger_version"] == version
        assert result.attrs["visium_hd"]["source_software_versions"] == [f"spaceranger-{version}"]
        assert result.attrs["visium_hd"]["count_matrix_format_versions"] == [2]
        assert result.attrs["visium_hd"]["feature_slice_format_version"] == "0.1.0"
        for size in sizes:
            table = result.tables[f"square_{size:03d}um_table"]
            assert isinstance(table.X, csr_array)
            assert not isinstance(table.X, spmatrix)
            assert_array_equal(table.X.toarray(), bundle.raw[size][bundle.filtered_rows[size]])
            assert table.var_names.tolist() == ["Gene", "Gene-1", "Other"]
            assert table.var["genome"].tolist() == ["mouse", "human", "mouse"]
            assert table.var["feature_types"].tolist() == ["Gene Expression"] * 3
            assert table.obsm["spatial"].dtype == np.float64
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
        assert error.value.path == raw

    @pytest.mark.parametrize(("kind", "reason"), [("raw", "off-tissue"), ("probe", "probe identifiers")])
    def test_wrong_filtered_matrix(self, tmp_path: Path, kind: str, reason: str) -> None:
        write_bundle(tmp_path, sizes=(2,))
        folder = tmp_path / "binned_outputs/square_002um"
        source = write_probe_counts(tmp_path) if kind == "probe" else folder / "raw_feature_bc_matrix.h5"
        filtered = folder / "filtered_feature_bc_matrix.h5"
        shutil.copyfile(source, filtered)
        with pytest.raises(ReaderFormatError, match=reason) as error:
            visium_hd(tmp_path, elements=("bins",))
        assert error.value.path == filtered

    def test_unknown_nucleus_owner_before_drop(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, sizes=(2,))
        path = tmp_path / "segmented_outputs/nucleus_segmentations.geojson"
        data = json.loads(path.read_text())
        data["features"][-1]["properties"]["cell_id"] = 999
        path.write_text(json.dumps(data))
        with pytest.raises(ReaderFormatError, match=r"nucleus owner.*999") as error:
            visium_hd(tmp_path, elements=("cell_table", "nucleus_boundaries"), invalid_geometries="drop")
        assert error.value.path == path

    def test_null_cytassist_transform(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, sizes=(2,), images=True, null_pair="cytassist")
        result = visium_hd(tmp_path, elements=("hires_image",))
        assert set(result.images) == {"hires_image"}
        with pytest.raises(ReaderFormatError, match="null CytAssist") as error:
            visium_hd(tmp_path, elements=("cytassist_image",))
        assert error.value.path == tmp_path / "feature_slice.h5"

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
        assert bins.obsm["spatial"].dtype == np.dtype(np.float64)
        assert_array_equal(bins.obs["instance_id"], [1, 2, 3, 4])

    def test_raw_bin_order_and_selection(self, tmp_path: Path) -> None:
        bundle = write_bundle(tmp_path, segmented=False)
        result = visium_hd(bundle.root, bin_sizes=(8,), bin_counts="raw", bin_geometry="squares")
        assert set(result.tables) == {"square_008um_table"}
        table = result.tables["square_008um_table"]
        assert table.obs_names[:2].tolist() == ["s_008um_00000_00000-1", "s_008um_00000_00001-1"]
        assert isinstance(table.X, csr_array)
        assert_array_equal(table.X.toarray(), bundle.raw[8])
        # Edge squares retain the nominal full bin width.
        assert_allclose(result.shapes["square_008um"].geometry.iloc[-1].area, 64.0, rtol=1e-10)

    @pytest.mark.parametrize("kind", ["filtered", "raw"])
    def test_gene_counts_with_probe_matrix_present(self, tmp_path: Path, kind: Literal["filtered", "raw"]) -> None:
        bundle = write_bundle(tmp_path, sizes=(2,), segmented=False)
        write_probe_counts(bundle.root)

        result = visium_hd(bundle.root, bin_sizes=(2,), bin_counts=kind)

        table = result.tables["square_002um_table"]
        expected = bundle.raw[2] if kind == "raw" else bundle.raw[2][bundle.filtered_rows[2]]
        assert table.var_names.tolist() == ["Gene", "Gene-1", "Other"]
        assert isinstance(table.X, csr_array)
        assert_array_equal(table.X.toarray(), expected)

    @pytest.mark.parametrize(("version", "geometry"), [("3.0.0", "squares"), ("4.1.0", "labels")])
    def test_native_probe_product(self, tmp_path: Path, version: str, geometry: Literal["squares", "labels"]) -> None:
        segmented = version == "4.1.0"
        bundle = write_bundle(tmp_path, version=version, sizes=(2, 8), segmented=segmented)
        write_probe_counts(bundle.root)

        result = visium_hd(
            bundle.root,
            elements=("bins", "cell_table", "nucleus_table") if segmented else ("bins",),
            bin_sizes=(2,),
            bin_counts="raw_probe",
            bin_geometry=geometry,
            make_var_names_unique=False,
        )

        assert result.attrs["visium_hd"]["spaceranger_version"] == version
        assert result.attrs["visium_hd"].get("count_matrix_format_versions", []) == ([2] if segmented else [])
        assert result.attrs["visium_hd"]["feature_slice_format_version"] == "0.1.0"
        assert result.coordinate_systems == ["global"]
        assert set(result.tables) == {"square_002um_table"} | ({"cell_table", "nucleus_table"} if segmented else set())
        table = result.tables["square_002um_table"]
        assert isinstance(table.X, csr_array)
        assert table.X.has_canonical_format
        assert table.X.dtype == np.float32
        assert_array_equal(table.X.toarray(), PROBE_COUNTS)
        assert table.var_names.tolist() == list(PROBE_IDS)
        assert table.var["probe_ids"].tolist() == list(PROBE_IDS)
        assert table.var["probe_name"].tolist() == list(PROBE_NAMES)
        assert table.var["gene_ids"].tolist() == ["gene-a", "gene-a", "gene-b"]
        assert table.var["gene_name"].tolist() == ["Gene", "Gene", "Other"]
        assert table.var["probe_region"].tolist() == ["spliced", "unspliced", "none"]
        assert table.var["filtered_probes"].tolist() == [True, False, True]
        assert table.obs["filtered_barcodes"].tolist() == [False, True, True]
        assert table.obs["in_tissue"].tolist() == [0, 1, 1]
        assert table.obs_names.tolist() == [barcode(2, *divmod(row, 17)) for row in PROBE_ROWS]
        assert table.obs["region"].tolist() == ["square_002um"] * len(PROBE_ROWS)
        assert table.obs["instance_id"].tolist() == [1, 2, 3]

        if segmented:
            cell_counts = result.tables["cell_table"].X
            nucleus_counts = result.tables["nucleus_table"].X
            assert isinstance(cell_counts, csr_array)
            assert isinstance(nucleus_counts, csr_array)
            assert_array_equal(cell_counts.toarray(), bundle.cells[[1, 0]])
            assert_array_equal(nucleus_counts.toarray(), bundle.nuclei[[1, 0]])

        if geometry == "squares":
            shapes = result.shapes["square_002um"]
            assert shapes.index.tolist() == [1, 2, 3]
            assert_allclose(shapes.geometry.area, [4, 4, 4])
            centroids = shapes.geometry.centroid
            coordinates = table.obsm["spatial"]
            assert isinstance(coordinates, np.ndarray)
            assert_allclose(coordinates, np.column_stack((centroids.x, centroids.y)))
        else:
            labels = result.labels["square_002um"]
            assert isinstance(labels, DataArray)
            expected_grid = np.zeros((17, 17), dtype=np.uint32)
            expected_grid.flat[list(PROBE_ROWS)] = [1, 2, 3]
            assert_array_equal(labels.data.compute(), expected_grid)

    def test_raw_probe_name_annotation_collision(self, tmp_path: Path) -> None:
        bundle = write_bundle(tmp_path, version="3.0.0", sizes=(2,), segmented=False)
        path = write_probe_counts(bundle.root)
        with h5py.File(path, "r+") as handle:
            handle.create_dataset("matrix/features/probe_name", data=[b"A", b"B", b"C"])

        with pytest.raises(ReaderFormatError, match="conflicts with the stored probe names") as error:
            visium_hd(bundle.root, bin_sizes=(2,), bin_counts="raw_probe")

        assert error.value.path == path
        assert error.value.context == ReaderErrorContext("visium_hd", "raw probe count matrix", "3.0.0")

    @pytest.mark.parametrize("kind", ["filtered", "raw"])
    @pytest.mark.parametrize("size", [6, 8, 16])
    def test_contradictory_bin_registration(self, tmp_path: Path, kind: Literal["filtered", "raw"], size: int) -> None:
        bundle = write_bundle(tmp_path, sizes=(2, 6, 8, 16), segmented=False)
        path = tmp_path / f"binned_outputs/square_{size:03d}um/spatial/tissue_positions.parquet"
        source = pq.read_table(path)
        values = source["pxl_col_in_fullres"].to_numpy().copy()
        # This partial last-row bin is absent from every filtered fixture matrix.
        values[-2] += 1_000_000
        pq.write_table(source.set_column(5, source.schema.field(5), pa.array(values)), path)
        with pytest.raises(ReaderFormatError, match="cross-bin registration residual"):
            visium_hd(bundle.root, bin_sizes=(size,), bin_counts=kind)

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
            for storage in ("h5ad", "zarr"):
                table_path = tmp_path / f"positions{name}.{storage}"
                source_table = table
                if storage == "h5ad":
                    source_table.write_h5ad(table_path)
                    restored_positions = ad.read_h5ad(table_path)
                else:
                    source_table.write_zarr(table_path)
                    restored_positions = ad.read_zarr(table_path)
                assert_equal(
                    restored_positions.uns["spatialdata_io_positions"],
                    source_table.uns["spatialdata_io_positions"],
                    exact=True,
                )
                assert_equal(restored_positions.obsm, source_table.obsm, exact=True)
                assert restored_positions.obs["instance_id"].dtype == np.uint32
                assert_array_equal(restored_positions.obs["instance_id"], table.obs["instance_id"])
            assert isinstance(table.X, csr_array)
            restored_x = restored.tables[name].X
            assert isinstance(restored_x, (csr_array, csr_matrix))
            assert_array_equal(restored_x.toarray(), table.X.toarray())
            assert restored.tables[name].obs_names.equals(table.obs_names)

    def test_bins_without_feature_slice(self, tmp_path: Path) -> None:
        bundle = write_bundle(tmp_path, segmented=False)
        (tmp_path / "feature_slice.h5").unlink()
        result = visium_hd(bundle.root, bin_sizes=(8,), bin_geometry="squares")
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
        assert error.value.context == ReaderErrorContext("visium_hd", "2 micrometre positions", "3.1.2")
        assert error.value.path == tmp_path / "binned_outputs/square_002um/spatial/tissue_positions.parquet"

    @pytest.mark.parametrize("version", ["4.2.0", "4.0.1"])
    def test_nonfirst_count_version_rejected_before_calibration(
        self, tmp_path: Path, mocker: MockerFixture, version: str
    ) -> None:
        write_bundle(tmp_path, segmented=False)
        conflicting = tmp_path / "binned_outputs/square_016um/filtered_feature_bc_matrix.h5"
        _version(conflicting, version)
        fit = mocker.patch.object(_reader, "fit_slide_frame", side_effect=AssertionError("identity before fitting"))
        with pytest.raises(ReaderFormatError) as error:
            visium_hd(tmp_path, bin_sizes=(8, 16))
        assert str(conflicting) in str(error.value)
        assert version in str(error.value)
        if version == "4.0.1":
            assert "4.1.0" in str(error.value)
        fit.assert_not_called()

    def test_selected_bin_calibration_rejected_before_fitting(self, tmp_path: Path, mocker: MockerFixture) -> None:
        write_bundle(tmp_path, segmented=False)
        path = tmp_path / "binned_outputs/square_008um/spatial/scalefactors_json.json"
        calibration = json.loads(path.read_text())
        calibration["bin_size_um"] = 16
        path.write_text(json.dumps(calibration))
        fit = mocker.patch.object(_reader, "fit_slide_frame", side_effect=AssertionError("calibration before fitting"))
        with pytest.raises(ReaderFormatError, match="bin_size_um") as error:
            visium_hd(tmp_path, bin_sizes=(8,))
        assert str(path) in str(error.value)
        fit.assert_not_called()

    def test_coarse_bin_cannot_reuse_native_calibration(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, segmented=False)
        native = tmp_path / "binned_outputs/square_002um/spatial/scalefactors_json.json"
        coarse = tmp_path / "binned_outputs/square_008um/spatial/scalefactors_json.json"
        coarse.unlink()
        coarse.symlink_to(native)
        with pytest.raises(ReaderFormatError, match="bin_size_um=8") as error:
            visium_hd(tmp_path, bin_sizes=(8,))
        assert str(native) in str(error.value)

    @pytest.mark.parametrize(
        "relative",
        [
            "binned_outputs/square_016um/filtered_feature_bc_matrix.h5",
            "segmented_outputs/filtered_feature_cell_matrix.h5",
            "binned_outputs/square_002um/raw_feature_bc_matrix.h5",
        ],
        ids=["bin", "cell", "raw-nucleus"],
    )
    def test_selected_library_conflict_before_calibration(
        self, tmp_path: Path, mocker: MockerFixture, relative: str
    ) -> None:
        write_bundle(tmp_path)
        _library(tmp_path / "binned_outputs/square_008um/filtered_feature_bc_matrix.h5", "expected-library")
        conflicting = tmp_path / relative
        _library(conflicting, "other-library")
        fit = mocker.patch.object(_reader, "fit_slide_frame", side_effect=AssertionError("identity before fitting"))
        with pytest.raises(ReaderFormatError) as error:
            visium_hd(tmp_path, elements=("bins", "cell_table", "nucleus_table"), bin_sizes=(8, 16))
        message = str(error.value)
        assert str(conflicting) in message
        assert "expected-library" in message
        assert "other-library" in message
        fit.assert_not_called()

    @pytest.mark.parametrize("conflict", ["version", "library"])
    def test_consumed_feature_identity_before_calibration(
        self, tmp_path: Path, mocker: MockerFixture, conflict: str
    ) -> None:
        write_bundle(tmp_path, segmented=False)
        feature = tmp_path / "feature_slice.h5"
        _library(tmp_path / "binned_outputs/square_008um/filtered_feature_bc_matrix.h5", "expected-library")
        if conflict == "library":
            _library(feature, "other-library")
        else:
            _version(feature, "4.0.1")
        fit = mocker.patch.object(_reader, "fit_slide_frame", side_effect=AssertionError("identity before fitting"))
        with pytest.raises(ReaderFormatError) as error:
            visium_hd(tmp_path, bin_sizes=(8,))
        message = str(error.value)
        assert str(feature) in message
        if conflict == "library":
            assert "expected-library" in message
            assert "other-library" in message
        else:
            assert "4.0.1" in message
            assert "4.1.0" in message
        fit.assert_not_called()

    @pytest.mark.parametrize("sizes", [(8, 16), (16, 8)])
    @pytest.mark.parametrize(
        "relative",
        [
            "binned_outputs/square_016um/filtered_feature_bc_matrix.h5",
            "segmented_outputs/filtered_feature_cell_matrix.h5",
            "binned_outputs/square_002um/raw_feature_bc_matrix.h5",
            "feature_slice.h5",
        ],
        ids=["bin", "cell", "raw-nucleus", "feature"],
    )
    def test_sole_known_library_is_propagated(self, tmp_path: Path, relative: str, sizes: tuple[int, ...]) -> None:
        write_bundle(tmp_path)
        _library(tmp_path / relative, "known-library")
        result = visium_hd(tmp_path, elements=("bins", "cell_table", "nucleus_table"), bin_sizes=sizes)
        assert result.attrs["visium_hd"]["library_id"] == "known-library"
        assert result.attrs["visium_hd"]["spaceranger_version"] == "4.1.0"

    def test_unselected_matrices_do_not_contribute_identity(self, tmp_path: Path) -> None:
        write_bundle(tmp_path)
        selected = tmp_path / "binned_outputs/square_008um/filtered_feature_bc_matrix.h5"
        _library(selected, "selected-library")
        for path in tmp_path.glob("**/*matrix.h5"):
            if path != selected:
                _version(path, "9.0.0")
                _library(path, "unselected-library")
                with h5py.File(path, "r+") as source:
                    source.attrs["version"] = 12
        result = visium_hd(tmp_path, elements=("bins",), bin_sizes=(8,))
        assert set(result.tables) == {"square_008um_table"}
        assert result.attrs["visium_hd"]["library_id"] == "selected-library"
        assert result.attrs["visium_hd"]["count_matrix_format_versions"] == [2]

    def test_consumed_matrix_versions_are_scoped_by_artifact_kind(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, segmented=False)
        with h5py.File(tmp_path / "binned_outputs/square_008um/filtered_feature_bc_matrix.h5", "r+") as source:
            source.attrs["version"] = 12
        with h5py.File(tmp_path / "feature_slice.h5", "r+") as source:
            source.attrs["version"] = "12.0.0-rc2"

        result = visium_hd(tmp_path, bin_sizes=(2, 8))

        assert result.attrs["visium_hd"]["count_matrix_format_versions"] == [2, 12]
        assert result.attrs["visium_hd"]["feature_slice_format_version"] == "12.0.0-rc2"
        assert "spatialdata_io_format_version" not in result.attrs

    def test_selected_raw_two_micron_identity_is_read_once(self, tmp_path: Path, mocker: MockerFixture) -> None:
        write_bundle(tmp_path)
        raw = tmp_path / "binned_outputs/square_002um/raw_feature_bc_matrix.h5"
        _library(raw, "raw-library")
        identity = mocker.spy(_metadata, "read_identity")
        decode = mocker.spy(_counts, "read_10x_h5")
        result = visium_hd(tmp_path, elements=("bins", "cell_table", "nucleus_table"), bin_sizes=(2,), bin_counts="raw")
        assert result.attrs["visium_hd"]["library_id"] == "raw-library"
        paths = [call.args[0] for call in identity.call_args_list]
        assert paths.count(raw) == 1
        assert [call.args[0] for call in decode.call_args_list].count(raw) == 1
        assert set(paths) == {
            raw,
            tmp_path / "segmented_outputs/filtered_feature_cell_matrix.h5",
            tmp_path / "feature_slice.h5",
        }

    @pytest.mark.parametrize("nucleus_only", [False, True], ids=["images", "nucleus-geometry"])
    def test_products_without_count_files(self, tmp_path: Path, *, nucleus_only: bool) -> None:
        write_bundle(tmp_path, segmented=nucleus_only, images=not nucleus_only)
        _remove_counts(tmp_path)
        _library(tmp_path / "feature_slice.h5", "feature-library")
        result = visium_hd(
            tmp_path,
            elements=("nucleus_boundaries",) if nucleus_only else ("hires_image", "lowres_image", "cytassist_image"),
        )
        assert not result.tables
        assert set(result.shapes) == ({"nucleus_boundaries"} if nucleus_only else set())
        assert set(result.images) == (set() if nucleus_only else {"hires_image", "lowres_image", "cytassist_image"})
        assert result.attrs["visium_hd"]["library_id"] == "feature-library"
        assert result.attrs["visium_hd"]["spaceranger_version"] == "4.1.0"
        assert "count_matrix_format_versions" not in result.attrs["visium_hd"]
        assert result.attrs["visium_hd"]["feature_slice_format_version"] == "0.1.0"

    def test_source_without_version_takes_no_part_in_agreement(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, segmented=False)
        _version(tmp_path / "feature_slice.h5", None)
        result = visium_hd(tmp_path, bin_sizes=(8,))
        assert result.attrs["visium_hd"]["spaceranger_version"] == "4.1.0"
        assert result.attrs["visium_hd"]["feature_slice_format_version"] == "0.1.0"

    def test_count_free_feature_without_version_records_none(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, segmented=False, images=True)
        _remove_counts(tmp_path)
        _version(tmp_path / "feature_slice.h5", None)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*untested")
            result = visium_hd(tmp_path, elements=("hires_image", "lowres_image"))
        assert set(result.images) == {"hires_image", "lowres_image"}
        assert result.attrs["spatialdata_io_reader"] == "visium_hd"
        assert "spatialdata_io_format_version" not in result.attrs
        assert "spaceranger_version" not in result.attrs["visium_hd"]
        assert "source_software_versions" not in result.attrs["visium_hd"]
        assert result.attrs["visium_hd"]["feature_slice_format_version"] == "0.1.0"

    @pytest.mark.parametrize(("version", "segmented"), [("4.2.0", True), ("9.0.0-rc1+vendor", False), ("dev", True)])
    def test_later_or_opaque_release_reads_by_artifacts(self, tmp_path: Path, version: str, *, segmented: bool) -> None:
        write_bundle(tmp_path, version=version, segmented=segmented)
        with h5py.File(tmp_path / "feature_slice.h5", "r+") as source:
            source.attrs["software_version"] = version
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*untested")
            result = visium_hd(tmp_path, elements=("bins", "cell_table", "nucleus_table") if segmented else ("bins",))
        assert result.attrs["visium_hd"]["spaceranger_version"] == version
        assert result.attrs["visium_hd"]["source_software_versions"] == sorted([version, f"spaceranger-{version}"])
        assert set(result.tables) == {"square_002um_table", "square_008um_table", "square_016um_table"} | (
            {"cell_table", "nucleus_table"} if segmented else set()
        )

    @pytest.mark.parametrize("unused_counts", [False, True], ids=["no-count-files", "unused-count-files"])
    def test_count_free_read_requires_feature_identity(self, tmp_path: Path, *, unused_counts: bool) -> None:
        write_bundle(tmp_path, segmented=False, images=True)
        if not unused_counts:
            _remove_counts(tmp_path)
        (tmp_path / "feature_slice.h5").unlink()
        with pytest.raises(FileNotFoundError, match="feature_slice"):
            visium_hd(tmp_path, elements=("hires_image", "lowres_image"))

    @pytest.mark.parametrize("split", [False, True], ids=["empty-root", "split-root-and-bin"])
    def test_partial_root_spatial_keeps_available_images(self, tmp_path: Path, *, split: bool) -> None:
        write_bundle(tmp_path, segmented=False, images=True)
        root_spatial = tmp_path / "spatial"
        root_spatial.mkdir()
        if split:
            shutil.move(
                tmp_path / "binned_outputs/square_002um/spatial/tissue_hires_image.png",
                root_spatial / "tissue_hires_image.png",
            )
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
        assert_array_equal(hires.data[:, 0, 0].compute(), [0, 1, 2])
        assert_array_equal(lowres.data[:, 0, 0].compute(), [0, 0, 0])

    def test_missing_requested_product_still_fails_without_counts(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, segmented=False, images=True)
        _remove_counts(tmp_path)
        with pytest.raises(FileNotFoundError, match="segmented_outputs"):
            visium_hd(tmp_path, elements=("cell_table",))

    def test_empty_product_selection(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, segmented=False)
        with pytest.raises(ValueError, match="cannot be empty"):
            visium_hd(tmp_path, elements=())

    def test_drop_cell_propagates_to_both_tables_and_nucleus(self, tmp_path: Path) -> None:
        bundle = write_bundle(tmp_path)
        _invalidate(tmp_path, "cell", (2,))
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
        _invalidate(tmp_path, "nucleus", (1,))
        result = visium_hd(tmp_path, elements=("cell_table", "nucleus_table"), invalid_geometries="drop")
        assert result.shapes["cell_boundaries"].index.tolist() == [2, 1]
        assert result.shapes["nucleus_boundaries"].index.tolist() == [2]
        assert result.tables["cell_table"].obs_names.tolist() == [CELL_IDS[1], CELL_IDS[0]]
        assert result.tables["nucleus_table"].obs_names.tolist() == [CELL_IDS[1]]

    def test_default_keep_and_raise(self, tmp_path: Path) -> None:
        write_bundle(tmp_path)
        _invalidate(tmp_path, "cell", (1,))
        kept = visium_hd(tmp_path, elements=("cell_table", "nucleus_boundaries"))
        assert not kept.shapes["cell_boundaries"].loc[1].geometry.is_valid
        assert kept.tables["cell_table"].obs_names.tolist() == [CELL_IDS[1], CELL_IDS[0]]
        with pytest.raises(ReaderFormatError, match="invalid"):
            visium_hd(tmp_path, elements=("cell_table", "nucleus_boundaries"), invalid_geometries="raise")

    def test_drop_rejects_empty_linkage(self, tmp_path: Path) -> None:
        write_bundle(tmp_path)
        _invalidate(tmp_path, "cell", (1, 2, 3))
        with pytest.raises(ReaderFormatError, match="empty boundary selection"):
            visium_hd(tmp_path, elements=("cell_table", "nucleus_boundaries"), invalid_geometries="drop")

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


class TestVisiumHDImagesAndLabels:
    """Channel names, labels, frames and version context through the public reader."""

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
        result = visium_hd(bundle.root, bin_sizes=(8,), bin_geometry="labels", chunks=(1, 2, 3))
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

    def test_registration_error_names_detected_version(self, tmp_path: Path) -> None:
        bundle = write_bundle(tmp_path, sizes=(2, 8), segmented=False, version="3.1.2")
        path = tmp_path / "binned_outputs/square_008um/spatial/tissue_positions.parquet"
        source = pq.read_table(path)
        values = source["pxl_col_in_fullres"].to_numpy().copy()
        values += 1_000_000
        pq.write_table(source.set_column(5, source.schema.field(5), pa.array(values)), path)
        with pytest.raises(ReaderFormatError, match="cross-bin registration residual") as error:
            visium_hd(bundle.root, bin_sizes=(8,))
        assert error.value.context == ReaderErrorContext("visium_hd", "8 micrometre positions", "3.1.2")
        assert error.value.path == path

    def test_cell_feature_names_can_stay_duplicated(self, tmp_path: Path) -> None:
        write_bundle(tmp_path)
        result = visium_hd(tmp_path, elements=("cell_table",), make_var_names_unique=False)
        assert result.tables["cell_table"].var_names.tolist() == ["Gene", "Gene", "Other"]

    def test_raise_policy_accepts_valid_geometry(self, tmp_path: Path) -> None:
        write_bundle(tmp_path)
        result = visium_hd(tmp_path, elements=("cell_table",), invalid_geometries="raise")
        assert result.shapes["cell_boundaries"].index.tolist() == [2, 1]

    def test_drop_rejects_geometry_without_matrix_cells(self, tmp_path: Path) -> None:
        # Filtered counts hold cells 2 and 1; dropping both leaves only the matrix-free cell 3.
        write_bundle(tmp_path)
        _invalidate(tmp_path, "cell", (1, 2))
        with pytest.raises(ReaderFormatError, match="empty selected population"):
            visium_hd(tmp_path, elements=("cell_table",), invalid_geometries="drop")


class TestVisiumHDPathPolicy:
    """Every discovered artifact follows the dataset root's symlink policy.

    Earlier releases accepted these out-of-root symlinks without a policy.
    """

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
