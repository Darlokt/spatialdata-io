"""Visium HD bin table composition from count, position and calibration artifacts."""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING, Literal

import h5py
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import csr_array
from spatialdata.models import get_table_keys
from xarray import DataArray

from spatialdata_io import visium_hd
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from tests._assertions import json_object, numeric_array
from tests.integration._tables import assert_table_roundtrip
from tests.integration.readers.visium_hd._fixtures import (
    PROBE_COUNTS,
    PROBE_IDS,
    PROBE_NAMES,
    PROBE_ROWS,
    barcode,
    write_bundle,
    write_counts,
    write_probe_counts,
)

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


class TestBinTables:
    """Calibrated sparse bin matrices without densification."""

    def test_raw_native_counts_shared_with_nuclei(self, tmp_path: Path) -> None:
        bundle = write_bundle(tmp_path, sizes=(2, 8))
        result = visium_hd(tmp_path, elements=("bins", "cell_table", "nucleus_table"), bin_counts="raw")
        assert list(result.tables) == ["cell_table", "nucleus_table", "square_002um_table", "square_008um_table"]
        bins = result.tables["square_002um_table"]
        nuclei = result.tables["nucleus_table"]
        assert isinstance(bins.X, csr_array)
        assert isinstance(nuclei.X, csr_array)
        assert_array_equal(bins.X.toarray(), bundle.raw[2])
        assert_array_equal(nuclei.X.toarray(), bundle.nuclei[[1, 0]])
        assert bins.var_names.tolist() == nuclei.var_names.tolist() == ["Gene", "Gene-1", "Other"]
        assert bins.uns["spatialdata_io_positions"]["coordinates"]["spatial"] == {
            "axes": ["x", "y"],
            "units": "micrometer",
            "frame": "global",
            "position": "nominal bin centre",
            "calibration": {"global": "Space Ranger manufactured bin grid and validated slide fit"},
        }

    @pytest.mark.parametrize(
        ("kind", "unique", "with_probes"),
        [("raw", True, False), ("filtered", False, False), ("raw", True, True), ("filtered", True, True)],
    )
    def test_gene_counts_and_feature_order(
        self, tmp_path: Path, kind: Literal["raw", "filtered"], *, unique: bool, with_probes: bool
    ) -> None:
        bundle = write_bundle(tmp_path, sizes=(2,), segmented=False)
        if with_probes:
            write_probe_counts(tmp_path)
        table = visium_hd(tmp_path, bin_counts=kind, make_var_names_unique=unique).tables["square_002um_table"]
        expected = bundle.raw[2] if kind == "raw" else bundle.raw[2][bundle.filtered_rows[2]]
        assert isinstance(table.X, csr_array)
        assert_array_equal(table.X.toarray(), expected)
        assert table.var_names.tolist() == (["Gene", "Gene-1", "Other"] if unique else ["Gene", "Gene", "Other"])

    def test_expression_stays_sparse(self, tmp_path: Path, mocker: MockerFixture) -> None:
        write_bundle(tmp_path, sizes=(2,), segmented=False)
        mocker.patch.object(csr_array, "toarray", side_effect=AssertionError("expression densification"))
        table = visium_hd(tmp_path, bin_counts="raw").tables["square_002um_table"]
        assert isinstance(table.X, csr_array)
        assert table.X.nnz == 6

    def test_empty_matrix_rejected(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, sizes=(2,), segmented=False)
        directory = tmp_path / "binned_outputs/square_002um"
        count_path = directory / "filtered_feature_bc_matrix.h5"
        write_counts(count_path, np.zeros((0, 3), dtype=np.int32), [], "4.1.0")
        with pytest.raises(ReaderFormatError, match="positive observation and feature dimensions"):
            visium_hd(tmp_path)


class TestCountMatrices:
    @pytest.mark.parametrize(
        ("source_dtype", "first", "second", "output_dtype"),
        [("int32", 2**24, 1, "float32"), ("uint32", 2**32 - 1, 2, "float64")],
    )
    def test_large_h5_bin_counts_preserve_order_positions_and_linkage(
        self, tmp_path: Path, source_dtype: str, first: int, second: int, output_dtype: str
    ) -> None:
        bundle = write_bundle(tmp_path, sizes=(2,), segmented=False)
        baseline = visium_hd(bundle.root, bin_sizes=(2,), bin_geometry="squares").tables["square_002um_table"]
        positions = numeric_array(baseline.obsm["spatial"])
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


class TestProbeCounts:
    def test_embedded_nul_in_probe_id(self, tmp_path: Path) -> None:
        """A unique but unstorable probe ID must never become the feature index."""
        write_bundle(tmp_path, version="3.0.0", sizes=(2,), segmented=False)
        path = write_probe_counts(tmp_path)
        with h5py.File(path, "r+") as handle:
            handle["matrix/features/id"][0] = b"X\0Y"

        with pytest.raises(ReaderFormatError, match=r"/matrix/features/id.*embedded NUL") as error:
            visium_hd(tmp_path, elements=("bins",), bin_sizes=(2,), bin_counts="raw_probe")

        assert error.value.path == path
        assert error.value.context == ReaderErrorContext("visium_hd", "raw probe count matrix", "3.0.0")

    @pytest.mark.parametrize("values", [[b"p", b"q"], [True, False]], ids=["text", "boolean"])
    def test_extra_tag_cannot_supply_probe_ids(self, tmp_path: Path, values: list[bytes] | list[bool]) -> None:
        """Two distinct values would pass a uniqueness check even for boolean tags."""
        write_bundle(tmp_path, version="3.0.0", sizes=(2,), segmented=False)
        path = write_probe_counts(tmp_path, n_probes=2)
        with h5py.File(path, "r+") as handle:
            del handle["matrix/features/gene_id"]
            handle["matrix/features/probe_ids"] = values

        with pytest.raises(ReaderFormatError, match="'probe_ids' conflicts") as error:
            visium_hd(tmp_path, elements=("bins",), bin_sizes=(2,), bin_counts="raw_probe")

        assert error.value.path == path
        assert error.value.context == ReaderErrorContext("visium_hd", "raw probe count matrix", "3.0.0")

    def test_native_probe_points(self, tmp_path: Path) -> None:
        bundle = write_bundle(tmp_path, sizes=(2,), segmented=False)
        write_probe_counts(bundle.root)
        result = visium_hd(tmp_path, bin_geometry="source_points", bin_sizes=(2,), bin_counts="raw_probe")
        assert result.coordinate_systems == ["fullres_pixels"]
        table = result.tables["square_002um_table"]
        assert isinstance(table.X, csr_array)
        assert_array_equal(table.X.toarray(), PROBE_COUNTS)
        assert table.obs["filtered_barcodes"].tolist() == [False, True, True]
        assert_array_equal(table.obs["instance_id"], result.points["square_002um"].compute().index)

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

        metadata = json_object(result.attrs, "visium_hd")
        assert metadata["spaceranger_version"] == version
        assert metadata.get("count_matrix_format_versions", []) == ([2] if segmented else [])
        assert metadata["feature_slice_format_version"] == "0.1.0"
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
            coordinates = numeric_array(table.obsm["spatial"])
            assert_allclose(coordinates, np.column_stack((centroids.x, centroids.y)))
        else:
            labels = result.labels["square_002um"]
            assert isinstance(labels, DataArray)
            expected_grid = np.zeros((17, 17), dtype=np.uint32)
            expected_grid.flat[list(PROBE_ROWS)] = [1, 2, 3]
            assert_array_equal(labels.data.compute(), expected_grid)

    def test_probe_annotations_survive_earlier_case_variants(self, tmp_path: Path) -> None:
        """Earlier tags in HDF5 iteration order cannot displace the probe names or flags."""
        write_bundle(tmp_path, sizes=(2,), segmented=False)
        path = write_probe_counts(tmp_path)
        with h5py.File(path, "r+") as handle:
            handle["matrix/features/Probe_Name"] = [b"a", b"b", b"c"]
            handle["matrix/features/Filtered_Probes"] = [False, True, False]

        repairs = "'Filtered_Probes' -> 'Filtered_Probes_1', 'Probe_Name' -> 'Probe_Name_1'"
        with pytest.warns(UserWarning, match=repairs) as caught:
            result = visium_hd(tmp_path, elements=("bins",), bin_sizes=(2,), bin_counts="raw_probe")
        assert len(caught) == 1
        table = result.tables["square_002um_table"]
        assert table.var_names.tolist() == table.var["probe_ids"].tolist() == list(PROBE_IDS)
        assert table.var["gene_ids"].tolist() == ["gene-a", "gene-a", "gene-b"]
        assert table.var["probe_name"].tolist() == list(PROBE_NAMES)
        assert table.var["Probe_Name_1"].tolist() == ["a", "b", "c"]
        assert table.var["filtered_probes"].tolist() == [True, False, True]
        assert table.var["Filtered_Probes_1"].tolist() == [False, True, False]
        assert table.obs["filtered_barcodes"].tolist() == [False, True, True]
        assert isinstance(table.X, csr_array)
        assert_array_equal(table.X.toarray(), PROBE_COUNTS)

        assert_table_roundtrip(result, tmp_path)

    def test_raw_probe_name_annotation_collision(self, tmp_path: Path) -> None:
        bundle = write_bundle(tmp_path, version="3.0.0", sizes=(2,), segmented=False)
        path = write_probe_counts(bundle.root)
        with h5py.File(path, "r+") as handle:
            handle.create_dataset("matrix/features/probe_name", data=[b"A", b"B", b"C"])

        with pytest.raises(ReaderFormatError, match="conflicts with the stored probe names") as error:
            visium_hd(bundle.root, bin_sizes=(2,), bin_counts="raw_probe")

        assert error.value.path == path
        assert error.value.context == ReaderErrorContext("visium_hd", "raw probe count matrix", "3.0.0")
