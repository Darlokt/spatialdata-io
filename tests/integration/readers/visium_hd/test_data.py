"""Independent sparse and geometry oracles for the optional public tiny bundle."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import TYPE_CHECKING, Literal

import h5py
import numpy as np
import pyarrow.parquet as pq
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import csr_array
from shapely.geometry import Polygon

from spatialdata_io import visium_hd
from tests._assertions import json_object, numeric_array

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import pandas as pd
    from numpy.typing import NDArray


def _source_counts(path: Path) -> tuple[csr_array, list[str]]:
    with h5py.File(path, "r") as source:
        matrix = source["matrix"]
        shape = tuple(int(value) for value in matrix["shape"][:])
        counts = csr_array((matrix["data"][:], matrix["indices"][:], matrix["indptr"][:]), shape=(shape[1], shape[0]))
        names = matrix["barcodes"].asstr()[:].tolist()
    return counts, names


def _nucleus_oracle(root: Path, names: pd.Index[str], nvars: int) -> csr_array:
    # Read only the tiny numeric sparse buffers and pointer endpoints needed by
    # projected nuclear mappings. Python integers make summation independent of
    # the implementation's sparse multiplication and accumulation dtype.
    mapping = root / "barcode_mappings.parquet"
    if not mapping.exists():
        mapping = root / "segmented_outputs/barcode_mappings.parquet"
    output_rows = {name: i for i, name in enumerate(names)}
    entries: defaultdict[tuple[int, int], int] = defaultdict(int)
    with (
        h5py.File(root / "binned_outputs/square_002um/raw_feature_bc_matrix.h5", "r") as source,
        pq.ParquetFile(mapping) as mappings,
    ):
        matrix = source["matrix"]
        data, features = matrix["data"][:], matrix["indices"][:]
        for batch in mappings.iter_batches(batch_size=65_536, columns=["square_002um", "cell_id", "in_nucleus"]):
            selected = batch.filter(batch.column("in_nucleus"))
            barcodes = selected.column("square_002um").to_pylist()
            cells = selected.column("cell_id").to_pylist()
            indices = np.array([int(name[8:13]) * 3350 + int(name[14:19]) for name in barcodes], dtype=np.int64)
            if not len(indices):
                continue
            order = np.argsort(indices)
            starts = matrix["indptr"][indices[order]]
            ends = matrix["indptr"][indices[order] + 1]
            for position, start, end in zip(order, starts, ends, strict=True):
                target = output_rows.get(cells[position])
                if target is None:
                    continue
                for i in range(int(start), int(end)):
                    entries[target, int(features[i])] += int(data[i])
    rows: list[int] = []
    cols: list[int] = []
    values: list[int] = []
    for (row, col), value in entries.items():
        rows.append(row)
        cols.append(col)
        values.append(value)
    return csr_array((np.array(values, dtype=np.int64), (rows, cols)), shape=(len(names), nvars))


class TestVisiumHDData:
    """Exact source counts and geometry on the public tiny bundle."""

    def test_coarse_registration_against_native(
        self, tmp_path: Path, require_test_dataset: Callable[[str], Path]
    ) -> None:
        root = require_test_dataset("visium_hd_tiny")
        native = visium_hd(root, elements=("bins",), bin_sizes=(8, 16))
        staged = tmp_path / "binned_outputs"
        staged.mkdir()
        for size in (8, 16):
            name = f"square_{size:03d}um"
            (staged / name).symlink_to((root / "binned_outputs" / name).resolve(), target_is_directory=True)

        # The tiny export has 3350 sites per axis. Both grids end in a partial bin.
        for sizes in ((8, 16), (16,)):
            with pytest.warns(UserWarning, match=f"Fitted registration from the {sizes[0]} µm grid"):
                reduced = visium_hd(tmp_path, bin_sizes=sizes, path_policy="relaxed")

            assert (
                json_object(reduced.attrs, "spatialdata_io", "dataset", "registration")["reference_bin_size_um"]
                == sizes[0]
            )
            for size in sizes:
                key = f"square_{size:03d}um"
                table = reduced.tables[key + "_table"]
                reference = native.tables[key + "_table"]
                assert_array_equal(table.obs_names, reference.obs_names)

                actual = numeric_array(table.obsm["spatial"])
                expected = numeric_array(reference.obsm["spatial"])
                assert_allclose(actual, expected, atol=0.001, rtol=0)
                assert_array_equal(reduced.labels[key].to_numpy(), native.labels[key].to_numpy())

    @pytest.mark.parametrize("size", [8, 16])
    def test_source_points(self, require_test_dataset: Callable[[str], Path], size: int) -> None:
        root = require_test_dataset("visium_hd_tiny")
        name = f"square_{size:03d}um"
        base = root / "binned_outputs" / name
        source, names = _source_counts(base / "filtered_feature_bc_matrix.h5")
        expected = pq.read_table(base / "spatial/tissue_positions.parquet").to_pandas().set_index("barcode").loc[names]
        result = visium_hd(root, elements=("bins",), bin_sizes=(size,), bin_geometry="source_points")
        table = result.tables[name + "_table"]
        assert isinstance(table.X, csr_array)
        assert_array_equal(table.obs_names, names)
        assert_array_equal(table.X.data, source.data)
        assert_array_equal(table.X.indices, source.indices)
        assert_array_equal(table.X.indptr, source.indptr)
        assert_array_equal(table.obsm["spatial_pixels"], expected[["pxl_col_in_fullres", "pxl_row_in_fullres"]])

    @pytest.mark.parametrize("kind", ["raw", "filtered"])
    def test_bin_counts_and_order(
        self, require_test_dataset: Callable[[str], Path], kind: Literal["raw", "filtered"]
    ) -> None:
        root = require_test_dataset("visium_hd_tiny")
        result = visium_hd(root, elements=("bins",), bin_sizes=(16,), bin_counts=kind, bin_geometry="squares")
        expected, names = _source_counts(root / f"binned_outputs/square_016um/{kind}_feature_bc_matrix.h5")
        table = result.tables["square_016um_table"]
        assert isinstance(table.X, csr_array)
        assert table.obs_names.tolist() == names
        assert (table.X.astype(np.int64) - expected.astype(np.int64)).nnz == 0
        assert table.shape == ((175561 if kind == "raw" else 5262), 32285)
        assert table.var["gene_ids"].is_unique
        assert table.var["feature_types"].unique().tolist() == ["Gene Expression"]
        assert result.coordinate_systems == ["global"]
        assert "format_version" not in json_object(result.attrs, "spatialdata_io")
        metadata = json_object(result.attrs, "spatialdata_io", "dataset", "source")
        assert metadata["spaceranger_version"] == "4.0.1"
        assert metadata["spaceranger_version_labels"] == ["spaceranger-4.0.1"]
        assert json_object(metadata, "count_matrix")["format_versions"] == [2]
        assert json_object(metadata, "feature_slice")["format_version"] == "0.1.0"

    @pytest.mark.slow
    def test_nucleus_counts_and_polygon_vertices(self, require_test_dataset: Callable[[str], Path]) -> None:
        root = require_test_dataset("visium_hd_tiny")
        result = visium_hd(
            root, elements=("bins", "cell_table", "nucleus_table"), bin_sizes=(8,), bin_geometry="squares"
        )
        cells, names = _source_counts(root / "segmented_outputs/filtered_feature_cell_matrix.h5")
        table = result.tables["cell_table"]
        assert table.obs_names.tolist() == names
        assert isinstance(table.X, csr_array)
        assert (table.X.astype(np.int64) - cells.astype(np.int64)).nnz == 0
        nucleus = result.tables["nucleus_table"]
        assert isinstance(nucleus.X, csr_array)
        expected = _nucleus_oracle(root, nucleus.obs_names, nucleus.n_vars)
        assert (nucleus.X.astype(np.int64) - expected).nnz == 0
        assert nucleus.obs_names.equals(table.obs_names)
        assert nucleus.shape == (612, 32285)
        bins = result.tables["square_008um_table"]
        grid = np.column_stack(
            (
                8 * (bins.obs["array_col"].to_numpy() + 0.5),
                8 * (bins.obs["array_row"].to_numpy() + 0.5),
                np.ones(bins.n_obs),
            )
        )
        spatial = numeric_array(bins.obsm["spatial"])
        rigid = np.linalg.lstsq(grid, spatial, rcond=None)[0]
        affine = np.column_stack((rigid, [0.0, 0.0, 1.0]))
        with h5py.File(root / "feature_slice.h5", "r") as source:
            metadata = json.loads(source.attrs["metadata_json"])
        homography = np.array(metadata["transform_matrices"]["spot_colrow_to_microscope_colrow"]).reshape(3, 3)
        for kind in ("cell", "nucleus"):
            source_features = json.loads((root / f"segmented_outputs/{kind}_segmentations.geojson").read_text())[
                "features"
            ]
            expected_rings = {
                feature["properties"]["cell_id"]: feature["geometry"]["coordinates"][0] for feature in source_features
            }
            for identifier, polygon in result.shapes[f"{kind}_boundaries"].geometry.items():
                assert isinstance(polygon, Polygon)
                vertices: NDArray[np.float64] = np.array(polygon.exterior.coords)
                physical = np.column_stack((vertices, np.ones(len(vertices)))) @ np.linalg.inv(affine)
                spot = physical[:, :2] / 2 - 0.5
                pixels = np.column_stack((spot, np.ones(len(spot)))) @ homography.T
                assert_allclose(pixels[:, :2] / pixels[:, 2:], expected_rings[identifier], atol=2e-9, rtol=0)
            assert_array_equal(result.shapes[f"{kind}_boundaries"].index, table.obs["instance_id"])
