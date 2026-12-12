"""End-to-end synthetic and repository-managed Visium workflows."""

from __future__ import annotations

import gzip
import json
from contextlib import nullcontext
from typing import TYPE_CHECKING, Literal, cast

import anndata as ad
import h5py
import imagecodecs
import numpy as np
import pandas as pd
import pytest
import tifffile
from anndata import read_h5ad
from anndata.tests.helpers import assert_equal
from click.testing import CliRunner
from dask.callbacks import Callback
from scipy import sparse
from spatialdata import SpatialData, transform
from spatialdata.models import get_table_keys
from spatialdata.testing import assert_spatial_data_objects_are_identical
from spatialdata.transformations import BaseTransformation, get_transformation
from xarray import DataArray, DataTree

from spatialdata_io import __version__
from spatialdata_io._cli.commands.visium import visium_command
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.visium import visium
from tests.integration.readers.visium._fixtures import (
    _MEX_MEMBERS,
    _gzip,
    _write_calibrated_grid,
    _write_h5,
    _write_mex,
    _write_spatial,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from geopandas import GeoDataFrame


def _affine_matrix(element: DataArray | DataTree | GeoDataFrame, coordinate_system: str) -> np.ndarray:
    transformation = cast(
        "BaseTransformation",
        get_transformation(element, to_coordinate_system=coordinate_system),
    )
    return np.asarray(transformation.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")))


def _assert_table_contract(result: SpatialData) -> None:
    table = result.tables["table"]
    assert isinstance(table.X, sparse.csr_array)
    assert not isinstance(table.X, sparse.spmatrix)
    assert table.X.format == "csr"
    np.testing.assert_array_equal(
        table.X.toarray(),
        np.asarray([[1, 0, 5], [0, 2, 0], [3, 4, 6]], dtype=np.float32),
    )

    assert table.obs_names.tolist() == ["barcode-a", "barcode-b", "barcode-c"]
    assert table.var_names.tolist() == ["gene-a", "gene-b", "protein-a"]
    assert table.var["gene_ids"].tolist() == ["gene-id-a", "gene-id-b", "antibody-id"]
    assert table.var["feature_types"].tolist() == ["Gene Expression", "Gene Expression", "Antibody Capture"]
    assert table.obs["in_tissue"].tolist() == [1, 1, 1]
    assert table.obs["spot_id"].tolist() == ["barcode-a", "barcode-b", "barcode-c"]
    assert table.obs["region"].tolist() == ["spot_circles"] * 3
    np.testing.assert_array_equal(table.obsm["spatial_pixels"], np.asarray([[20, 10], [40, 30], [60, 50]]))

    assert table.uns["spatial"]["sample"]["scalefactors"]["fiducial_diameter_fullres"] == 8.0
    assert get_table_keys(table) == ("spot_circles", "region", "spot_id")


class TestProductSelection:
    """Only dependencies of explicitly selected products participate in a read."""

    def test_preview_extent_must_fit_in_full_resolution_pixels(self, tmp_path: Path) -> None:
        _write_spatial(tmp_path, version="v2")
        path = tmp_path / "spatial/scalefactors_json.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "tissue_hires_scalef": 1e-308}))
        with pytest.raises(ReaderFormatError, match="finite preview extent"):
            visium(tmp_path, elements=("hires_image",))

    def test_preview_without_spots(self, tmp_path: Path) -> None:
        _write_spatial(tmp_path, version="v2")
        (tmp_path / "filtered_feature_bc_matrix.h5").write_bytes(b"broken")
        (tmp_path / "spatial/tissue_positions.csv").unlink()
        (tmp_path / "spatial/tissue_lowres_image.png").unlink()
        result = visium(tmp_path, elements=("hires_image",))
        assert set(result.images) == {"hires_image"}
        assert result.images["hires_image"].chunksizes == {"c": (1, 1, 1), "y": (4,), "x": (5,)}
        assert not result.shapes
        assert not result.tables
        assert set(result.coordinate_systems) == {"hires_pixels", "pixels"}
        np.testing.assert_array_equal(_affine_matrix(result.images["hires_image"], "pixels"), np.diag([2.0, 2.0, 1.0]))
        with pytest.raises(FileNotFoundError, match="lowres"):
            visium(tmp_path, elements=("lowres_image",))

    @pytest.mark.parametrize(
        ("spacing", "message"),
        [(1e308, "finite full-resolution extent"), (1.6e307, "finite extent derived")],
    )
    def test_calibration_must_cover_the_returned_grids(self, tmp_path: Path, spacing: float, message: str) -> None:
        _write_spatial(tmp_path, version="v2")
        # A rounded 3-pixel preview spans 12 original pixels, beyond the 10-pixel original.
        tifffile.imwrite(
            tmp_path / "slide.tif",
            np.zeros((8, 10), dtype=np.uint8),
            ome=True,
            metadata={"PhysicalSizeX": spacing, "PhysicalSizeY": spacing},
        )
        with pytest.raises(ReaderFormatError, match=message):
            visium(tmp_path, elements=("fullres_image", "lowres_image"), fullres_image_file="slide.tif")

    def test_calibrated_original_alone(self, tmp_path: Path) -> None:
        path = tmp_path / "source"
        tifffile.imwrite(
            path, np.zeros((8, 10), dtype=np.uint8), ome=True, metadata={"PhysicalSizeX": 0.5, "PhysicalSizeY": 0.5}
        )
        (tmp_path / "slide.tif").symlink_to(path)
        tasks = []
        with Callback(pretask=lambda key, *_: tasks.append(key)):
            result = visium(tmp_path, elements=("fullres_image",), fullres_image_file="slide.tif")
        assert not tasks
        assert set(result.images) == {"fullres_image"}
        assert set(result.coordinate_systems) == {"pixels", "global"}
        np.testing.assert_array_equal(
            _affine_matrix(result.images["fullres_image"], "global"), np.diag([0.5, 0.5, 1.0])
        )

    @pytest.mark.cli
    def test_staged_cli_matches_python(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        root = tmp_path / "staged input"
        root.mkdir()
        _write_spatial(root, version="v1")
        _write_h5(root / "matrix.h5")
        (root / "spatial/tissue_lowres_image.png").write_bytes(b"broken")
        (root / "original.png").write_bytes(imagecodecs.png_encode(np.zeros((8, 10), dtype=np.uint8)))
        monkeypatch.chdir(tmp_path)
        (tmp_path / "original.png").mkdir()
        expected = visium(
            root,
            elements=("spots", "fullres_image", "hires_image"),
            dataset_id="slide",
            counts_source="matrix.h5",
            fullres_image_file="original.png",
        )
        result = CliRunner().invoke(
            visium_command,
            [
                "-i",
                root.name,
                "-o",
                "out.zarr",
                "--elements",
                "hires_image",
                "--elements",
                "fullres_image",
                "--elements",
                "spots",
                "--dataset-id",
                "slide",
                "--counts-source",
                "matrix.h5",
                "--fullres-image-file",
                "original.png",
            ],
        )
        assert result.exit_code == 0, result.output
        restored = SpatialData.read(tmp_path / "out.zarr")
        assert set(restored.images) == {"hires_image", "fullres_image"}
        assert get_table_keys(restored.tables["table"]) == ("spot_circles", "region", "spot_id")
        assert set(restored.coordinate_systems) == {"slide_pixels", "slide_hires_pixels", "slide_lowres_pixels"}
        assert restored.attrs == expected.attrs
        assert_equal(restored.tables["table"], expected.tables["table"], exact=True)
        actual = restored.shapes["spot_circles"]
        circles = expected.shapes["spot_circles"]
        assert actual.index.tolist() == circles.index.tolist()
        np.testing.assert_array_equal(actual.geometry, circles.geometry)
        np.testing.assert_array_equal(actual.radius, circles.radius)
        # Zarr can expand an XY scale with an identity channel axis.
        for key, image in restored.images.items():
            np.testing.assert_array_equal(image, expected.images[key])
            np.testing.assert_array_equal(
                _affine_matrix(image, "slide_pixels"), _affine_matrix(expected.images[key], "slide_pixels")
            )
        (root / "spatial/tissue_hires_image.png").unlink()
        failed = CliRunner().invoke(
            visium_command, ["-i", root.name, "-o", "missing.zarr", "--elements", "hires_image"]
        )
        assert failed.exit_code != 0
        assert isinstance(failed.exception, FileNotFoundError)
        assert not (tmp_path / "missing.zarr").exists()

    def test_spots_validate_unused_grid_sites(self, tmp_path: Path) -> None:
        _write_spatial(tmp_path, version="v2")
        _write_h5(tmp_path / "filtered_feature_bc_matrix.h5")
        (tmp_path / "spatial/tissue_hires_image.png").write_bytes(b"broken")
        result = visium(tmp_path, elements=("spots",))
        assert not result.images
        _assert_table_contract(result)
        path = tmp_path / "spatial/tissue_positions.csv"
        path.write_text(path.read_text().replace("3,3,70,80", "0,2,70,80"))
        with pytest.raises(ReaderFormatError, match=r"duplicate array sites.*barcode-a.*unused-grid-spot"):
            visium(tmp_path, elements=("spots",))


class TestVisiumSyntheticWorkflow:
    """Prove every supported count and position layout through the public API."""

    def test_mixed_mex_member_compression(self, tmp_path: Path) -> None:
        mex = tmp_path / "filtered_feature_bc_matrix"
        _write_mex(mex, compressed=False)
        _gzip(mex / "barcodes.tsv")
        _gzip(mex / "matrix.mtx")
        _write_spatial(tmp_path, version="v2")

        _assert_table_contract(visium(tmp_path, dataset_id="sample"))

    @pytest.mark.parametrize("name", _MEX_MEMBERS)
    def test_mex_member_with_plain_and_gzip_spelling(self, tmp_path: Path, name: str) -> None:
        mex = tmp_path / "filtered_feature_bc_matrix"
        _write_mex(mex, compressed=False)
        _write_spatial(tmp_path, version="v2")
        (mex / f"{name}.gz").write_bytes(gzip.compress((mex / name).read_bytes()))

        with pytest.raises(ReaderFormatError, match="ambiguous MEX member spellings") as caught:
            visium(tmp_path, dataset_id="sample")

        assert caught.value.path == mex
        assert caught.value.context.artifact == "count matrix"
        assert repr(name) in str(caught.value)
        assert repr(f"{name}.gz") in str(caught.value)

    @pytest.mark.parametrize(
        ("source_dtype", "values"),
        [("int32", (2**24, 1)), ("float64", (0.5, 0.5)), ("float64", (-1.0, 2.0))],
    )
    def test_rejects_repeated_h5_count_entries(
        self, tmp_path: Path, source_dtype: str, values: tuple[float, float]
    ) -> None:
        """A 10x HDF5 matrix stores each (barcode, feature) count once; repeats are never summed."""
        path = tmp_path / "filtered_feature_bc_matrix.h5"
        _write_h5(path)
        _write_spatial(tmp_path, version="v2")
        with h5py.File(path, "r+") as handle:
            data = handle["matrix/data"][:].astype(source_dtype)
            data[:2] = values
            del handle["matrix/data"]
            handle.create_dataset("matrix/data", data=data)
            handle["matrix/indices"][1] = 0

        with pytest.raises(ReaderFormatError, match=r"repeated \(barcode, feature\) entries") as caught:
            visium(tmp_path)

        assert caught.value.path == path
        assert caught.value.context.artifact == "count matrix"

    def test_rejects_mex_legacy_selector_before_silent_feature_relabeling(self, tmp_path: Path) -> None:
        mex = tmp_path / "filtered_feature_bc_matrix"
        _write_mex(mex, compressed=False)
        _write_spatial(tmp_path, version="v2")
        conflict = mex / "genes.tsv"
        conflict.write_text("wrong-id-a\twrong-a\nwrong-id-b\twrong-b\nwrong-id-c\twrong-c\n", encoding="utf-8")

        with pytest.raises(ReaderFormatError, match=r"genes\.tsv") as caught:
            visium(tmp_path, dataset_id="sample")

        assert caught.value.context.reader == "visium"
        assert caught.value.context.artifact == "count matrix"
        assert str(conflict) in str(caught.value)

    def test_mex_retains_exact_feature_identity_with_benign_legacy_named_artifacts(self, tmp_path: Path) -> None:
        mex = tmp_path / "filtered_feature_bc_matrix"
        _write_mex(mex, compressed=True)
        _write_spatial(tmp_path, version="v2")
        (mex / "genes.tsv").mkdir()
        (mex / "genes.tsv.gz").write_bytes(gzip.compress(b"wrong-id\twrong-name\n"))
        (mex / "other_genes.tsv").write_text("wrong-id\twrong-name\n", encoding="utf-8")

        result = visium(tmp_path, dataset_id="sample")

        _assert_table_contract(result)

    @pytest.mark.parametrize(("version", "barcode_index"), [("v1", 0), ("v1", 1), ("v2", 1)])
    def test_preserves_quoted_multiline_barcodes(
        self, tmp_path: Path, version: Literal["v1", "v2"], barcode_index: int
    ) -> None:
        counts = tmp_path / "filtered_feature_bc_matrix.h5"
        _write_h5(counts)
        _write_spatial(tmp_path, version=version)
        barcodes = ["barcode-a", "barcode-b", "barcode-c"]
        barcodes[barcode_index] += "\ncontinued"
        with h5py.File(counts, "r+") as source:
            del source["matrix/barcodes"]
            source.create_dataset("matrix/barcodes", data=np.asarray([barcode.encode() for barcode in barcodes]))
        filename = "tissue_positions_list.csv" if version == "v1" else "tissue_positions.csv"
        positions = tmp_path / "spatial" / filename
        header = "" if version == "v1" else positions.read_text(encoding="utf-8").splitlines()[0] + "\n"
        rows = [
            f'"{barcode}",1,{index},{2 - index},{10 + 20 * index},{20 + 20 * index}\n'
            for index, barcode in enumerate(barcodes)
        ]
        positions.write_text(header + "".join(rows), encoding="utf-8")

        result = visium(tmp_path)

        table = result.tables["table"]
        assert table.obs_names.tolist() == barcodes
        assert table.obs["spot_id"].tolist() == barcodes
        assert result.shapes["spot_circles"].index.tolist() == barcodes
        assert get_table_keys(table) == ("spot_circles", "region", "spot_id")
        assert isinstance(table.X, sparse.csr_array)
        np.testing.assert_array_equal(table.X.data, np.asarray([1, 5, 2, 3, 4, 6], dtype=np.float32))
        np.testing.assert_array_equal(table.obsm["spatial_pixels"], [[20, 10], [40, 30], [60, 50]])

    @pytest.mark.parametrize("count_format", ["hdf5", "mex"])
    def test_aligns_literal_count_barcodes_to_shuffled_positions(
        self, tmp_path: Path, count_format: Literal["hdf5", "mex"]
    ) -> None:
        """Keep literal barcode identity and count order across the table and spot shapes."""
        barcodes = ("NA", "7", "007")
        if count_format == "hdf5":
            _write_h5(tmp_path / "raw_feature_bc_matrix.h5", barcodes=barcodes)
        else:
            _write_mex(tmp_path / "raw_feature_bc_matrix", compressed=False, barcodes=barcodes)

        _write_spatial(tmp_path, version="v2")
        path = tmp_path / "spatial" / "tissue_positions.csv"
        header = path.read_text(encoding="utf-8").splitlines()[0]
        path.write_text(
            header + "\n007,1,0,2,10,20\nunused,1,3,3,70,80\nNA,1,2,0,50,60\n7,0,1,1,30,40\n",
            encoding="utf-8",
        )

        result = visium(
            tmp_path,
            dataset_id="sample",
            counts_source="raw_feature_bc_matrix.h5" if count_format == "hdf5" else "raw_feature_bc_matrix",
        )

        table = result.tables["table"]
        assert table.obs_names.tolist() == list(barcodes)
        assert table.obs["spot_id"].tolist() == list(barcodes)
        assert table.obs["in_tissue"].tolist() == [1, 0, 1]
        assert result.shapes["spot_circles"].index.tolist() == list(barcodes)
        np.testing.assert_array_equal(table.obsm["spatial_pixels"], [[60, 50], [40, 30], [20, 10]])

    def test_named_positions_accept_reordered_fields_and_project_extensions(self, tmp_path: Path) -> None:
        """Named positions accept reordered fields and project extensions."""
        _write_h5(tmp_path / "filtered_feature_bc_matrix.h5")
        _write_spatial(tmp_path, version="v2")
        path = tmp_path / "spatial" / "tissue_positions.csv"
        positions = pd.read_csv(path)
        positions["quality"] = "good"
        positions[list(reversed(positions.columns))].to_csv(path, index=False)

        result = visium(tmp_path)

        _assert_table_contract(result)
        assert "quality" not in result.tables["table"].obs
        assert result.tables["table"].obs["in_tissue"].dtype == np.dtype(np.uint8)
        for column in ("array_row", "array_col"):
            assert result.tables["table"].obs[column].dtype == np.dtype(np.uint64)

    @pytest.mark.parametrize("barcode", ["barcode", "in_tissue", "pxl_col_in_fullres"])
    def test_preserves_literal_first_headerless_barcode(self, tmp_path: Path, barcode: str) -> None:
        counts = tmp_path / "filtered_feature_bc_matrix.h5"
        _write_h5(counts)
        _write_spatial(tmp_path, version="v1")
        positions = tmp_path / "spatial/tissue_positions_list.csv"
        positions.write_text(positions.read_text(encoding="utf-8").replace("barcode-a,", f"{barcode},", 1))
        with h5py.File(counts, "r+") as source:
            del source["matrix/barcodes"]
            source["matrix/barcodes"] = np.asarray([barcode.encode(), b"barcode-b", b"barcode-c"])

        result = visium(tmp_path)

        assert result.tables["table"].obs["spot_id"].tolist() == [barcode, "barcode-b", "barcode-c"]
        assert result.shapes["spot_circles"].index.tolist() == [barcode, "barcode-b", "barcode-c"]

    def test_reports_invalid_six_field_positions(self, tmp_path: Path) -> None:
        _write_h5(tmp_path / "filtered_feature_bc_matrix.h5")
        _write_spatial(tmp_path, version="v1")
        positions = tmp_path / "spatial/tissue_positions_list.csv"
        positions.write_text("barcode,tissue,row,col,image_row,image_col\n")

        with pytest.raises(ReaderFormatError, match="malformed CSV") as caught:
            visium(tmp_path)

        assert caught.value.path == positions
        assert caught.value.context.artifact == "tissue positions"
        assert "in_tissue" in caught.value.__notes__[0]

    @pytest.mark.parametrize("version", ["v1_headered", "v2"])
    def test_named_positions_preserve_multiline_extension_header(
        self, tmp_path: Path, version: Literal["v1_headered", "v2"]
    ) -> None:
        """Classify the complete logical header before projecting an unused multiline field."""
        _write_h5(tmp_path / "filtered_feature_bc_matrix.h5")
        _write_spatial(tmp_path, version=version)
        filename = "tissue_positions_list.csv" if version == "v1_headered" else "tissue_positions.csv"
        path = tmp_path / "spatial" / filename
        header, *rows = path.read_text(encoding="utf-8").splitlines()
        path.write_text(
            '"quality\ncontinued",' + header + "\n" + "".join("good," + row + "\n" for row in rows), encoding="utf-8"
        )

        result = visium(tmp_path)

        _assert_table_contract(result)
        assert "quality\ncontinued" not in result.tables["table"].obs

    def test_duplicate_raw_header_names_are_rejected_before_projection(self, tmp_path: Path) -> None:
        """Duplicate raw header names are rejected before projection."""
        _write_h5(tmp_path / "filtered_feature_bc_matrix.h5")
        _write_spatial(tmp_path, version="v2")
        path = tmp_path / "spatial" / "tissue_positions.csv"
        header, *rows = path.read_text().splitlines()
        path.write_text(header + ",array_row\n" + "\n".join(row + ",0" for row in rows) + "\n")

        with pytest.raises(ValueError, match="duplicate column"):
            visium(tmp_path)

    @pytest.mark.parametrize("grid_row", [0, 2**64 - 1])
    def test_table_h5ad_roundtrip_preserves_values_and_annotations(self, tmp_path: Path, grid_row: int) -> None:
        """Table h5ad roundtrip preserves values and annotations."""
        _write_h5(tmp_path / "filtered_feature_bc_matrix.h5")
        _write_spatial(tmp_path, version="v2")
        positions = tmp_path / "spatial" / "tissue_positions.csv"
        positions.write_text(positions.read_text().replace("barcode-a,1,0,2,10,20", f"barcode-a,1,{grid_row},2,10,20"))
        result = visium(tmp_path)
        path = tmp_path / "table.h5ad"

        result.tables["table"].write_h5ad(path, convert_strings_to_categoricals=False)
        restored = read_h5ad(path)

        assert isinstance(restored.obs, pd.DataFrame)
        assert isinstance(restored.var, pd.DataFrame)
        assert isinstance(result.tables["table"].obs, pd.DataFrame)
        assert isinstance(result.tables["table"].var, pd.DataFrame)
        assert restored.obs["array_row"].tolist()[0] == grid_row
        assert restored.obs["array_row"].dtype == np.dtype(np.uint64)
        assert restored.obs["in_tissue"].dtype == np.dtype(np.uint8)
        pd.testing.assert_frame_equal(restored.obs, result.tables["table"].obs, check_exact=True)
        pd.testing.assert_frame_equal(restored.var, result.tables["table"].var, check_exact=True)
        expression = restored.X
        expected = result.tables["table"].X
        assert isinstance(expression, sparse.csr_array | sparse.csr_matrix)
        assert isinstance(expected, sparse.csr_array)
        np.testing.assert_array_equal(expression.data, expected.data)
        np.testing.assert_array_equal(expression.indices, expected.indices)
        np.testing.assert_array_equal(expression.indptr, expected.indptr)

    def test_full_uint64_grid_preserves_spatialdata_zarr_linkage(self, tmp_path: Path) -> None:
        """Persist the largest grid coordinate without changing textual spot identity."""
        _write_h5(tmp_path / "filtered_feature_bc_matrix.h5")
        _write_spatial(tmp_path, version="v2")
        positions = tmp_path / "spatial" / "tissue_positions.csv"
        positions.write_text(
            positions.read_text().replace("barcode-a,1,0,2,10,20", f"barcode-a,1,{2**64 - 1},{2**64 - 1},10,20")
        )
        scale_path = tmp_path / "spatial/scalefactors_json.json"
        extensions = {"slide_code": "007", "count": 2, "flag": True}
        scale_path.write_text(json.dumps({**json.loads(scale_path.read_text()), **extensions}))
        result = visium(tmp_path)
        store = tmp_path / "result.zarr"

        result.write(store)
        restored = SpatialData.read(store)
        result.tables["table"].write_h5ad(tmp_path / "table.h5ad")
        assert_equal(read_h5ad(tmp_path / "table.h5ad").uns["spatial"], restored.tables["table"].uns["spatial"])

        for actual in (result, restored):
            table = actual.tables["table"]
            assert table.obs_names.tolist() == ["barcode-a", "barcode-b", "barcode-c"]
            scales = table.uns["spatial"]["sample"]["scalefactors"]
            assert {key: scales[key] for key in extensions} == extensions
            assert actual.shapes["spot_circles"].index.name == "spot_id"
            assert table.obs["spot_id"].tolist() == actual.shapes["spot_circles"].index.tolist()
            assert get_table_keys(table) == ("spot_circles", "region", "spot_id")
            assert table.obs["in_tissue"].dtype == np.dtype(np.uint8)
            for column in ("array_row", "array_col"):
                assert table.obs[column].dtype == np.dtype(np.uint64)
                assert table.obs[column].tolist()[0] == 2**64 - 1
            np.testing.assert_array_equal(table.obsm["spatial_pixels"], [[20, 10], [40, 30], [60, 50]])

    @pytest.mark.parametrize(
        ("counts_kind", "position_version"),
        [("h5", "v1"), ("mex_gz", "v2"), ("mex_plain", "v1_headered")],
    )
    def test_exact_scientific_contract(
        self,
        tmp_path: Path,
        counts_kind: Literal["h5", "mex_gz", "mex_plain"],
        position_version: Literal["v1", "v1_headered", "v2"],
    ) -> None:
        if counts_kind == "h5":
            _write_h5(tmp_path / "filtered_feature_bc_matrix.h5")
            dataset_id = None
        else:
            _write_mex(tmp_path / "filtered_feature_bc_matrix", compressed=counts_kind == "mex_gz")
            dataset_id = "sample"

        _write_spatial(tmp_path, version=position_version)
        fullres = tmp_path / "fullres.tif"
        fullres_data = np.arange(3 * 6 * 8, dtype=np.uint16).reshape(3, 6, 8)
        tifffile.imwrite(fullres, fullres_data, metadata={"axes": "CYX"}, photometric="minisblack", tile=(16, 16))

        result = visium(
            tmp_path,
            dataset_id=dataset_id,
            fullres_image_file=fullres,
            scale_factors=(2,),
            chunks=(1, 3, 4),
        )

        assert set(result.images) == {"fullres_image", "hires_image", "lowres_image"}
        assert set(result.shapes) == {"spot_circles"}
        assert set(result.tables) == {"table"}
        # Without a verifiable calibration no element is placed in micrometres.
        assert sorted(result.coordinate_systems) == ["sample_hires_pixels", "sample_lowres_pixels", "sample_pixels"]

        assert result.attrs["spatialdata_io_software_version"] == __version__
        assert result.attrs["spatialdata_io_reader"] == "visium"
        assert "spatialdata_io_format_version" not in result.attrs
        if counts_kind == "h5":
            assert result.attrs["visium"] == {
                "dataset_id": "sample",
                "count_matrix_format_version": 2,
                "spaceranger_version": "9.9.9",
            }
        else:
            assert result.attrs["visium"] == {"dataset_id": "sample"}

        full_pyramid = result.images["fullres_image"]
        assert isinstance(full_pyramid, DataTree)
        assert list(full_pyramid.children) == ["scale0", "scale1"]
        assert full_pyramid["scale1"]["image"].shape == (3, 3, 4)

        full_image = full_pyramid["scale0"]["image"]
        assert full_image.dims == ("c", "y", "x")
        assert full_image.shape == (3, 6, 8)
        assert full_image.dtype == np.dtype(np.uint16)
        assert full_image.chunksizes == {"c": (1, 1, 1), "y": (3, 3), "x": (4, 4)}
        np.testing.assert_array_equal(full_image.data.compute(), fullres_data)

        hires = result.images["hires_image"]
        assert isinstance(hires, DataArray)
        assert hires.shape == (3, 4, 5)
        assert hires.chunksizes == {"c": (1, 1, 1), "y": (3, 1), "x": (4, 1)}
        np.testing.assert_array_equal(_affine_matrix(hires, "sample_pixels"), np.diag([2.0, 2.0, 1.0]))

        circles = result.shapes["spot_circles"]
        assert circles.index.tolist() == ["barcode-a", "barcode-b", "barcode-c"]
        assert circles.index.name == "spot_id"
        np.testing.assert_array_equal(circles.geometry.x, np.asarray([20.0, 40.0, 60.0]))
        np.testing.assert_array_equal(circles.geometry.y, np.asarray([10.0, 30.0, 50.0]))
        np.testing.assert_array_equal(circles["radius"], np.asarray([3.0, 3.0, 3.0]))

        _assert_table_contract(result)

    def test_raw_counts_preserve_non_tissue_barcodes(self, tmp_path: Path) -> None:
        raw_counts = tmp_path / "raw_feature_bc_matrix.h5"
        _write_h5(raw_counts)
        _write_spatial(tmp_path, version="v2", in_tissue=(1, 0, 1, 0))

        (tmp_path / "filtered_feature_bc_matrix.h5").symlink_to(raw_counts)
        with pytest.raises(ReaderFormatError, match=r"filtered barcodes outside tissue.*barcode-b"):
            visium(tmp_path)
        result = visium(tmp_path, counts_source=raw_counts.name)

        table = result.tables["table"]
        assert table.obs_names.tolist() == ["barcode-a", "barcode-b", "barcode-c"]
        assert table.obs["in_tissue"].tolist() == [1, 0, 1]
        assert result.shapes["spot_circles"].index.tolist() == ["barcode-a", "barcode-b", "barcode-c"]

    def test_legacy_h5_filename_prefix_supplies_dataset_id(self, tmp_path: Path) -> None:
        _write_h5(tmp_path / "legacy_filtered_feature_bc_matrix.h5", library_id=None)
        _write_spatial(tmp_path, version="v1")

        result = visium(tmp_path)

        assert result.attrs["visium"]["dataset_id"] == "legacy"
        assert set(result.shapes) == {"spot_circles"}
        assert result.tables["table"].obs["region"].tolist() == ["spot_circles"] * 3

    @pytest.mark.parametrize("format_name", ["h5", "mex"])
    def test_absolute_artifact_overrides_may_live_outside_root(self, tmp_path: Path, format_name: str) -> None:
        root = tmp_path / "dataset"
        external = tmp_path / "external"
        root.mkdir()
        external.mkdir()
        if format_name == "h5":
            counts = external / "counts.h5"
            _write_h5(counts)
        else:
            counts = external / "counts"
            _write_mex(counts, compressed=False)
            _gzip(counts / "features.tsv")
        _write_spatial(root, version="v2")

        result = visium(
            root,
            dataset_id="sample",
            counts_source=counts,
        )

        _assert_table_contract(result)

    def test_store_roundtrip_preserves_public_elements(self, tmp_path: Path) -> None:
        source = tmp_path / "source"
        source.mkdir()
        _write_h5(source / "filtered_feature_bc_matrix.h5")
        _write_spatial(source, version="v2")
        fullres = source / "fullres.tif"
        tifffile.imwrite(fullres, np.arange(48, dtype=np.uint16).reshape(6, 8), metadata={"axes": "YX"})
        result = visium(source, fullres_image_file=fullres.name)
        store = tmp_path / "result.zarr"

        for storage in ("h5ad", "zarr"):
            table_path = tmp_path / f"positions_visium.{storage}"
            source_table = result.tables["table"]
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
        result.write(store)
        restored = SpatialData.read(store)

        assert restored.attrs == result.attrs
        assert restored.tables["table"].uns["spatial"]["sample"]["metadata"]["software_version"] == "spaceranger-9.9.9"
        assert set(restored.images) == {"fullres_image", "hires_image", "lowres_image"}
        # The full-resolution fixture fits within the automatic pyramid threshold.
        assert isinstance(restored.images["fullres_image"], DataArray)
        assert set(restored.shapes) == {"spot_circles"}
        assert restored.tables["table"].shape == (3, 3)


class TestVisiumImagesAndNames:
    """Channel names follow declared colour models and derived names are repaired."""

    def test_isotropic_original_registered_to_all_elements_and_persisted(self, tmp_path: Path) -> None:
        source_pixels = np.arange(80 * 96, dtype=np.uint8).reshape(80, 96)
        _write_calibrated_grid(tmp_path, source_pixels)
        original = tmp_path / "original.ome.tif"
        with tifffile.TiffWriter(original, ome=True) as writer:
            writer.write(np.zeros((40, 48), dtype=np.uint8), metadata={"PhysicalSizeX": 1.0, "PhysicalSizeY": 1.0})
            writer.write(
                source_pixels,
                tile=(16, 16),
                metadata={"PhysicalSizeX": 500, "PhysicalSizeXUnit": "nm", "PhysicalSizeY": 0.5},
            )
        pixel_tasks: list[object] = []
        with Callback(pretask=lambda key, *_: pixel_tasks.append(key)):
            result = visium(tmp_path, fullres_image_file=original, tiff_series=1, scale_factors=(2,))
        assert not pixel_tasks
        _assert_table_contract(result)
        store = tmp_path / "calibrated.zarr"
        result.write(store)
        restored = SpatialData.read(store)
        expected_um = np.asarray([[10.0, 5.0], [20.0, 15.0], [30.0, 25.0]])

        for actual in (result, restored):
            assert set(actual.coordinate_systems) == {
                "global",
                "sample_pixels",
                "sample_hires_pixels",
                "sample_lowres_pixels",
            }
            table = actual.tables["table"]
            np.testing.assert_array_equal(table.obsm["spatial"], expected_um)
            np.testing.assert_array_equal(table.obsm["spatial_pixels"], [[20, 10], [40, 30], [60, 50]])
            assert get_table_keys(table) == ("spot_circles", "region", "spot_id")
            description = table.uns["spatialdata_io_positions"]["coordinates"]["spatial"]
            assert description["frame"] == "global"
            assert description["units"] == "micrometer"
            np.testing.assert_array_equal(description["axes"], ["x", "y"])

            circles = actual.shapes["spot_circles"]
            assert table.obs["spot_id"].tolist() == circles.index.tolist()
            np.testing.assert_array_equal(_affine_matrix(circles, "global"), np.diag([0.5, 0.5, 1.0]))
            np.testing.assert_array_equal(circles.radius, [3.0, 3.0, 3.0])
            in_um = transform(circles, to_coordinate_system="global")
            np.testing.assert_array_equal(np.column_stack((in_um.geometry.x, in_um.geometry.y)), expected_um)
            np.testing.assert_array_equal(in_um.radius, [1.5, 1.5, 1.5])

            fullres = actual.images["fullres_image"]
            assert isinstance(fullres, DataTree)
            base = fullres["scale0"]["image"]
            np.testing.assert_array_equal(base.data[0, :4, :8].compute(), source_pixels[:4, :8])
            np.testing.assert_array_equal(_affine_matrix(base, "global"), np.diag([0.5, 0.5, 1.0]))
            np.testing.assert_array_equal(_affine_matrix(fullres["scale1"]["image"], "global"), np.eye(3))
            for name, step in (("hires", 2), ("lowres", 4)):
                image = actual.images[f"{name}_image"]
                assert isinstance(image, DataArray)
                np.testing.assert_array_equal(image.data.compute()[0], source_pixels[::step, ::step])
                np.testing.assert_array_equal(_affine_matrix(image, "sample_pixels"), np.diag([step, step, 1.0]))
                global_transform = _affine_matrix(image, "global")
                np.testing.assert_array_equal(global_transform, np.diag([step / 2, step / 2, 1.0]))
                png_centres = table.obsm["spatial_pixels"] / step
                np.testing.assert_array_equal(png_centres @ global_transform[:2, :2].T, expected_um)

    @pytest.mark.parametrize(
        ("metadata", "data_axes"),
        [
            ({"PhysicalSizeX": 0.5}, None),
            ({"PhysicalSizeX": 0.5, "PhysicalSizeY": 0.75}, None),
            ({"PhysicalSizeX": 0.5, "PhysicalSizeY": 0.5}, "XY"),
        ],
        ids=["partial", "anisotropic", "reassigned-axes"],
    )
    def test_pixel_frames_without_usable_ome_spacing(
        self, tmp_path: Path, metadata: dict[str, float], data_axes: str | None
    ) -> None:
        source_pixels = np.zeros((80, 96), dtype=np.uint8)
        _write_calibrated_grid(tmp_path, source_pixels.T if data_axes == "XY" else source_pixels)
        original = tmp_path / "original.ome.tif"
        tifffile.imwrite(original, source_pixels, ome=True, metadata=metadata)

        result = visium(tmp_path, fullres_image_file=original, data_axes=data_axes)

        assert "global" not in result.coordinate_systems
        assert set(result.tables["table"].obsm) == {"spatial_pixels"}
        _assert_table_contract(result)

    @pytest.mark.parametrize(("name", "shape"), [("hires", (37, 48)), ("lowres", (20, 21))])
    @pytest.mark.parametrize("ome", [False, True])
    def test_original_rejects_incompatible_png_grid(
        self, tmp_path: Path, name: str, shape: tuple[int, int], *, ome: bool
    ) -> None:
        source_pixels = np.zeros((80, 96), dtype=np.uint8)
        _write_calibrated_grid(tmp_path, source_pixels)
        original = tmp_path / "original.tif"
        metadata = {"PhysicalSizeX": 0.5, "PhysicalSizeY": 0.5} if ome else None
        tifffile.imwrite(original, source_pixels, ome=ome, metadata=metadata)
        path = tmp_path / "spatial" / f"tissue_{name}_image.png"
        path.write_bytes(imagecodecs.png_encode(np.zeros(shape, dtype=np.uint8)))

        with pytest.raises(ReaderFormatError, match="full-resolution") as caught:
            visium(tmp_path, fullres_image_file=original)

        assert caught.value.context.artifact == f"{name} image"
        assert caught.value.path == path

    def test_only_previews_reject_incompatible_grid(self, tmp_path: Path) -> None:
        _write_calibrated_grid(tmp_path, np.zeros((80, 96), dtype=np.uint8))
        lowres = tmp_path / "spatial/tissue_lowres_image.png"
        lowres.write_bytes(imagecodecs.png_encode(np.zeros((16, 24), dtype=np.uint8)))
        with pytest.raises(ReaderFormatError, match="hires image") as error:
            visium(tmp_path)
        assert error.value.path == lowres

    @pytest.mark.parametrize("calibrated", [False, True])
    def test_preserves_spot_centres_outside_the_microscope_grid(self, tmp_path: Path, *, calibrated: bool) -> None:
        pixels = np.zeros((80, 96), dtype=np.uint8)
        _write_calibrated_grid(tmp_path, pixels)
        positions_path = tmp_path / "spatial" / "tissue_positions.csv"
        positions_path.write_text(
            positions_path.read_text().replace(",10,20", ",90.25,-0.5").replace(",30,40", ",-2,99")
        )
        original = tmp_path / "original.tif"
        metadata = {"PhysicalSizeX": 0.5, "PhysicalSizeY": 0.5} if calibrated else None
        tifffile.imwrite(original, pixels, ome=calibrated, metadata=metadata)

        result = visium(tmp_path, fullres_image_file=original)

        table = result.tables["table"]
        expected_xy = [[-0.5, 90.25], [99, -2], [60, 50]]
        np.testing.assert_array_equal(table.obsm["spatial_pixels"], expected_xy)
        circles = result.shapes["spot_circles"]
        np.testing.assert_array_equal(np.column_stack((circles.geometry.x, circles.geometry.y)), expected_xy)
        assert table.obs["spot_id"].tolist() == circles.index.tolist()
        if calibrated:
            expected_um = [[-0.25, 45.125], [49.5, -1], [30, 25]]
            np.testing.assert_array_equal(table.obsm["spatial"], expected_um)
            in_um = transform(circles, to_coordinate_system="global")
            np.testing.assert_array_equal(np.column_stack((in_um.geometry.x, in_um.geometry.y)), expected_um)
        else:
            assert set(table.obsm) == {"spatial_pixels"}

    def test_isotropic_original_rejects_nonfinite_calibrated_centres(self, tmp_path: Path) -> None:
        pixels = np.zeros((80, 96), dtype=np.uint8)
        _write_calibrated_grid(tmp_path, pixels)
        positions_path = tmp_path / "spatial" / "tissue_positions.csv"
        positions_path.write_text(positions_path.read_text().replace(",10,20", ",10,1e308"))
        original = tmp_path / "original.ome.tif"
        tifffile.imwrite(original, pixels, ome=True, metadata={"PhysicalSizeX": 2, "PhysicalSizeY": 2})

        with pytest.raises(ReaderFormatError, match="finite spot centres in micrometres") as caught:
            visium(tmp_path, fullres_image_file=original)

        assert caught.value.context.artifact == "tissue positions"
        assert caught.value.path == positions_path

    @pytest.mark.parametrize(
        ("kind", "expected"),
        [
            ("rgb", ["r", "g", "b"]),
            ("if_ome", ["DAPI", "CD3", "CD8", "PanCK"]),
            ("if_plain", [0, 1, 2, 3]),
        ],
    )
    def test_channel_coordinates_are_exact(self, tmp_path: Path, kind: str, expected: list[object]) -> None:
        _write_h5(tmp_path / "filtered_feature_bc_matrix.h5")
        _write_spatial(tmp_path, version="v2")
        (tmp_path / "spatial" / "tissue_lowres_image.png").write_bytes(
            imagecodecs.png_encode(np.zeros((2, 3, 4), dtype=np.uint8))
        )
        fullres = tmp_path / "fullres.tif"
        if kind == "rgb":
            values = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)
            tifffile.imwrite(fullres, values, photometric="rgb")
            values = np.moveaxis(values, -1, 0)
        else:
            values = np.arange(4 * 6 * 8, dtype=np.uint16).reshape(4, 6, 8)
            metadata: dict[str, object] = {"axes": "CYX"}
            if kind == "if_ome":
                metadata["Channel"] = {"Name": expected}
            tifffile.imwrite(fullres, values, ome=kind == "if_ome", photometric="minisblack", metadata=metadata)

        result = visium(tmp_path, fullres_image_file=fullres.name)

        full = result.images["fullres_image"]
        assert full.coords["c"].to_numpy().tolist() == expected
        assert full.dtype == values.dtype
        np.testing.assert_array_equal(full.data.compute(), values)
        assert result.images["hires_image"].coords["c"].to_numpy().tolist() == ["r", "g", "b"]
        assert result.images["lowres_image"].coords["c"].to_numpy().tolist() == ["r", "g", "b", "a"]

        store = tmp_path / "result.zarr"
        result.write(store)
        restored = SpatialData.read(store)
        assert restored.images["fullres_image"].coords["c"].to_numpy().tolist() == expected

    def test_multi_series_tiff_requires_a_selection(self, tmp_path: Path) -> None:
        _write_h5(tmp_path / "filtered_feature_bc_matrix.h5")
        _write_spatial(tmp_path, version="v2")
        fullres = tmp_path / "fullres.tif"
        with tifffile.TiffWriter(fullres) as writer:
            writer.write(np.zeros((5, 7), dtype=np.uint8), photometric="minisblack")
            writer.write(np.ones((9, 11), dtype=np.uint8), photometric="minisblack")

        with pytest.raises(ReaderFormatError, match="2 TIFF series") as caught:
            visium(tmp_path, fullres_image_file=fullres)
        assert caught.value.context.detected_version == "9.9.9"

        result = visium(tmp_path, fullres_image_file=fullres, tiff_series=1)
        assert result.images["fullres_image"].shape == (1, 9, 11)

    def test_unusable_library_id_is_sanitized(self, tmp_path: Path) -> None:
        _write_h5(tmp_path / "filtered_feature_bc_matrix.h5", library_id=b"V1 Mouse:Brain")
        _write_spatial(tmp_path, version="v2")

        with pytest.warns(UserWarning, match=r"HDF5 library ID 'V1 Mouse:Brain' .* using 'V1_Mouse_Brain'"):
            result = visium(tmp_path)

        assert set(result.shapes) == {"spot_circles"}
        assert set(result.images) == {"hires_image", "lowres_image"}
        assert get_table_keys(result.tables["table"]) == ("spot_circles", "region", "spot_id")
        assert result.tables["table"].uns["spatialdata_io_positions"]["coordinates"]["spatial_pixels"]["frame"] == (
            "V1_Mouse_Brain_pixels"
        )
        assert sorted(result.coordinate_systems) == [
            "V1_Mouse_Brain_hires_pixels",
            "V1_Mouse_Brain_lowres_pixels",
            "V1_Mouse_Brain_pixels",
        ]
        result.write(tmp_path / "result.zarr")
        assert set(SpatialData.read(tmp_path / "result.zarr").shapes) == {"spot_circles"}

    @pytest.mark.parametrize(
        ("counts", "make_unique", "expected", "warning"),
        [
            ("h5", True, ["gene-a", "gene-a-1", "protein-a"], None),
            ("mex", True, ["gene-a", "gene-a-2", "gene-a-1"], "suffix"),
            ("mex", False, ["gene-a", "gene-a", "gene-a-1"], "Variable names are not unique"),
        ],
    )
    def test_feature_name_uniqueness_is_optional(
        self, tmp_path: Path, counts: str, expected: list[str], warning: str | None, *, make_unique: bool
    ) -> None:
        if counts == "h5":
            _write_h5(tmp_path / "filtered_feature_bc_matrix.h5")
            with h5py.File(tmp_path / "filtered_feature_bc_matrix.h5", "r+") as source:
                source["matrix/features/name"][1] = b"gene-a"
        else:
            mex = tmp_path / "filtered_feature_bc_matrix"
            _write_mex(mex, compressed=False)
            features = (mex / "features.tsv").read_text(encoding="utf-8").replace("\tgene-b\t", "\tgene-a\t")
            (mex / "features.tsv").write_text(features.replace("protein-a", "gene-a-1"), encoding="utf-8")
        _write_spatial(tmp_path, version="v2")

        with nullcontext() if warning is None else pytest.warns(UserWarning, match=warning):
            result = visium(tmp_path, dataset_id="sample", make_var_names_unique=make_unique)

        assert result.tables["table"].var_names.tolist() == expected
        assert result.tables["table"].var["gene_ids"].tolist() == ["gene-id-a", "gene-id-b", "antibody-id"]

    @pytest.mark.parametrize(
        ("software_version", "has_matrix_version"),
        [("spaceranger-4.1.0-rc1+vendor", True), ("development-build", False), (None, True), (None, False)],
    )
    def test_producer_metadata_stays_in_scope(
        self, tmp_path: Path, software_version: str | None, *, has_matrix_version: bool
    ) -> None:
        path = tmp_path / "filtered_feature_bc_matrix.h5"
        _write_h5(path)
        with h5py.File(path, "r+") as source:
            if software_version is None:
                del source.attrs["software_version"]
            else:
                source.attrs["software_version"] = software_version
            if not has_matrix_version:
                del source.attrs["version"]
        _write_spatial(tmp_path, version="v2")

        result = visium(tmp_path)

        source_metadata = {"chemistry_description": "Synthetic chemistry"}
        version_metadata: dict[str, int | str] = {"count_matrix_format_version": 2} if has_matrix_version else {}
        if software_version is not None:
            source_metadata["software_version"] = software_version
        if software_version and software_version.startswith("spaceranger-"):
            version_metadata["spaceranger_version"] = software_version.removeprefix("spaceranger-")
        assert result.tables["table"].uns["spatial"]["sample"]["metadata"] == source_metadata
        assert result.attrs["visium"] == {"dataset_id": "sample", **version_metadata}
        assert "spatialdata_io_format_version" not in result.attrs


class TestVisiumPathPolicy:
    """Every selected artifact follows the dataset root symlink policy."""

    @pytest.mark.parametrize("counts", ["h5", "mex"])
    def test_out_of_root_symlinks_require_the_relaxed_policy(
        self, tmp_path: Path, link_outside_root: Callable[[Path], Path], counts: Literal["h5", "mex"]
    ) -> None:
        if counts == "h5":
            _write_h5(tmp_path / "filtered_feature_bc_matrix.h5")
            linked = [tmp_path / "filtered_feature_bc_matrix.h5"]
        else:
            _write_mex(tmp_path / "filtered_feature_bc_matrix", compressed=False)
            # The MEX reader opens these three files below the discovered directory.
            _gzip(tmp_path / "filtered_feature_bc_matrix" / "matrix.mtx")
            linked = [tmp_path / "filtered_feature_bc_matrix" / "matrix.mtx.gz"]
        _write_spatial(tmp_path, version="v2")
        linked += [tmp_path / "spatial" / "tissue_positions.csv", tmp_path / "spatial" / "tissue_hires_image.png"]
        expected = visium(tmp_path, dataset_id="sample")
        for artifact in linked:
            link_outside_root(artifact)

        with pytest.raises(ReaderFormatError, match="path_policy='relaxed'"):
            visium(tmp_path, dataset_id="sample")

        relaxed = visium(tmp_path, dataset_id="sample", path_policy="relaxed")
        assert_spatial_data_objects_are_identical(relaxed, expected)

    def test_mex_compression_uses_the_member_spelling_before_symlink_resolution(self, tmp_path: Path) -> None:
        mex = tmp_path / "filtered_feature_bc_matrix"
        _write_mex(mex, compressed=False)
        _write_spatial(tmp_path, version="v2")
        _gzip(mex / "barcodes.tsv")
        for name, canonical_name in (("matrix.mtx", "matrix.payload.gz"), ("barcodes.tsv.gz", "barcodes.payload")):
            source = mex / name
            target = source.rename(tmp_path / canonical_name)
            source.symlink_to(target)

        _assert_table_contract(visium(tmp_path, dataset_id="sample"))

    def test_relative_mex_member_follows_the_path_policy(
        self, tmp_path: Path, link_outside_root: Callable[[Path], Path]
    ) -> None:
        mex = tmp_path / "selected"
        _write_mex(mex, compressed=False)
        _gzip(mex / "features.tsv")
        _write_spatial(tmp_path, version="v2")
        link_outside_root(mex / "features.tsv.gz")

        with pytest.raises(ReaderFormatError, match="resolving outside the dataset root"):
            visium(tmp_path, dataset_id="sample", counts_source="selected")

        _assert_table_contract(visium(tmp_path, dataset_id="sample", counts_source="selected", path_policy="relaxed"))

    def test_relative_overrides_follow_the_path_policy(
        self, tmp_path: Path, link_outside_root: Callable[[Path], Path]
    ) -> None:
        _write_h5(tmp_path / "selected.h5")
        _write_spatial(tmp_path, version="v2")
        options = {"counts_source": "selected.h5"}
        expected = visium(tmp_path, dataset_id="sample", **options)
        link_outside_root(tmp_path / "selected.h5")

        with pytest.raises(ReaderFormatError, match="path_policy='relaxed'"):
            visium(tmp_path, dataset_id="sample", **options)

        relaxed = visium(tmp_path, dataset_id="sample", path_policy="relaxed", **options)
        assert_spatial_data_objects_are_identical(relaxed, expected)

    def test_strict_rejects_each_discovered_artifact(
        self, tmp_path: Path, link_outside_root: Callable[[Path], Path]
    ) -> None:
        _write_mex(tmp_path / "filtered_feature_bc_matrix", compressed=False)
        _write_spatial(tmp_path, version="v2")
        artifacts = [
            "filtered_feature_bc_matrix/barcodes.tsv",
            "filtered_feature_bc_matrix/features.tsv",
            "spatial/scalefactors_json.json",
            "spatial/tissue_lowres_image.png",
        ]
        for artifact in artifacts:
            target = link_outside_root(tmp_path / artifact)
            with pytest.raises(ReaderFormatError, match="resolving outside the dataset root"):
                visium(tmp_path, dataset_id="sample")
            (tmp_path / artifact).unlink()
            target.rename(tmp_path / artifact)


class TestCountEncodings:
    """Check matrix-specific axes and optional annotations through public reads."""

    @pytest.mark.parametrize("kind", ["genome", "probe"])
    def test_feature_identity(self, tmp_path: Path, kind: str) -> None:
        _write_spatial(tmp_path, version="v1")
        path = tmp_path / "custom.h5"
        _write_h5(path)
        with h5py.File(path, "r+") as file:
            matrix = file["matrix"]
            if kind == "genome":
                matrix.move("features/id", "genes")
                matrix.move("features/name", "gene_names")
                del matrix["features"]
                file.move("matrix", "genome")
            else:
                matrix["features/gene_id"] = np.asarray([b"a", b"b", b"c"])
                matrix["features/genome"] = np.asarray([b"human"] * 3)
                matrix["features/gene ids"] = np.asarray([b"tag1", b"tag2", b"tag3"])
                matrix["filtered_barcodes"] = np.asarray([True, False, True])
        with pytest.warns(UserWarning, match="gene ids") if kind == "probe" else nullcontext():
            result = visium(tmp_path, counts_source=path, elements=("spots",))
        result.write(tmp_path / "spots.zarr")
        table = SpatialData.read(tmp_path / "spots.zarr").tables["table"]
        assert table.var_names.tolist() == ["gene-a", "gene-b", "protein-a"]
        assert table.var["probe_ids" if kind == "probe" else "gene_ids"].tolist() == [
            "gene-id-a",
            "gene-id-b",
            "antibody-id",
        ]
        if kind == "probe":
            assert table.obs["filtered_barcodes"].tolist() == [True, False, True]
            assert table.var["gene_ids"].tolist() == ["a", "b", "c"]
            assert table.var["genome"].tolist() == ["human"] * 3
            assert table.var["gene_ids_1"].tolist() == ["tag1", "tag2", "tag3"]
        else:
            assert list(table.var) == ["gene_ids"]

    @pytest.mark.parametrize(("field", "value"), [("id", b""), ("name", b"A\x00B")])
    def test_invalid_feature_identifier(self, tmp_path: Path, field: str, value: bytes) -> None:
        _write_spatial(tmp_path, version="v2")
        path = tmp_path / "filtered_feature_bc_matrix.h5"
        _write_h5(path)
        with h5py.File(path, "r+") as file:
            file["matrix/features/" + field][0] = value
        with pytest.raises(ReaderFormatError, match="empty or NUL") as error:
            visium(tmp_path)
        assert error.value.path == path

    def test_empty_observation_axis_differs_from_zero_expression(self, tmp_path: Path) -> None:
        _write_spatial(tmp_path, version="v2")
        path = tmp_path / "filtered_feature_bc_matrix.h5"
        _write_h5(path)
        with h5py.File(path, "r+") as file:
            group = file["matrix"]
            for key in ("data", "indices"):
                del group[key]
                group[key] = np.array([], dtype=np.int32)
            group["indptr"][:] = 0
        table = visium(tmp_path, elements=("spots",)).tables["table"]
        assert isinstance(table.X, sparse.csr_array)
        assert table.X.nnz == 0
        assert table.shape == (3, 3)
        with h5py.File(path, "r+") as file:
            group = file["matrix"]
            del group["indptr"], group["barcodes"]
            group["indptr"] = np.array([0], dtype=np.int32)
            group["barcodes"] = np.array([], dtype="S1")
            group["shape"][1] = 0
        with pytest.raises(ReaderFormatError, match=r"empty.*barcodes"):
            visium(tmp_path)
