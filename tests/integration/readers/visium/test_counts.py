"""Visium count encodings, barcode alignment and source identities."""

from __future__ import annotations

import gzip
from contextlib import nullcontext
from typing import TYPE_CHECKING, Literal

import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from spatialdata import SpatialData
from spatialdata.models import get_table_keys

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.visium import visium
from tests._assertions import json_object
from tests.integration._tables import assert_table_roundtrip
from tests.integration.readers.visium._fixtures import (
    _MEX_MEMBERS,
    _write_h5,
    _write_mex,
    _write_spatial,
    write_spots,
)

if TYPE_CHECKING:
    from pathlib import Path

    from spatialdata_io.readers._utils.metadata.json import JsonValue


class TestCountEncodings:
    @pytest.mark.parametrize(
        ("source_dtype", "values"),
        [("int32", (2**24, 1)), ("float64", (0.5, 0.5)), ("float64", (-1.0, 2.0))],
    )
    def test_rejects_repeated_h5_count_entries(
        self, tmp_path: Path, source_dtype: str, values: tuple[float, float]
    ) -> None:
        """A 10x HDF5 matrix stores each (barcode, feature) count once; repeats are never summed."""
        write_spots(tmp_path)
        path = tmp_path / "filtered_feature_bc_matrix.h5"
        with h5py.File(path, "r+") as handle:
            data = handle["matrix/data"][:].astype(source_dtype)
            data[:2] = values
            del handle["matrix/data"]
            handle.create_dataset("matrix/data", data=data)
            handle["matrix/indices"][1] = 0

        with pytest.raises(ReaderFormatError, match=r"repeated \(barcode, feature\) entries"):
            visium(tmp_path)

    @pytest.mark.parametrize("name", _MEX_MEMBERS)
    def test_mex_member_with_plain_and_gzip_spelling(self, tmp_path: Path, name: str) -> None:
        mex = tmp_path / "filtered_feature_bc_matrix"
        _write_mex(mex, compressed=False)
        _write_spatial(tmp_path, version="v2")
        (mex / f"{name}.gz").write_bytes(gzip.compress((mex / name).read_bytes()))

        with pytest.raises(ReaderFormatError, match="ambiguous MEX member spellings") as caught:
            visium(tmp_path, dataset_id="sample")

        assert repr(name) in str(caught.value)
        assert repr(f"{name}.gz") in str(caught.value)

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
                file.attrs["version"] = 1
            else:
                matrix["features/gene_id"] = np.asarray([b"a", b"b", b"c"])
                matrix["features/genome"] = np.asarray([b"human"] * 3)
                matrix["features/gene ids"] = np.asarray([b"tag1", b"tag2", b"tag3"])
                matrix["features/Probe_IDs"] = [b"a", b"b", b"c"]
                matrix["features/probe_ids_1"] = [b"x", b"y", b"z"]
                matrix["filtered_barcodes"] = np.asarray([True, False, True])

        repairs = "'Probe_IDs' -> 'Probe_IDs_2', 'gene ids' -> 'gene_ids_1'"
        with pytest.warns(UserWarning, match=repairs) if kind == "probe" else nullcontext():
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
            assert table.var["Probe_IDs_2"].tolist() == ["a", "b", "c"]
            assert table.var["probe_ids_1"].tolist() == ["x", "y", "z"]
        else:
            assert list(table.var) == ["gene_ids"]

    @pytest.mark.parametrize("boolean", [False, True], ids=["padded-text", "boolean"])
    def test_extra_tags_stay_annotations(self, tmp_path: Path, *, boolean: bool) -> None:
        """A repaired tag must preserve ordinary values without creating a probe axis."""
        write_spots(tmp_path)
        with h5py.File(tmp_path / "filtered_feature_bc_matrix.h5", "r+") as handle:
            values = [True, False, True] if boolean else np.array(["β".encode(), b"", b"longer"])
            handle["matrix/features/probe ids"] = values

        with pytest.warns(UserWarning, match="'probe ids' -> 'probe_ids_1'") as caught:
            result = visium(tmp_path, elements=("spots",))
        assert len(caught) == 1
        table = result.tables["table"]
        assert list(table.var) == ["gene_ids", "feature_types", "probe_ids_1"]
        assert table.var["probe_ids_1"].tolist() == ([True, False, True] if boolean else ["β", "", "longer"])
        if boolean:
            assert table.var["probe_ids_1"].dtype == np.bool_

        assert_table_roundtrip(result, tmp_path)

    @pytest.mark.parametrize(
        ("field", "value", "problem"),
        [("id", b"", "nonempty gene_ids"), ("name", b"A\x00B", "/matrix/features/name.*embedded NUL")],
    )
    def test_invalid_feature_identifier(self, tmp_path: Path, field: str, value: bytes, problem: str) -> None:
        write_spots(tmp_path)
        path = tmp_path / "filtered_feature_bc_matrix.h5"
        with h5py.File(path, "r+") as file:
            file["matrix/features/" + field][0] = value
        with pytest.raises(ReaderFormatError, match=problem):
            visium(tmp_path)

    def test_empty_observation_axis_differs_from_zero_expression(self, tmp_path: Path) -> None:
        write_spots(tmp_path)
        path = tmp_path / "filtered_feature_bc_matrix.h5"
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


class TestBarcodeAlignment:
    @pytest.mark.parametrize(("member", "field"), [("features.tsv", "gene_ids"), ("barcodes.tsv", "barcode")])
    def test_mex_rejects_embedded_nul(self, tmp_path: Path, member: str, field: str) -> None:
        """Report the affected field and the original MEX member."""
        mex = tmp_path / "filtered_feature_bc_matrix"
        _write_mex(mex, compressed=False)
        _write_spatial(tmp_path, version="v2")
        path = mex / member
        path.write_bytes(path.read_bytes().replace(b"-a", b"\0a", 1))

        with pytest.raises(ReaderFormatError, match=rf"NUL.*{field}") as caught:
            visium(tmp_path, dataset_id="sample", elements=("spots",))
        assert any(str(path) in note for note in caught.value.__notes__)

    def test_mex_reports_feature_errors_before_duplicate_barcodes(self, tmp_path: Path) -> None:
        """Report each invalid axis at its own member, even when both are malformed."""
        mex = tmp_path / "filtered_feature_bc_matrix"
        _write_mex(mex, compressed=False, barcodes=("barcode-a", "barcode-a", "barcode-c"))
        _write_spatial(tmp_path, version="v2")
        features = mex / "features.tsv"
        valid = features.read_text()
        features.write_text(valid.replace("gene-id-a", ""))

        with pytest.raises(ReaderFormatError, match="nonempty gene_ids"):
            visium(tmp_path, dataset_id="sample", elements=("spots",))

        features.write_text(valid)
        with pytest.raises(ReaderFormatError, match=r"duplicate observation barcodes.*barcode-a"):
            visium(tmp_path, dataset_id="sample", elements=("spots",))

    @pytest.mark.parametrize(
        ("version", "barcodes"),
        [
            ("v1", ("barcode-a\ncontinued", "barcode-b", "barcode-c")),
            ("v1", ("barcode-a", "barcode-b\ncontinued", "barcode-c")),
            ("v2", ("barcode-a", "barcode-b\ncontinued", "barcode-c")),
        ],
        ids=["first-headerless", "later-headerless", "headered"],
    )
    def test_preserves_quoted_multiline_barcodes(
        self, tmp_path: Path, version: Literal["v1", "v2"], barcodes: tuple[str, str, str]
    ) -> None:
        write_spots(tmp_path, version=version, barcodes=barcodes)

        result = visium(tmp_path)

        table = result.tables["table"]
        assert table.obs_names.tolist() == list(barcodes)
        assert table.obs["spot_id"].tolist() == list(barcodes)
        assert result.shapes["spot_circles"].index.tolist() == list(barcodes)
        assert get_table_keys(table) == ("spot_circles", "region", "spot_id")
        assert isinstance(table.X, sparse.csr_array)
        np.testing.assert_array_equal(table.X.data, np.asarray([1, 5, 2, 3, 4, 6], dtype=np.float32))
        np.testing.assert_array_equal(table.obsm["spatial_pixels"], [[20, 10], [40, 30], [60, 50]])
        assert_table_roundtrip(result, tmp_path)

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

        path = _write_spatial(tmp_path, version="v2")
        header = path.read_text(encoding="utf-8").splitlines()[0]
        path.write_text(
            header + "\n007,1,0,2,10,20\nunused,1,3,3,70,80\nNA,1,2,0,50,60\n7,0,1,1,30,-0.0\n",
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
        assert table.obs["spot_id"].dtype == table.obs_names.dtype == pd.StringDtype(storage="pyarrow")
        assert not table.obs["spot_id"].isna().any()
        assert table.obs["in_tissue"].tolist() == [1, 0, 1]
        circles = result.shapes["spot_circles"]
        assert circles.index.tolist() == list(barcodes)
        assert get_table_keys(table) == ("spot_circles", "region", "spot_id")
        xy = table.obsm["spatial_pixels"]
        assert isinstance(xy, np.ndarray)
        np.testing.assert_array_equal(xy, [[60, 50], [-0.0, 30], [20, 10]])
        assert np.signbit(xy[1, 0])
        assert np.signbit(circles.geometry.x.iloc[1])
        assert_table_roundtrip(result, tmp_path)

        # A caller editing the link column must not change either source index.
        assert isinstance(table.obs, pd.DataFrame)
        table.obs.loc["7", "spot_id"] = "changed"
        assert table.obs_names.tolist() == circles.index.tolist() == list(barcodes)

    @pytest.mark.parametrize("barcode", ["barcode", "in_tissue", "pxl_col_in_fullres"])
    def test_preserves_literal_first_headerless_barcode(self, tmp_path: Path, barcode: str) -> None:
        write_spots(tmp_path, version="v1", barcodes=(barcode, "barcode-b", "barcode-c"))

        result = visium(tmp_path)

        assert result.tables["table"].obs["spot_id"].tolist() == [barcode, "barcode-b", "barcode-c"]
        assert result.shapes["spot_circles"].index.tolist() == [barcode, "barcode-b", "barcode-c"]

    def test_reports_invalid_six_field_positions(self, tmp_path: Path) -> None:
        positions = write_spots(tmp_path, version="v1")
        positions.write_text("barcode,tissue,row,col,image_row,image_col\n")

        with pytest.raises(ReaderFormatError, match="malformed CSV") as caught:
            visium(tmp_path)

        assert any("in_tissue" in note for note in caught.value.__notes__)

    def test_duplicate_raw_header_names_are_rejected_before_projection(self, tmp_path: Path) -> None:
        """Duplicate raw header names are rejected before projection."""
        path = write_spots(tmp_path)
        header, *rows = path.read_text().splitlines()
        path.write_text(header + ",array_row\n" + "\n".join(row + ",0" for row in rows) + "\n")

        with pytest.raises(ValueError, match="duplicate column"):
            visium(tmp_path)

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


class TestSourceIdentity:
    def test_legacy_h5_filename_prefix_supplies_dataset_id(self, tmp_path: Path) -> None:
        _write_h5(tmp_path / "legacy_filtered_feature_bc_matrix.h5", library_id=None)
        _write_spatial(tmp_path, version="v1")

        result = visium(tmp_path)

        assert json_object(result.attrs, "spatialdata_io", "dataset")["dataset_id"] == "legacy"
        assert set(result.shapes) == {"spot_circles"}
        assert result.tables["table"].obs["region"].tolist() == ["spot_circles"] * 3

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
        stored = SpatialData.read(tmp_path / "result.zarr")
        assert set(stored.shapes) == {"spot_circles"}
        dataset = json_object(stored.attrs, "spatialdata_io", "dataset")
        assert dataset["dataset_id"] == "V1_Mouse_Brain"
        assert dataset["library_id"] == "V1 Mouse:Brain"

    @pytest.mark.parametrize(
        "library_id",
        [b"/private/sample", rb"C:\private\sample", b"file:/private/sample", b"https://example.org/sample"],
    )
    def test_library_path_stays_private(self, tmp_path: Path, library_id: bytes) -> None:
        _write_h5(tmp_path / "filtered_feature_bc_matrix.h5", library_id=library_id)
        _write_spatial(tmp_path, version="v2")
        with pytest.raises(ValueError, match="dataset_id is required"):
            visium(tmp_path)

        result = visium(tmp_path, dataset_id="slide")
        assert "library_id" not in json_object(result.attrs, "spatialdata_io", "dataset")

    @pytest.mark.parametrize(
        ("software_version", "has_matrix_version", "expected_source"),
        [
            ("spaceranger-4.1.0-rc1+vendor", False, {"spaceranger_version": "4.1.0-rc1+vendor"}),
            ("spaceranger-", True, {"count_matrix": {"format_version": 2}}),
            ("spaceranger-   ", False, None),
            ("development-build", False, None),
            (None, True, {"count_matrix": {"format_version": 2}}),
            (None, False, None),
        ],
    )
    def test_producer_metadata_stays_in_scope(
        self,
        tmp_path: Path,
        software_version: str | None,
        expected_source: dict[str, JsonValue] | None,
        *,
        has_matrix_version: bool,
    ) -> None:
        write_spots(tmp_path)
        path = tmp_path / "filtered_feature_bc_matrix.h5"
        with h5py.File(path, "r+") as source:
            if software_version is None:
                del source.attrs["software_version"]
            else:
                source.attrs["software_version"] = software_version
            if not has_matrix_version:
                del source.attrs["version"]

        result = visium(tmp_path)

        source_metadata = {"chemistry_description": "Synthetic chemistry"}
        if software_version is not None:
            source_metadata["software_version"] = software_version
        assert result.tables["table"].uns["spatial"]["sample"]["metadata"] == source_metadata

        metadata = json_object(result.attrs, "spatialdata_io")
        assert "format_version" not in metadata
        dataset = json_object(metadata, "dataset")
        if expected_source is None:
            assert "source" not in dataset
        else:
            assert dataset["source"] == expected_source
