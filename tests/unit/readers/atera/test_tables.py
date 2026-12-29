"""Check native identities, axis projections, linked annotations and matrix metadata."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING
from zipfile import ZipFile

import numpy as np
import pytest
from scipy.sparse import csr_array

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import require_file
from spatialdata_io.readers.atera._cells import Cells
from spatialdata_io.readers.atera._counts import open_counts
from spatialdata_io.readers.atera._layout import CountSource, TableQuery
from spatialdata_io.readers.atera._tables import read_table
from tests.integration.readers.atera._fixtures import (
    BARCODES,
    CENTROIDS,
    COUNTS,
    FEATURE_IDS,
    FEATURE_NAMES,
    MATRIX_CELL_IDS,
    TYPE_CATEGORIES,
    rewrite_barcode_chunk,
    rewrite_member,
    write_matrices,
)

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Literal

    from anndata import AnnData

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile


@pytest.fixture
def archives(tmp_path: Path) -> tuple[ArtifactFile, ArtifactFile]:
    csr, csc = write_matrices(tmp_path, statistic_name="de_azimuth_type A_logfc")
    assert csc is not None
    return require_file(csr), require_file(csc)


def _read(
    csr: ArtifactFile,
    csc: ArtifactFile | None,
    *,
    feature_types: tuple[str, ...] | Literal["all"] | None,
    feature_ids: tuple[str, ...] | None,
) -> AnnData:
    query = TableQuery(None, feature_types=feature_types, feature_ids=feature_ids)
    with open_counts(CountSource(csr, csc if query.use_csc(None) else None, query)) as counts:
        table, _ = read_table(counts, Cells())
        return table


class TestReadTable:
    def test_authoritative_annotations_and_named_ids(self, archives: tuple[ArtifactFile, ArtifactFile]) -> None:
        csr, csc = archives
        with pytest.warns(UserWarning, match="de_azimuth_type A_logfc"):
            table = _read(csr, csc, feature_types="all", feature_ids=None)
        assert isinstance(table.X, csr_array)
        assert table.X.has_canonical_format
        assert table.X.dtype == np.dtype("int32")
        np.testing.assert_array_equal(table.X.toarray(), COUNTS)
        assert list(table.obs_names) == list(BARCODES)
        assert list(table.var_names) == list(FEATURE_IDS)
        assert table.obs_names.name is table.var_names.name is None
        assert table.obs["barcode"].tolist() == list(BARCODES)
        assert table.obs["cell_id"].tolist() == list(MATRIX_CELL_IDS)
        assert table.var["feature_id"].tolist() == list(FEATURE_IDS)
        assert table.var["feature_name"].tolist() == list(FEATURE_NAMES)
        assert table.var["feature_type"].cat.categories.tolist() == list(TYPE_CATEGORIES)
        assert table.var["feature_type"].cat.ordered
        assert table.obs["azimuth_broad"].cat.categories.tolist() == ["type B", "type A"]
        assert table.obs["azimuth_broad"].isna().tolist() == [False, True, False]
        assert table.uns["azimuth_broad_colors"] == ["#125678ff", "#fe762100"]
        assert table.obs["filtered"].tolist() == [False, True, False]
        assert table.var["de_azimuth_type_A_logfc"].tolist() == [1.5, -0.5, 2.5, 0.0]
        np.testing.assert_array_equal(table.obsm["spatial"], CENTROIDS)
        np.testing.assert_array_equal(table.obsm["X_pca"], [[1, 2], [3, 4], [5, 6]])
        np.testing.assert_array_equal(table.varm["loadings"], [[1], [2], [3], [4]])
        assert "spatialdata_attrs" not in table.uns

    @pytest.mark.parametrize("use_csc", [False, True])
    def test_projects_in_source_order(self, archives: tuple[ArtifactFile, ArtifactFile], *, use_csc: bool) -> None:
        selected = [0, 3]
        csr, csc = archives
        with pytest.warns(UserWarning, match="de_azimuth_type A_logfc"):
            table = _read(csr, csc if use_csc else None, feature_types=None, feature_ids=("UNASSIGNED_A", "ENSG_A"))
        assert isinstance(table.X, csr_array)
        assert table.X.has_canonical_format
        assert table.X.dtype == np.dtype("int32")
        np.testing.assert_array_equal(table.X.toarray(), np.asarray(COUNTS)[:, selected])
        assert list(table.var_names) == [FEATURE_IDS[index] for index in selected]
        np.testing.assert_array_equal(table.varm["loadings"], [[index + 1] for index in selected])

        np.testing.assert_array_equal(table.obsm["spatial"], np.asarray(CENTROIDS), strict=True)
        spatial = table.uns["spatialdata_io_positions"]["coordinates"]["spatial"]
        assert spatial["axes"] == ["x", "y"]
        assert spatial["units"] == "micrometer"
        assert spatial["frame"] == "global"
        evidence = spatial["calibration"]["global"]
        assert "centroid_column" in evidence
        assert "centroid_row" in evidence

    @pytest.mark.parametrize(("rows", "features"), [((2, 0, 1), (0, 1, 2, 3)), ((0, 1, 2), (3, 0, 2, 1))])
    def test_rejects_reordered_csc_axes(self, tmp_path: Path, rows: tuple[int, ...], features: tuple[int, ...]) -> None:
        csr, csc = write_matrices(
            tmp_path, csc_row_order=rows, csc_feature_order=features, include_optional_annotations=False
        )
        assert csc is not None
        with pytest.raises(ReaderFormatError, match=r"barcode|feature_id") as caught:
            _read(
                require_file(csr),
                require_file(csc),
                feature_types=None,
                feature_ids=("ENSG_B",),
            )
        assert any(str(csc) in note for note in caught.value.__notes__)

    def test_mismatched_csc_ids_with_identical_barcodes(self, tmp_path: Path) -> None:
        csr, csc = write_matrices(tmp_path, include_optional_annotations=False, csc_cell_ids=MATRIX_CELL_IDS[::-1])
        assert csc is not None
        with pytest.raises(ReaderFormatError, match="cell_id"):
            _read(
                require_file(csr),
                require_file(csc),
                feature_types=None,
                feature_ids=("ENSG_B",),
            )

    def test_descriptor_projection(self, tmp_path: Path) -> None:
        csr, _ = write_matrices(tmp_path, include_csc=False, include_optional_annotations=False)
        with ZipFile(csr) as source:
            attrs = json.loads(source.read(".zattrs"))
        params = {"resolution": 0.5, "path": "/private/input"}
        attrs["clusterings"] = [
            {
                "name": "clusters",
                "hyperparameters": json.dumps(params),
                "command": "ignored",
                "diffexp": {"method": "Wilcoxon", "private": "ignored"},
            }
        ]
        rewrite_member(csr, ".zattrs", json.dumps(attrs))
        table = _read(require_file(csr), None, feature_types=None, feature_ids=None)
        assert json.loads(table.uns["atera"]["clusterings"]) == [
            {"name": "clusters", "hyperparameters": json.dumps({"resolution": 0.5}), "diffexp": {"method": "Wilcoxon"}}
        ]
        attrs["clusterings"][0]["hyperparameters"] = '{"resolution":true}'
        rewrite_member(csr, ".zattrs", json.dumps(attrs))
        with pytest.raises(ReaderFormatError, match="numeric clustering resolution"):
            _read(require_file(csr), None, feature_types=None, feature_ids=None)

    def test_rejects_display_name_as_feature_id(self, archives: tuple[ArtifactFile, ArtifactFile]) -> None:
        csr, csc = archives
        with pytest.raises(ValueError, match=r"Unknown Atera feature_ids.*Control"):
            _read(csr, csc, feature_types=None, feature_ids=("Control",))

    @pytest.mark.parametrize("chunk_size", [2, 4])
    def test_reads_native_ragged_utf8_tail_in_both_archives(self, tmp_path: Path, chunk_size: int) -> None:
        csr, csc = write_matrices(tmp_path, include_optional_annotations=False)
        assert csc is not None
        edge = (len(BARCODES) - 1) // chunk_size
        for path in (csr, csc):
            rewrite_barcode_chunk(path, short_chunk=edge, values=BARCODES[edge * chunk_size :], chunk_size=chunk_size)
        table = _read(
            require_file(csr),
            require_file(csc),
            feature_types=None,
            feature_ids=("ENSG_A",),
        )
        assert table.obs_names.tolist() == list(BARCODES)
        assert isinstance(table.X, csr_array)
        np.testing.assert_array_equal(table.X.toarray(), [[11], [0], [17]])

    @pytest.mark.parametrize(("chunk", "entries"), [(0, ("cell-03",)), (1, ("cell-01", "other", "extra"))])
    def test_rejects_invalid_utf8_chunk_lengths(self, tmp_path: Path, chunk: int, entries: tuple[str, ...]) -> None:
        csr, _ = write_matrices(tmp_path, include_csc=False, include_optional_annotations=False)
        rewrite_barcode_chunk(csr, short_chunk=chunk, values=entries)
        with pytest.raises(ReaderFormatError, match="obs/barcode"):
            _read(require_file(csr), None, feature_types="all", feature_ids=None)

    @pytest.mark.parametrize("version", [False, {"major": False, "minor": True}, {"major": -3, "minor": 4}])
    def test_rejects_malformed_matrix_version(self, tmp_path: Path, version: object) -> None:
        csr, _ = write_matrices(tmp_path, include_csc=False)
        with ZipFile(csr) as archive:
            original = json.loads(archive.read(".zattrs"))
        rewrite_member(csr, ".zattrs", json.dumps(original | {"version": version}))
        with pytest.raises(ReaderFormatError, match=r"(?:matrix version mapping|nonnegative integer major and minor)"):
            _read(require_file(csr), None, feature_types="all", feature_ids=None)

    def test_unfamiliar_matrix_major(self, tmp_path: Path) -> None:
        csr, _ = write_matrices(tmp_path, include_csc=False, major_minor=(1, 0))
        with pytest.warns(UserWarning, match="cell_feature_matrix.zarr.zip.*1.0"):
            table = _read(require_file(csr), None, feature_types="all", feature_ids=None)
        assert isinstance(table.X, csr_array)
        np.testing.assert_array_equal(table.X.toarray(), COUNTS)

    def test_reads_structurally_compatible_matrix(self, tmp_path: Path) -> None:
        csr, _ = write_matrices(tmp_path, include_csc=False, major_minor=(0, 114), include_optional_annotations=False)
        table = _read(require_file(csr), None, feature_types="all", feature_ids=None)
        assert isinstance(table.X, csr_array)
        np.testing.assert_array_equal(table.X.toarray(), COUNTS)

    @pytest.mark.parametrize(("member", "match"), [(".zattrs", "matrix encoding"), ("X/.zattrs", "X encoding")])
    @pytest.mark.parametrize("version", [(0, 1), (0, 72)])
    def test_rejects_incompatible_matrix_encoding_with_its_version(
        self, tmp_path: Path, version: tuple[int, int], member: str, match: str
    ) -> None:
        csr, _ = write_matrices(tmp_path, include_csc=False, major_minor=version, include_optional_annotations=False)
        with ZipFile(csr) as archive:
            original = json.loads(archive.read(member))
        rewrite_member(csr, member, json.dumps(original | {"encoding-version": "7.0.0"}))
        with pytest.raises(ReaderFormatError, match=match) as exc:
            _read(require_file(csr), None, feature_types="all", feature_ids=None)
        assert sum(str(csr) in note and f"{version[0]}.{version[1]}" in note for note in exc.value.__notes__) == 1

    @pytest.mark.parametrize(
        ("member", "attrs", "message"),
        [
            ("obs/.zattrs", {"_index": "cell_id"}, "index"),
            ("obs/.zattrs", {"column-order": False}, "column-order"),
            ("obs/.zattrs", {"column-order": ["barcode", "barcode"]}, "missing or repeated"),
            ("obs/barcode/.zattrs", {"encoding-type": "vlen-unknown"}, "annotation obs/barcode"),
            ("var/feature_type/.zattrs", {"ordered": 1}, "categorical encoding"),
            ("var/feature_type/codes/.zattrs", {"encoding-version": "0.0.0"}, "categorical encoding"),
            ("var/feature_type/categories/.zattrs", {"encoding-type": "scalar"}, "categorical encoding"),
            ("obs/azimuth_broad/color/.zattrs", {"encoding-type": "scalar"}, "color array"),
            ("obsm/.zattrs", {"encoding-version": "7.0.0"}, "obsm encoding"),
            ("obsm/X_pca/.zattrs", {"encoding-type": "scalar"}, "invalid embedding"),
        ],
    )
    def test_rejects_malformed_annotations(
        self, tmp_path: Path, member: str, attrs: dict[str, object], message: str
    ) -> None:
        csr, _ = write_matrices(tmp_path, include_csc=False)
        with ZipFile(csr) as archive:
            original = json.loads(archive.read(member))
        rewrite_member(csr, member, json.dumps(original | attrs))
        with pytest.raises(ReaderFormatError, match=message):
            _read(require_file(csr), None, feature_types="all", feature_ids=None)

    def test_reads_without_optional_centroid_annotations(self, tmp_path: Path) -> None:
        csr, _ = write_matrices(tmp_path, include_csc=False, include_optional_annotations=False)
        path = "obs/.zattrs"
        with ZipFile(csr) as archive:
            data = json.loads(archive.read(path))
        rewrite_member(csr, path, json.dumps(data | {"column-order": ["barcode", "cell_id"]}))
        table = _read(require_file(csr), None, feature_types="all", feature_ids=None)
        assert "spatial" not in table.obsm
        assert "spatialdata_io_positions" not in table.uns

    def test_rejects_partial_centroid_annotations(self, tmp_path: Path) -> None:
        csr, _ = write_matrices(tmp_path, include_csc=False, include_optional_annotations=False)
        path = "obs/.zattrs"
        with ZipFile(csr) as archive:
            data = json.loads(archive.read(path))
        rewrite_member(csr, path, json.dumps(data | {"column-order": ["barcode", "cell_id", "centroid_column"]}))
        with pytest.raises(ReaderFormatError, match="invalid obs centroids"):
            _read(require_file(csr), None, feature_types="all", feature_ids=None)
