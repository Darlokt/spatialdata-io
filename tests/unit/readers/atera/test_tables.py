from __future__ import annotations

import json
from typing import TYPE_CHECKING
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_array

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import require_file
from spatialdata_io.readers.atera._tables import finalize_table, read_table
from tests.integration.readers.atera.matrix_fixture import (
    BARCODES,
    CELL_IDS,
    CENTROIDS,
    COUNTS,
    FEATURE_IDS,
    FEATURE_NAMES,
    TYPE_CATEGORIES,
    rewrite_barcode_chunk,
    rewrite_member,
    write_matrices,
)

if TYPE_CHECKING:
    from pathlib import Path

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_CONTEXT = ReaderErrorContext("atera", "matrix fixture", "1.2")


@pytest.fixture
def archives(tmp_path: Path) -> tuple[ArtifactFile, ArtifactFile]:
    csr, csc = write_matrices(tmp_path)
    assert csc is not None
    return require_file(csr, context=_CONTEXT), require_file(csc, context=_CONTEXT)


class TestReadTable:
    def test_authoritative_annotations_and_named_ids(self, archives: tuple[ArtifactFile, ArtifactFile]) -> None:
        csr, csc = archives
        with pytest.warns(UserWarning, match="de_azimuth_type A_logfc"):
            table = read_table(csr, csc, feature_types="all", feature_ids=None)
        assert isinstance(table.X, csr_array)
        assert table.X.has_canonical_format
        assert table.X.dtype == np.dtype("int32")
        np.testing.assert_array_equal(table.X.toarray(), COUNTS)
        assert list(table.obs_names) == list(BARCODES)
        assert list(table.var_names) == list(FEATURE_IDS)
        assert table.obs_names.name is table.var_names.name is None
        assert table.obs["barcode"].tolist() == list(BARCODES)
        assert table.obs["cell_id"].tolist() == list(CELL_IDS)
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
    @pytest.mark.parametrize(
        ("feature_types", "feature_ids", "selected"),
        [
            (None, None, [0, 2]),
            (("Unassigned Codeword", "Negative Control Probe"), None, [1, 3]),
            (None, ("UNASSIGNED_A", "ENSG_A"), [0, 3]),
        ],
    )
    def test_projects_in_source_order(
        self,
        archives: tuple[ArtifactFile, ArtifactFile],
        *,
        use_csc: bool,
        feature_types: tuple[str, ...] | None,
        feature_ids: tuple[str, ...] | None,
        selected: list[int],
    ) -> None:
        csr, csc = archives
        with pytest.warns(UserWarning, match="de_azimuth_type A_logfc"):
            table = read_table(csr, csc if use_csc else None, feature_types=feature_types, feature_ids=feature_ids)
        assert isinstance(table.X, csr_array)
        assert table.X.has_canonical_format
        assert table.X.dtype == np.dtype("int32")
        np.testing.assert_array_equal(table.X.toarray(), np.asarray(COUNTS)[:, selected])
        assert list(table.var_names) == [FEATURE_IDS[index] for index in selected]
        np.testing.assert_array_equal(table.obsm["spatial"], CENTROIDS)
        np.testing.assert_array_equal(table.varm["loadings"], [[index + 1] for index in selected])

    @pytest.mark.parametrize(("rows", "features"), [((2, 0, 1), (0, 1, 2, 3)), ((0, 1, 2), (3, 0, 2, 1))])
    def test_rejects_reordered_csc_axes(self, tmp_path: Path, rows: tuple[int, ...], features: tuple[int, ...]) -> None:
        csr, csc = write_matrices(
            tmp_path, csc_row_order=rows, csc_feature_order=features, include_optional_annotations=False
        )
        assert csc is not None
        with pytest.raises(ReaderFormatError, match=r"csc_cell_feature_matrix.*(?:barcode|feature_id)"):
            read_table(
                require_file(csr, context=_CONTEXT),
                require_file(csc, context=_CONTEXT),
                feature_types=None,
                feature_ids=("ENSG_B",),
            )

    def test_rejects_unknown_feature_id(self, archives: tuple[ArtifactFile, ArtifactFile]) -> None:
        csr, csc = archives
        with pytest.warns(UserWarning, match="de_azimuth_type A_logfc"), pytest.raises(ValueError, match="unknown"):
            read_table(csr, csc, feature_types=None, feature_ids=("unknown",))

    @pytest.mark.parametrize("chunk_size", [2, 4])
    def test_reads_native_ragged_utf8_tail_in_both_archives(self, tmp_path: Path, chunk_size: int) -> None:
        csr, csc = write_matrices(tmp_path, include_optional_annotations=False)
        assert csc is not None
        edge = (len(BARCODES) - 1) // chunk_size
        for path in (csr, csc):
            rewrite_barcode_chunk(path, short_chunk=edge, values=BARCODES[edge * chunk_size :], chunk_size=chunk_size)
        table = read_table(
            require_file(csr, context=_CONTEXT),
            require_file(csc, context=_CONTEXT),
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
            read_table(require_file(csr, context=_CONTEXT), None, feature_types="all", feature_ids=None)

    @pytest.mark.parametrize("version", [False, {"major": False, "minor": True}, {"major": -3, "minor": 4}])
    def test_rejects_malformed_matrix_version(self, tmp_path: Path, version: object) -> None:
        csr, _ = write_matrices(tmp_path, include_csc=False)
        with ZipFile(csr) as archive:
            original = json.loads(archive.read(".zattrs"))
        rewrite_member(csr, ".zattrs", json.dumps(original | {"version": version}))
        with pytest.raises(ReaderFormatError, match=r"(?:matrix version mapping|nonnegative integer major and minor)"):
            read_table(require_file(csr, context=_CONTEXT), None, feature_types="all", feature_ids=None)

    @pytest.mark.parametrize("version", [(0, 3), (9, 4), (114, 0)])
    def test_reads_structurally_compatible_matrix(self, tmp_path: Path, version: tuple[int, int]) -> None:
        csr, _ = write_matrices(tmp_path, include_csc=False, major_minor=version, include_optional_annotations=False)
        table = read_table(require_file(csr, context=_CONTEXT), None, feature_types="all", feature_ids=None)
        assert isinstance(table.X, csr_array)
        np.testing.assert_array_equal(table.X.toarray(), COUNTS)

    @pytest.mark.parametrize(("member", "match"), [(".zattrs", "matrix encoding"), ("X/.zattrs", "X encoding")])
    @pytest.mark.parametrize("version", [(0, 1), (105, 72)])
    def test_rejects_incompatible_matrix_encoding_with_its_version(
        self, tmp_path: Path, version: tuple[int, int], member: str, match: str
    ) -> None:
        csr, _ = write_matrices(tmp_path, include_csc=False, major_minor=version, include_optional_annotations=False)
        with ZipFile(csr) as archive:
            original = json.loads(archive.read(member))
        rewrite_member(csr, member, json.dumps(original | {"encoding-version": "7.0.0"}))
        with pytest.raises(ReaderFormatError, match=match) as exc:
            read_table(require_file(csr, context=_CONTEXT), None, feature_types="all", feature_ids=None)
        context = [str(exc.value), *exc.value.__notes__]
        assert any(f"detected version '{version[0]}.{version[1]}'" in note for note in context)

    @pytest.mark.filterwarnings("ignore:.*var annotations has column names:UserWarning")
    @pytest.mark.parametrize(
        ("member", "attrs", "message"),
        [
            ("obs/.zattrs", {"_index": "cell_id"}, "index"),
            ("obs/.zattrs", {"column-order": False}, "column-order"),
            ("obs/.zattrs", {"column-order": ["barcode", "barcode"]}, "missing or repeated"),
            ("obs/barcode/.zattrs", {"encoding-type": "vlen-unknown"}, "annotation obs/barcode"),
            ("var/feature_type/.zattrs", {"ordered": 1}, "categorical encoding"),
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
            read_table(require_file(csr, context=_CONTEXT), None, feature_types="all", feature_ids=None)

    def test_reads_without_optional_centroid_annotations(self, tmp_path: Path) -> None:
        csr, _ = write_matrices(tmp_path, include_csc=False, include_optional_annotations=False)
        path = "obs/.zattrs"
        with ZipFile(csr) as archive:
            data = json.loads(archive.read(path))
        rewrite_member(csr, path, json.dumps(data | {"column-order": ["barcode", "cell_id"]}))
        table = read_table(require_file(csr, context=_CONTEXT), None, feature_types="all", feature_ids=None)
        assert "spatial" not in table.obsm
        assert "spatialdata_io_positions" not in table.uns

    def test_rejects_partial_centroid_annotations(self, tmp_path: Path) -> None:
        csr, _ = write_matrices(tmp_path, include_csc=False, include_optional_annotations=False)
        path = "obs/.zattrs"
        with ZipFile(csr) as archive:
            data = json.loads(archive.read(path))
        rewrite_member(csr, path, json.dumps(data | {"column-order": ["barcode", "cell_id", "centroid_column"]}))
        with pytest.raises(ReaderFormatError, match="invalid obs centroids"):
            read_table(require_file(csr, context=_CONTEXT), None, feature_types="all", feature_ids=None)


class TestFinalizeTable:
    def test_mask_instances_follow_cells_store_order(self, archives: tuple[ArtifactFile, ArtifactFile]) -> None:
        csr, csc = archives
        with pytest.warns(UserWarning, match="de_azimuth_type A_logfc"):
            table = read_table(csr, csc, feature_types=None, feature_ids=None)
        cell_ids = pd.Index([CELL_IDS[1], CELL_IDS[2], CELL_IDS[0]], dtype=np.int64)
        result = finalize_table(table, target="cell_labels", cell_ids=cell_ids, boundary_ids=None)
        assert result is table
        assert result.obs["label_id"].dtype == np.dtype("uint32")
        assert result.obs["label_id"].tolist() == [3, 1, 2]
        assert result.obs["region"].tolist() == ["cell_labels"] * 3
        assert result.uns["spatialdata_attrs"]["instance_key"] == "label_id"

    def test_boundary_drop_filters_all_row_slots_in_source_order(
        self, archives: tuple[ArtifactFile, ArtifactFile]
    ) -> None:
        csr, csc = archives
        with pytest.warns(UserWarning, match="de_azimuth_type A_logfc"):
            table = read_table(csr, csc, feature_types=None, feature_ids=None)
        result = finalize_table(
            table,
            target="cell_boundaries",
            cell_ids=pd.Index(CELL_IDS, dtype=np.int64),
            boundary_ids=pd.Index([CELL_IDS[2], CELL_IDS[0]], dtype=np.int64),
        )
        assert result.obs["cell_id"].tolist() == [CELL_IDS[0], CELL_IDS[2]]
        assert result.obs_names.tolist() == [BARCODES[0], BARCODES[2]]
        assert result.obs["region"].tolist() == ["cell_boundaries", "cell_boundaries"]
        assert result.uns["spatialdata_attrs"]["instance_key"] == "cell_id"
        assert isinstance(result.X, csr_array)
        np.testing.assert_array_equal(result.X.toarray(), [[11, 0], [17, 19]])
        np.testing.assert_array_equal(result.obsm["spatial"], [CENTROIDS[0], CENTROIDS[2]])
        np.testing.assert_array_equal(result.obsm["X_pca"], [[1, 2], [5, 6]])

    def test_unlinked_table(self, archives: tuple[ArtifactFile, ArtifactFile]) -> None:
        csr, csc = archives
        with pytest.warns(UserWarning, match="de_azimuth_type A_logfc"):
            table = read_table(csr, csc, feature_types=None, feature_ids=None)
        result = finalize_table(table, target=None, cell_ids=None, boundary_ids=None)
        assert result is table
        assert "spatialdata_attrs" not in result.uns
        assert "region" not in result.obs
        assert "label_id" not in result.obs

    def test_rejects_mismatched_independent_cells(self, archives: tuple[ArtifactFile, ArtifactFile]) -> None:
        csr, csc = archives
        with pytest.warns(UserWarning, match="de_azimuth_type A_logfc"):
            table = read_table(csr, csc, feature_types=None, feature_ids=None)
        with pytest.raises(ReaderFormatError, match="cell_id"):
            finalize_table(
                table, target="cell_labels", cell_ids=pd.Index([CELL_IDS[0], CELL_IDS[1], 1234]), boundary_ids=None
            )

    def test_links_full_boundary_population(self, archives: tuple[ArtifactFile, ArtifactFile]) -> None:
        csr, csc = archives
        with pytest.warns(UserWarning, match="de_azimuth_type A_logfc"):
            table = read_table(csr, csc, feature_types=None, feature_ids=None)
        ids = pd.Index(CELL_IDS, dtype=np.int64)
        result = finalize_table(table, target="cell_boundaries", cell_ids=ids, boundary_ids=ids[::-1])
        assert result is table
        assert result.uns["spatialdata_attrs"]["instance_key"] == "cell_id"
        assert result.obs_names.tolist() == list(BARCODES)

    def test_rejects_empty_boundary_target(self, archives: tuple[ArtifactFile, ArtifactFile]) -> None:
        csr, csc = archives
        with pytest.warns(UserWarning, match="de_azimuth_type A_logfc"):
            table = read_table(csr, csc, feature_types=None, feature_ids=None)
        with pytest.raises(ReaderFormatError, match="empty cell_boundaries"):
            finalize_table(
                table, target="cell_boundaries", cell_ids=pd.Index(CELL_IDS), boundary_ids=pd.Index([], dtype=np.int64)
            )
