"""Tests for deterministic Visium layout discovery."""

from __future__ import annotations

from typing import TYPE_CHECKING

import h5py
import pytest

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.visium._layout import H5Counts, MtxCounts, VisiumLayout, _position_format, discover_layout
from spatialdata_io.readers.visium._metadata import CountMetadata

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


_CONTEXT = ReaderErrorContext("visium", "tissue positions")


def _write_h5(path: Path, **attributes: bytes) -> None:
    """Write an HDF5 file holding only root identity attributes."""
    with h5py.File(path, "w") as source:
        source.attrs.update(attributes)


def _write_required_spatial(root: Path, *, current: bool = True) -> None:
    spatial = root / "spatial"
    spatial.mkdir()
    name = "tissue_positions.csv" if current else "tissue_positions_list.csv"
    header = "barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres\n" if current else ""
    (spatial / name).write_text(f"{header}a,1,0,0,1,2\n", encoding="utf-8")
    (spatial / "scalefactors_json.json").write_text("{}", encoding="utf-8")


def _discover(root: Path, **overrides: str | Path | None) -> VisiumLayout:
    return discover_layout(
        root,
        counts_source=overrides.get("counts_source"),
        fullres_image_file=overrides.get("fullres_image_file"),
        positions_file=overrides.get("positions_file"),
        scale_factors_file=overrides.get("scale_factors_file"),
    )


def _write_mex(path: Path, *, prefix: str = "", compressed: bool = True) -> None:
    path.mkdir()
    gzip_suffix = ".gz" if compressed else ""
    for name in ("matrix.mtx", "barcodes.tsv", "features.tsv"):
        (path / f"{prefix}{name}{gzip_suffix}").touch()


class TestDiscoverLayout:
    """Exercise count, position, image, and override discovery as one transaction."""

    def test_invalid_position_encoding_has_artifact_context(self, tmp_path: Path) -> None:
        """Invalid position encoding has artifact context."""
        _write_required_spatial(tmp_path)
        _write_h5(tmp_path / "filtered_feature_bc_matrix.h5")
        (tmp_path / "spatial" / "tissue_positions.csv").write_bytes(b"\xff,1,0,0,1,2\n")

        with pytest.raises(ReaderFormatError, match=r"visium.*tissue positions.*invalid UTF-8") as caught:
            _discover(tmp_path)

        assert isinstance(caught.value.__cause__, UnicodeDecodeError)

    def test_standard_h5_precedes_standard_mex_and_finds_optional_images(self, tmp_path: Path) -> None:
        _write_required_spatial(tmp_path)
        h5 = tmp_path / "filtered_feature_bc_matrix.h5"
        _write_h5(h5)
        _write_mex(tmp_path / "filtered_feature_bc_matrix")
        for name in ("tissue_hires_image.png", "tissue_lowres_image.png"):
            (tmp_path / "spatial" / name).touch()

        layout = _discover(tmp_path)

        assert isinstance(layout.counts, H5Counts)
        assert layout.counts.path == h5
        assert layout.counts.filename_prefix is None
        assert layout.position_format == "headered"
        assert layout.hires_image == tmp_path / "spatial" / "tissue_hires_image.png"
        assert layout.lowres_image == tmp_path / "spatial" / "tissue_lowres_image.png"

    @pytest.mark.parametrize("compressed", [False, True])
    def test_standard_mex_records_storage_variant(self, tmp_path: Path, *, compressed: bool) -> None:
        _write_required_spatial(tmp_path)
        _write_mex(tmp_path / "filtered_feature_bc_matrix", prefix="sample_", compressed=compressed)

        counts = _discover(tmp_path).counts

        assert isinstance(counts, MtxCounts)
        assert counts.files.matrix.file.name == "sample_matrix.mtx" + (".gz" if compressed else "")
        assert all(
            member.compressed is compressed
            for member in (counts.files.matrix, counts.files.barcodes, counts.files.features)
        )
        assert counts.filename_prefix is None

    @pytest.mark.parametrize("prefix", ["", "sample_"])
    @pytest.mark.parametrize("compressed", [False, True])
    def test_rejects_matching_legacy_gene_selector(self, tmp_path: Path, prefix: str, *, compressed: bool) -> None:
        _write_required_spatial(tmp_path)
        mex = tmp_path / "filtered_feature_bc_matrix"
        _write_mex(mex, prefix=prefix, compressed=compressed)
        conflict = mex / f"{prefix}genes.tsv"
        conflict.touch()

        with pytest.raises(ReaderFormatError, match=r"genes\.tsv") as caught:
            _discover(tmp_path)

        assert caught.value.context.reader == "visium"
        assert caught.value.context.artifact == "count matrix"
        assert str(conflict) in str(caught.value)
        assert "features.tsv" in str(caught.value)

    @pytest.mark.parametrize("prefix", ["", "sample_"])
    @pytest.mark.parametrize("compressed", [False, True])
    @pytest.mark.parametrize("extra", ["unrelated", "gzip", "directory"])
    def test_ignores_artifacts_that_do_not_select_legacy_genes(
        self, tmp_path: Path, prefix: str, extra: str, *, compressed: bool
    ) -> None:
        _write_required_spatial(tmp_path)
        mex = tmp_path / "filtered_feature_bc_matrix"
        _write_mex(mex, prefix=prefix, compressed=compressed)
        if extra == "directory":
            (mex / f"{prefix}genes.tsv").mkdir()
        else:
            name = "other_genes.tsv" if extra == "unrelated" else f"{prefix}genes.tsv.gz"
            (mex / name).touch()

        counts = _discover(tmp_path).counts

        assert isinstance(counts, MtxCounts)
        assert counts.files.matrix.file.name == f"{prefix}matrix.mtx" + (".gz" if compressed else "")
        assert counts.files.matrix.compressed is compressed

    @pytest.mark.parametrize("kind", ["h5", "mex"])
    def test_legacy_prefixed_count_source_infers_dataset_prefix(self, tmp_path: Path, kind: str) -> None:
        _write_required_spatial(tmp_path, current=False)
        if kind == "h5":
            _write_h5(tmp_path / "library_filtered_feature_bc_matrix.h5")
        else:
            mex = tmp_path / "library_filtered_feature_bc_matrix"
            _write_mex(mex, prefix="member_")
            (mex / "member_features.tsv.gz").rename(mex / "member_features.tsv")

        counts = _discover(tmp_path).counts

        assert counts.filename_prefix == "library"
        assert _discover(tmp_path).position_format == "headerless"

    def test_relative_overrides_resolve_under_root(self, tmp_path: Path) -> None:
        _write_required_spatial(tmp_path)
        _write_h5(tmp_path / "raw_feature_bc_matrix.h5")
        (tmp_path / "positions.csv").write_text(
            "barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres\na,1,0,0,1,2\n",
            encoding="utf-8",
        )
        (tmp_path / "scales.json").touch()
        (tmp_path / "full.tif").touch()

        layout = _discover(
            tmp_path,
            counts_source="raw_feature_bc_matrix.h5",
            positions_file="positions.csv",
            scale_factors_file="scales.json",
            fullres_image_file="full.tif",
        )

        assert layout.counts.path == tmp_path / "raw_feature_bc_matrix.h5"
        assert layout.positions == tmp_path / "positions.csv"
        assert layout.scale_factors == tmp_path / "scales.json"
        assert layout.fullres_image == tmp_path / "full.tif"

    def test_current_positions_take_precedence_over_legacy_file(self, tmp_path: Path) -> None:
        _write_required_spatial(tmp_path)
        _write_h5(tmp_path / "filtered_feature_bc_matrix.h5")
        (tmp_path / "spatial" / "tissue_positions_list.csv").write_text("a,1,0,0,1,2\n", encoding="utf-8")

        layout = _discover(tmp_path)

        assert layout.positions.name == "tissue_positions.csv"
        assert layout.position_format == "headered"

    def test_detects_header_in_legacy_position_filename(self, tmp_path: Path) -> None:
        _write_required_spatial(tmp_path, current=False)
        _write_h5(tmp_path / "filtered_feature_bc_matrix.h5")
        path = tmp_path / "spatial" / "tissue_positions_list.csv"
        path.write_text(
            "barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres\na,1,0,0,1,2\n",
            encoding="utf-8",
        )

        layout = _discover(tmp_path)

        assert layout.positions == path
        assert layout.position_format == "headered"

    def test_rejects_ambiguous_legacy_count_sources(self, tmp_path: Path) -> None:
        _write_required_spatial(tmp_path)
        _write_h5(tmp_path / "sample_filtered_feature_bc_matrix.h5")
        _write_mex(tmp_path / "sample_filtered_feature_bc_matrix")

        with pytest.raises(ReaderFormatError, match=r"both .* and"):
            _discover(tmp_path)

    def test_rejects_multiple_complete_mex_triplets(self, tmp_path: Path) -> None:
        _write_required_spatial(tmp_path)
        mex = tmp_path / "filtered_feature_bc_matrix"
        _write_mex(mex, prefix="a_")
        for name in ("matrix.mtx", "barcodes.tsv.gz", "features.tsv"):
            (mex / f"b_{name}").touch()

        with pytest.raises(ReaderFormatError, match="multiple MEX triplets"):
            _discover(tmp_path)

    def test_rejects_incomplete_mex_triplet(self, tmp_path: Path) -> None:
        _write_required_spatial(tmp_path)
        mex = tmp_path / "filtered_feature_bc_matrix"
        mex.mkdir()
        (mex / "matrix.mtx.gz").touch()

        with pytest.raises(ReaderFormatError, match="no complete MEX triplet"):
            _discover(tmp_path)

    def test_rejects_mixed_prefix_mex_triplet(self, tmp_path: Path) -> None:
        _write_required_spatial(tmp_path)
        mex = tmp_path / "filtered_feature_bc_matrix"
        mex.mkdir()
        (mex / "matrix.mtx").touch()
        (mex / "other_barcodes.tsv.gz").touch()
        (mex / "features.tsv.gz").touch()

        with pytest.raises(ReaderFormatError, match="no complete MEX triplet"):
            _discover(tmp_path)

    def test_missing_standard_counts_preserves_precise_path_error(self, tmp_path: Path) -> None:
        _write_required_spatial(tmp_path)

        with pytest.raises(FileNotFoundError) as error:
            _discover(tmp_path)

        assert error.value.filename == str(tmp_path / "filtered_feature_bc_matrix.h5")

    def test_reads_hdf5_identity_before_naming_later_errors_with_its_version(self, tmp_path: Path) -> None:
        _write_required_spatial(tmp_path)
        _write_h5(
            tmp_path / "filtered_feature_bc_matrix.h5",
            library_ids=b"library",
            chemistry_description=b"Spatial 3' v1",
            software_version=b"spaceranger-2.1.0",
        )

        layout = _discover(tmp_path)

        assert isinstance(layout.counts, H5Counts)
        assert layout.counts.metadata == CountMetadata("library", "Spatial 3' v1", "spaceranger-2.1.0")
        assert layout.spaceranger_version == "2.1.0"

        (tmp_path / "spatial" / "tissue_positions.csv").write_text("a,1,0,0,1\n", encoding="utf-8")
        with pytest.raises(ReaderFormatError, match="six positional") as caught:
            _discover(tmp_path)
        assert caught.value.context == ReaderErrorContext("visium", "tissue positions", "2.1.0")

    @pytest.mark.parametrize("compressed", [False, True])
    def test_explicit_mex_directory_has_no_version_or_prefix(self, tmp_path: Path, *, compressed: bool) -> None:
        _write_required_spatial(tmp_path)
        _write_mex(tmp_path / "selected", compressed=compressed)

        layout = _discover(tmp_path, counts_source="selected")

        assert isinstance(layout.counts, MtxCounts)
        assert layout.counts.files.matrix.file == tmp_path / "selected" / (
            "matrix.mtx.gz" if compressed else "matrix.mtx"
        )
        assert layout.counts.filename_prefix is None
        assert layout.spaceranger_version is None

    @pytest.mark.parametrize("name", ["counts.H5", "counts.hdf5"])
    def test_explicit_hdf5_is_selected_by_suffix(self, tmp_path: Path, name: str) -> None:
        _write_required_spatial(tmp_path)
        _write_h5(tmp_path / name)

        layout = _discover(tmp_path, counts_source=name)

        assert layout.counts == H5Counts(ArtifactFile(tmp_path / name), None, CountMetadata(None, None, None))


class TestPositionFormat:
    """Classify logical CSV records while owning and closing the source."""

    @pytest.mark.parametrize("bom", ["", "\ufeff"])
    def test_reads_complete_multiline_first_record(self, tmp_path: Path, bom: str, mocker: MockerFixture) -> None:
        path = tmp_path / "positions.csv"
        path.write_text(f'{bom}"barcode\ncontinued",1,0,0,1,2\n', encoding="utf-8")
        opened = mocker.spy(type(path), "open")

        result = _position_format(ArtifactFile(path), context=_CONTEXT)

        assert result == "headerless"
        assert opened.spy_return.closed

    @pytest.mark.parametrize(
        "content",
        [b"", b'"unterminated,1,0,0,1,2\n', b'"barcode"bad,1,0,0,1,2\n', b"\xff,1,0,0,1,2\n"],
        ids=["empty", "unclosed-quote", "trailing-quote-data", "encoding"],
    )
    def test_rejects_bad_first_record_and_closes_source(
        self, tmp_path: Path, content: bytes, mocker: MockerFixture
    ) -> None:
        path = tmp_path / "positions.csv"
        path.write_bytes(content)
        opened = mocker.spy(type(path), "open")

        with pytest.raises(ReaderFormatError) as caught:
            _position_format(ArtifactFile(path), context=_CONTEXT)

        assert caught.value.path == path
        assert caught.value.context.reader == "visium"
        assert caught.value.context.artifact == "tissue positions"
        assert opened.spy_return.closed

    def test_preserves_source_failure_with_artifact_context(self, tmp_path: Path) -> None:
        path = tmp_path / "missing.csv"

        with pytest.raises(FileNotFoundError) as caught:
            _position_format(ArtifactFile(path), context=_CONTEXT)

        assert caught.value.filename == str(path)
        assert any("visium" in note and "tissue positions" in note for note in caught.value.__notes__)
