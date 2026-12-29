"""Xenium matrix axes, sparse feature selection, panel matching and protein scaling."""

from __future__ import annotations

import gzip
import io
import tarfile
from typing import TYPE_CHECKING, cast

import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from spatialdata_io.readers._utils.counts.h5 import read_10x_h5
from spatialdata_io.readers._utils.counts.mtx import MtxFiles, MtxMember
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.xenium._counts import read_counts, read_feature_index
from spatialdata_io.readers.xenium._layout import H5Counts, MtxArchive
from spatialdata_io.readers.xenium._metadata import GeneCoverage, GenePanel, ProteinPanel, ProteinTarget
from tests.integration.readers.xenium import _fixtures as fx

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture

    from spatialdata_io.readers.xenium._counts import FeatureSelection

COUNTS = SourceIdentity("xenium", "cell-feature matrix", "6.0.0")
PANEL = ProteinPanel(
    {"name": "panel"},
    {"TXP000019": ProteinTarget("PD-1 protein", "n/a", 16), "TXP000023": ProteinTarget("VISTA protein", "c2", 17)},
)


def _mtx(directory: Path) -> MtxFiles:
    return MtxFiles(
        MtxMember(ArtifactFile(directory / "matrix.mtx.gz"), compressed=True),
        MtxMember(ArtifactFile(directory / "barcodes.tsv.gz"), compressed=True),
        MtxMember(ArtifactFile(directory / "features.tsv.gz"), compressed=True),
    )


def _h5(bundle: fx.XeniumFixture) -> H5Counts:
    return H5Counts(ArtifactFile(bundle.root / "cell_feature_matrix.h5"))


def _forbid_densification(mocker: MockerFixture) -> None:
    mocker.patch.object(sparse.csr_array, "toarray", side_effect=AssertionError("densified"))
    mocker.patch.object(sparse.csr_array, "todense", side_effect=AssertionError("densified"))


class TestReadCounts:
    """Counts keep source order, select feature types and scale protein exactly."""

    def test_corrupt_archive_has_source_context(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "cell_feature_matrix.tar.gz")
        path.write_bytes(b"not a gzip archive")
        with pytest.raises(ReaderFormatError, match="readable gzip MEX") as error:
            read_counts(MtxArchive(path), None, None, context=COUNTS)
        assert any(str(path) in note for note in error.value.__notes__)

    def test_mex_rejects_trailing_nul_before_feature_selection(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(counts=("mtx",)))
        source = _mtx(tmp_path / "cell_feature_matrix")
        path = source.features.file
        records = gzip.decompress(path.read_bytes()).replace(b"Gene Expression", b"Gene Expression\0", 1)
        path.write_bytes(gzip.compress(records, mtime=0))

        # Transcript-only reads project symbols and barcodes, never feature types.
        assert read_feature_index(source).features.tolist() == list(bundle.features)
        with pytest.raises(ReaderFormatError, match=r"NUL.*feature_types") as error:
            read_counts(source, None, None, context=COUNTS)
        assert any(str(path) in note for note in error.value.__notes__)

    def test_absent_type_identifies_features_file(self, tmp_path: Path) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(counts=("mtx",)))
        source = _mtx(tmp_path / "cell_feature_matrix")
        with pytest.raises(ReaderFormatError, match="Protein Expression") as error:
            read_counts(source, ("Protein Expression",), None, context=COUNTS)
        assert any(str(source.features.file) in note for note in error.value.__notes__)

    def test_count_precision_error_identifies_source(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0)
        source = _h5(bundle)
        with h5py.File(source.file, "r+") as handle:
            values = handle["matrix/data"][:].astype(np.int64)
            values[0] = 2**53 + 1
            del handle["matrix/data"]
            handle["matrix/data"] = values
        with pytest.raises(ReaderFormatError, match=r"above 2\*\*53") as caught:
            read_counts(source, "all", None, context=COUNTS)
        assert any(str(source.file) in note for note in caught.value.__notes__)

    @pytest.mark.parametrize(
        ("feature_types", "panel"),
        [(None, None), ("all", PANEL), (("Protein Expression", "Gene Expression"), PANEL)],
        ids=["default", "all-with-panel", "reordered-with-panel"],
    )
    def test_preserves_selected_feature_annotations(
        self, tmp_path: Path, feature_types: FeatureSelection, panel: ProteinPanel | None
    ) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_4_0)
        source = read_10x_h5(_h5(bundle).file)
        _, _, source_var, _ = source
        selected = (
            np.ones(len(bundle.features), dtype=bool)
            if feature_types == "all"
            else np.isin(bundle.feature_types, ("Gene Expression", "Protein Expression"))
        )

        counts = read_counts(_h5(bundle), feature_types, panel, context=COUNTS)
        var = counts.var

        pd.testing.assert_frame_equal(var[source_var.columns], source_var.loc[selected])
        assert var["probe_annotation"].tolist() == [f"panel-{i}" for i in np.flatnonzero(selected)]
        np.testing.assert_array_equal(var["is_target"], np.flatnonzero(selected) % 2 == 0)
        expected = bundle.counts[:, selected].astype(np.float32)
        proteins = np.asarray(bundle.feature_types)[selected] == "Protein Expression"
        expected[:, proteins] /= np.float32(fx.PROTEIN_FACTOR)
        np.testing.assert_array_equal(_dense(counts.matrix), expected)
        assert list(var.columns[: len(source_var.columns)]) == list(source_var.columns)

    def test_preserves_missing_annotations_from_the_count_boundary(self, tmp_path: Path, mocker: MockerFixture) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0)
        source = read_10x_h5(_h5(bundle).file)
        # The reader preserves the owned decoder result, including missing values;
        # Additional nonboolean HDF5 feature tags have textual annotation storage.
        source[2]["score"] = np.asarray([0.5, np.nan, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        expected = source[2].iloc[:3]
        mocker.patch("spatialdata_io.readers.xenium._counts.read_10x_h5", return_value=source)

        table = read_counts(_h5(bundle), None, None, context=COUNTS)

        pd.testing.assert_frame_equal(table.var, expected)

    def test_unusable_feature_annotation_names_are_renamed(self, tmp_path: Path, mocker: MockerFixture) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_4_0)
        source = read_10x_h5(_h5(bundle).file)
        source[2]["probe set"] = "v1"
        source[2]["Long_Name"] = "x"
        mocker.patch("spatialdata_io.readers.xenium._counts.read_10x_h5", return_value=source)

        with pytest.warns(UserWarning, match=r"using 'probe set' -> 'probe_set', 'Long_Name' -> 'Long_Name_1'"):
            var = read_counts(_h5(bundle), None, PANEL, context=COUNTS).var

        assert list(var.columns[-5:]) == ["probe_set", "Long_Name_1", "long_name", "clone", "codeword_index"]
        assert var["long_name"].tolist()[3:] == ["PD-1 protein", "VISTA protein"]

    @pytest.mark.parametrize("column", ["long_name", "clone", "codeword_index"])
    def test_panel_annotations_never_overwrite_source_columns(self, tmp_path: Path, column: str) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_4_0)
        values = np.asarray([f"source-{i}" for i in range(len(bundle.features))], dtype="S16")
        with h5py.File(_h5(bundle).file, "r+") as handle:
            handle["matrix/features"].create_dataset(column, data=values)

        with pytest.raises(ReaderFormatError, match=f"reserved protein annotation columns.*{column}"):
            read_counts(_h5(bundle), None, PANEL, context=COUNTS)

        # These names are source annotations when no panel enrichment takes place.
        np.testing.assert_array_equal(
            read_counts(_h5(bundle), "all", None, context=COUNTS).var[column], values.astype(np.str_)
        )
        genes = read_counts(_h5(bundle), ("Gene Expression",), PANEL, context=COUNTS)
        np.testing.assert_array_equal(genes.var[column], values[:3].astype(np.str_))

    def test_gene_coverage_matches_id_and_name_only(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_4_0)
        panel = GenePanel(
            {},
            {
                fx.GENES[0]: GeneCoverage(current=2**64 - 1),
                (fx.GENES[1][0], "wrong-name"): GeneCoverage(base=2),
                ("wrong-id", fx.GENES[2][1]): GeneCoverage(base=3),
                fx.PROTEINS[0]: GeneCoverage(base=4),
            },
        )

        table = read_counts(_h5(bundle), None, None, context=COUNTS, gene_panel=panel)
        var = table.var

        assert var["gene_coverage_base"].isna().all()
        assert var["gene_coverage_current"].iloc[0] == 2**64 - 1
        assert var["gene_coverage_current"].iloc[1:].isna().all()

    def test_gene_coverage_never_overwrites_source_columns(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_4_0)
        panel = GenePanel({}, {fx.GENES[0]: GeneCoverage(base=2)})
        with h5py.File(_h5(bundle).file, "r+") as handle:
            handle["matrix/features"].create_dataset(
                "gene_coverage_base", data=np.asarray([b"source"] * len(bundle.features))
            )

        with pytest.raises(ReaderFormatError, match=r"reserved gene coverage columns.*gene_coverage_base"):
            read_counts(_h5(bundle), None, None, context=COUNTS, gene_panel=panel)

        proteins = read_counts(_h5(bundle), ("Protein Expression",), None, context=COUNTS, gene_panel=panel)
        assert proteins.var["gene_coverage_base"].tolist() == ["source", "source"]

    @pytest.mark.parametrize("source_dtype", ["int32", "uint32", "int64", "float64"])
    def test_default_selects_gene_expression_and_protein(
        self, tmp_path: Path, mocker: MockerFixture, source_dtype: str
    ) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_4_0)
        with h5py.File(_h5(bundle).file, "r+") as handle:
            values = handle["matrix/data"][:].astype(source_dtype)
            del handle["matrix/data"]
            handle["matrix/data"] = values
        _forbid_densification(mocker)

        counts = read_counts(_h5(bundle), None, PANEL, context=COUNTS)
        mocker.stopall()

        selected = [
            i for i, kind in enumerate(bundle.feature_types) if kind in ("Gene Expression", "Protein Expression")
        ]
        assert counts.var.index.tolist() == [bundle.features[i] for i in selected]
        assert isinstance(counts.matrix, sparse.csr_array)
        assert not isinstance(counts.matrix, sparse.spmatrix)
        assert counts.matrix.dtype == np.float32
        expected = bundle.counts[:, selected].astype(np.float32)
        protein = np.asarray([bundle.feature_types[i] == "Protein Expression" for i in selected])
        # One float32 division of the exact stored integers.
        expected[:, protein] = bundle.counts[:, selected][:, protein].astype(np.float32) / np.float32(10)
        np.testing.assert_array_equal(_dense(counts.matrix), expected)
        assert counts.protein == {"scaling_factor": 10, "metric": "MEAN_PER_CELL_STAIN"}
        assert counts.axes.features.tolist() == list(bundle.features)
        var = counts.var
        assert var["feature_types"].tolist() == [bundle.feature_types[i] for i in selected]
        assert var.loc["VISTA", "long_name"] == "VISTA protein"
        assert var.loc["VISTA", "codeword_index"] == 17
        assert pd.isna(var.loc["GeneA", "long_name"])

    def test_large_protein_divisor_preserves_its_source_value(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_4_0)
        source = _h5(bundle)
        factor = 2**24 + 1
        with h5py.File(source.file, "r+") as handle:
            handle.attrs["protein_scaling_factor"] = factor
        table = read_counts(source, ("Protein Expression",), PANEL, context=COUNTS)
        assert isinstance(table.matrix, sparse.csr_array)
        assert table.matrix.dtype == np.float64
        protein = np.asarray(bundle.feature_types) == "Protein Expression"
        np.testing.assert_array_equal(_dense(table.matrix), bundle.counts[:, protein].astype(np.float64) / factor)
        with h5py.File(source.file, "r+") as handle:
            handle.attrs["protein_scaling_factor"] = 2**53 + 1
        with pytest.raises(ReaderFormatError, match="integer divisor exactly representable"):
            read_counts(source, ("Protein Expression",), PANEL, context=COUNTS)

    def test_all_and_explicit_selections(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0)

        everything = read_counts(_h5(bundle), "all", None, context=COUNTS)
        controls = read_counts(_h5(bundle), ("Negative Control Probe", "Genomic Control"), None, context=COUNTS)

        assert everything.var.index.tolist() == list(bundle.features)
        np.testing.assert_array_equal(_dense(everything.matrix), bundle.counts.astype(np.float32))
        assert controls.var.index.tolist() == ["NegControlProbe_00001", "Intergenic_Region_1"]
        with pytest.raises(ReaderFormatError, match=r"feature types \['Protein Expression'\] absent"):
            read_counts(_h5(bundle), ("Protein Expression",), None, context=COUNTS)

    def test_matrix_market_twins_equal_the_h5(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(counts=("h5", "mtx", "mtx_archive")))
        reference = read_counts(_h5(bundle), "all", None, context=COUNTS)

        for source in (
            _mtx(tmp_path / "cell_feature_matrix"),
            MtxArchive(ArtifactFile(tmp_path / "cell_feature_matrix.tar.gz")),
        ):
            table = read_counts(source, "all", None, context=COUNTS)
            np.testing.assert_array_equal(_dense(table.matrix), _dense(reference.matrix))
            assert table.axes.barcodes.equals(reference.axes.barcodes)
            assert table.var.index.equals(reference.var.index)
            for name in ("gene_ids", "feature_types"):
                assert table.var[name].tolist() == reference.var[name].tolist()
            assert "genome" not in table.var

    def test_protein_needs_the_h5_factor_and_metric(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_4_0, fx.Options(counts=("h5", "mtx")))
        mtx = _mtx(tmp_path / "cell_feature_matrix")

        with pytest.raises(ReaderFormatError, match="MatrixMarket matrix without the scaling factor"):
            read_counts(mtx, None, None, context=COUNTS)
        assert read_counts(mtx, ("Gene Expression",), None, context=COUNTS).protein is None

        with h5py.File(tmp_path / "cell_feature_matrix.h5", "r+") as handle:
            handle.attrs["protein_metric"] = "MEDIAN"
        with pytest.raises(ReaderFormatError, match="MEAN_PER_CELL_STAIN"):
            read_counts(_h5(bundle), None, None, context=COUNTS)
        with h5py.File(tmp_path / "cell_feature_matrix.h5", "r+") as handle:
            handle.attrs["protein_metric"] = b"MEAN_PER_CELL_STAIN"
            handle.attrs["protein_scaling_factor"] = 0
        with pytest.raises(ReaderFormatError, match="positive integer"):
            read_counts(_h5(bundle), None, None, context=COUNTS)
        with h5py.File(tmp_path / "cell_feature_matrix.h5", "r+") as handle:
            del handle.attrs["protein_scaling_factor"]
        with pytest.raises(ReaderFormatError, match="positive integer"):
            read_counts(_h5(bundle), None, None, context=COUNTS)

    def test_protein_panel_must_cover_every_protein(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_4_0)
        partial = ProteinPanel({}, {"TXP000019": ProteinTarget("a", "b", 1)})

        with pytest.raises(ReaderFormatError, match=r"no targets for \['TXP000023'\]"):
            read_counts(_h5(bundle), None, partial, context=COUNTS)

    def test_repeated_features_raise(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0)
        with h5py.File(tmp_path / "cell_feature_matrix.h5", "r+") as handle:
            names = handle["matrix/features/name"][...]
            names[1] = names[0]
            handle["matrix/features/name"][...] = names

        with pytest.raises(ReaderFormatError, match="repeated features"):
            read_counts(_h5(bundle), None, None, context=COUNTS)

    @pytest.mark.parametrize("member", ["../escape.tsv.gz", "cell_feature_matrix/link.tsv.gz", None])
    def test_unsafe_or_incomplete_archives_raise(self, tmp_path: Path, member: str | None) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(counts=("mtx_archive",)))
        archive = tmp_path / "cell_feature_matrix.tar.gz"
        with tarfile.open(archive, "r:gz") as source:
            members = [(info, source.extractfile(info)) for info in source if info.isfile()]
            payloads = [(info, None if handle is None else handle.read()) for info, handle in members]
        with tarfile.open(archive, "w:gz") as target:
            for info, payload in payloads:
                if member is None and info.name.endswith("matrix.mtx.gz"):
                    continue
                target.addfile(info, io.BytesIO(payload or b""))
            if member is not None:
                extra = tarfile.TarInfo(member)
                extra.size = 3
                target.addfile(extra, io.BytesIO(b"bad"))

        source_spec = MtxArchive(ArtifactFile(archive))
        if member is None:
            with pytest.raises(ReaderFormatError, match="cell_feature_matrix/"):
                read_counts(source_spec, None, None, context=COUNTS)
        else:
            # Unrelated members are never extracted.
            read_counts(source_spec, None, None, context=COUNTS)
            assert not (tmp_path / "escape.tsv.gz").exists()


class TestReadFeatureIndex:
    """Every count source yields the same features and barcodes."""

    @pytest.mark.parametrize("member", ["features.tsv.gz", "barcodes.tsv.gz", "matrix.mtx.gz"])
    def test_repeated_required_archive_members_raise(self, tmp_path: Path, member: str) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(counts=("mtx_archive",)))
        path = tmp_path / "cell_feature_matrix.tar.gz"
        with tarfile.open(path, "r:gz") as archive:
            payloads: list[tuple[tarfile.TarInfo, bytes]] = []
            for info in archive:
                if info.isfile():
                    handle = archive.extractfile(info)
                    assert handle is not None
                    with handle:
                        payloads.append((info, handle.read()))
        with tarfile.open(path, "w:gz") as archive:
            for info, payload in payloads:
                archive.addfile(info, io.BytesIO(payload))
                if info.name.endswith(member):
                    archive.addfile(info, io.BytesIO(payload))
        source = MtxArchive(ArtifactFile(path))
        with pytest.raises(ReaderFormatError, match="exactly one"):
            read_feature_index(source)
        with pytest.raises(ReaderFormatError, match="exactly one"):
            read_counts(source, None, None, context=COUNTS)

    @pytest.mark.parametrize("parent", ["", "deposit/", "a/b/", "../", "/abs/", "mixed/", "link/"])
    def test_repackaged_archive(self, tmp_path: Path, parent: str) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(counts=("mtx",)))
        path = tmp_path / "cell_feature_matrix.tar.gz"
        with tarfile.open(path, "w:gz") as archive:
            for member in sorted((tmp_path / "cell_feature_matrix").iterdir()):
                folder = "" if parent == "mixed/" and member.name == "matrix.mtx.gz" else parent
                info = tarfile.TarInfo(folder + member.name)
                payload = member.read_bytes()
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
            if parent == "link/":
                extra = tarfile.TarInfo(parent + "matrix.mtx.gz")
                extra.type = tarfile.SYMTYPE
                extra.linkname = "features.tsv.gz"
                archive.addfile(extra)
        source = MtxArchive(ArtifactFile(path))
        if parent in ("", "deposit/"):
            index = read_feature_index(source)
            assert index.features.tolist() == list(bundle.features)
            assert index.barcodes.tolist() == list(bundle.barcodes)
            result = read_counts(source, "all", None, context=COUNTS)
            np.testing.assert_array_equal(result.matrix.toarray(), bundle.counts)
        else:
            with pytest.raises(ReaderFormatError, match="exactly one"):
                read_feature_index(source)

    def test_metadata_only_archive_reads_never_extract_matrix(self, tmp_path: Path, mocker: MockerFixture) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(counts=("mtx_archive",)))
        extract = mocker.spy(tarfile.TarFile, "extractall")
        index = read_feature_index(MtxArchive(ArtifactFile(tmp_path / "cell_feature_matrix.tar.gz")))
        assert index.features.tolist() == list(bundle.features)
        assert index.barcodes.tolist() == list(bundle.barcodes)
        members = extract.call_args.kwargs["members"]
        assert {info.name for info in members} == {
            "cell_feature_matrix/features.tsv.gz",
            "cell_feature_matrix/barcodes.tsv.gz",
        }

    def test_all_sources_agree(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(counts=("h5", "mtx", "mtx_archive")))

        for source in (
            _h5(bundle),
            _mtx(tmp_path / "cell_feature_matrix"),
            MtxArchive(ArtifactFile(tmp_path / "cell_feature_matrix.tar.gz")),
        ):
            index = read_feature_index(source)
            assert index.features.tolist() == list(bundle.features)
            assert index.barcodes.tolist() == list(bundle.barcodes)


def _dense(matrix: object) -> np.ndarray:
    return sparse.csr_array(cast("sparse.csr_array", matrix)).toarray()
