"""Opt-in secondary analysis aligned to cells by exact barcode."""

from __future__ import annotations

import gzip
import io
import tarfile
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
import pytest

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile, DatasetRoot
from spatialdata_io.readers.xenium import _analysis
from spatialdata_io.readers.xenium._analysis import read_analysis
from spatialdata_io.readers.xenium._layout import AnalysisArchive, AnalysisDirectory
from spatialdata_io.readers.xenium._layout import _analysis as _discover_analysis
from tests.integration.readers.xenium import _fixtures as fx

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture

BARCODES = pd.Index(["a-1", "b-1", "c-1"], dtype="str")
CONTEXT = ReaderErrorContext("xenium", "analysis", "5.0.0")
CLUSTERS = "clustering/graphclust/clusters.csv"
PCA = "pca/gene_expression_2_components/projection.csv"


def _directory(root: Path, members: dict[str, str]) -> AnalysisDirectory:
    for name, text in members.items():
        (root / "analysis" / name).parent.mkdir(parents=True, exist_ok=True)
        (root / "analysis" / name).write_text(text)
    return _directory_source(root)


def _directory_source(root: Path) -> AnalysisDirectory:
    source = _discover_analysis(DatasetRoot.open(root, context=CONTEXT, path_policy="strict"), CONTEXT)
    assert isinstance(source, AnalysisDirectory)
    return source


FEATURE_IDS = pd.Index([identifier for identifier, _ in fx.GENES])


REPORT = "diffexp/protein_expression_graphclust/differential_expression.csv"
HEADER = "Feature ID,Feature Name,Cluster 1 Mean Counts,Cluster 1 Log2 fold change,Cluster 1 Adjusted p value\n"


class TestReports:
    """Feature IDs refer to the unfiltered matrix independently of the method name."""

    @pytest.mark.parametrize(
        ("body", "error"),
        [
            ("001,,0,0,1", "empty Feature Name"),
            (",Gene,0,0,1", "empty Feature ID"),
            ("001,NA,-1,0,1", "negative"),
            ("001,NA,0,nan,1", "nonfinite"),
            ("001,NA,0,-1,1.1", "out-of-range"),
            ("001,NA,0,-1,", "malformed CSV"),
            ("002,NA,0,-1,1", "unknown Feature ID"),
            ("001,NA,0,-1,1\n001,NA,0,0,1", "duplicate feature"),
        ],
    )
    def test_bad_values(self, tmp_path: Path, body: str, error: str) -> None:
        source = _directory(tmp_path, {REPORT: HEADER + body})
        with pytest.raises(ReaderFormatError, match=error) as exc:
            read_analysis(source, BARCODES, pd.Index(["001"]), context=CONTEXT)
        assert "protein_expression_graphclust" in str(exc.value)

    def test_report_identities(self, tmp_path: Path) -> None:
        source = _directory(tmp_path, {REPORT: HEADER, REPORT.replace("graphclust", "GraphClust"): HEADER})
        with pytest.raises(ReaderFormatError, match="repeated analysis identity"):
            read_analysis(source, BARCODES, FEATURE_IDS, context=CONTEXT)
        source = _directory(tmp_path / "other", {REPORT.replace("graphclust", "bad method"): HEADER})
        with pytest.raises(ReaderFormatError, match="analysis method"):
            read_analysis(source, BARCODES, FEATURE_IDS, context=CONTEXT)

    def test_subset_and_empty(self, tmp_path: Path) -> None:
        source = _directory(
            tmp_path,
            {REPORT: HEADER + "001,NA,0,-1,1", REPORT.replace("protein_expression_graphclust", "empty"): HEADER},
        )
        reports = read_analysis(source, BARCODES, pd.Index(["001", "002"]), context=CONTEXT).diffexp
        assert reports["empty"].empty
        assert reports["empty"].index.name == "Feature ID"
        assert reports["protein_expression_graphclust"].loc["001", "Feature Name"] == "NA"
        with pytest.raises(ReaderFormatError, match="duplicate feature"):
            read_analysis(source, BARCODES, pd.Index(["001", "001"]), context=CONTEXT)


class TestReadAnalysis:
    """Clusterings and projections follow the given barcodes; absent cells are missing."""

    def test_cluster_ids_preserve_unsigned_width_and_numeric_order(self, tmp_path: Path) -> None:
        source = _directory(tmp_path, {CLUSTERS: f"Barcode,Cluster\na-1,{2**64 - 1}\nb-1,{2**63 + 1}\nc-1,1\n"})
        analysis = read_analysis(source, pd.Index(["a-1", "b-1", "c-1"]), FEATURE_IDS, context=CONTEXT)
        values = next(iter(analysis.clusters.values()))
        assert values.tolist() == [str(2**64 - 1), str(2**63 + 1), "1"]
        assert values.categories.tolist() == ["1", str(2**63 + 1), str(2**64 - 1)]

    @pytest.mark.parametrize("value", ["-1", str(2**64), ""])
    def test_cluster_domain_violations(self, tmp_path: Path, value: str) -> None:
        source = _directory(tmp_path, {CLUSTERS: f"Barcode,Cluster\na-1,{value}\n"})
        with pytest.raises(ReaderFormatError, match="malformed CSV"):
            read_analysis(source, pd.Index(["a-1"]), FEATURE_IDS, context=CONTEXT)

    @pytest.mark.parametrize("kind", ["directory", "archive"])
    def test_vendor_layouts(self, tmp_path: Path, kind: Literal["directory", "archive"]) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(analysis=kind))
        source = (
            _directory_source(tmp_path)
            if kind == "directory"
            else AnalysisArchive(ArtifactFile(tmp_path / "analysis.tar.gz"))
        )

        analysis = read_analysis(source, pd.Index(bundle.barcodes, dtype="str"), FEATURE_IDS, context=CONTEXT)

        clusters = analysis.clusters["gene_expression_graphclust"]
        assert clusters.categories.tolist() == ["1", "2"]
        assert clusters.categories.dtype == "str"
        assert clusters.codes.tolist() == [0, 1, 0, -1]
        assert sorted(analysis.projections) == ["pca_gene_expression_3_components", "umap_gene_expression_2_components"]
        pca = analysis.projections["pca_gene_expression_3_components"]
        assert pca.dtype == np.float64
        np.testing.assert_array_equal(pca[:3], [[0.5, -0.25, 0.125], [1.5, -1.25, 0.125], [2.5, -2.25, 0.125]])
        assert np.isnan(pca[3]).all()
        np.testing.assert_array_equal(
            analysis.projections["umap_gene_expression_2_components"][:3], [[0.75, 0.0], [1.75, 1.0], [2.75, 2.0]]
        )

    def test_clusters_follow_numeric_order_and_rows_any_order(self, tmp_path: Path) -> None:
        source = _directory(tmp_path, {CLUSTERS: "Barcode,Cluster\nc-1,10\na-1,2\nb-1,1\n"})

        clusters = read_analysis(source, BARCODES, FEATURE_IDS, context=CONTEXT).clusters["graphclust"]

        assert clusters.categories.tolist() == ["1", "2", "10"]
        assert list(clusters) == ["2", "1", "10"]

    def test_unrelated_members_are_ignored(self, tmp_path: Path) -> None:
        source = _directory(
            tmp_path,
            {
                "diffexp/graphclust/other.csv": "Feature ID\n",
                "pca/gene_expression_2_components/components.csv": "PC,a\n",
                "clustering/graphclust/other.csv": "x\n",
            },
        )

        analysis = read_analysis(source, BARCODES, FEATURE_IDS, context=CONTEXT)

        assert analysis.clusters == {}
        assert analysis.projections == {}

    @pytest.mark.parametrize(
        ("members", "match"),
        [
            ({CLUSTERS: "Barcode,Cluster,Extra\na-1,1,0\n"}, "Barcode,Cluster"),
            ({CLUSTERS: "Barcode,Cluster\nz-1,1\n"}, "unknown or repeated barcodes"),
            ({CLUSTERS: "Barcode,Cluster\na-1,1\na-1,2\n"}, "unknown or repeated barcodes"),
            ({CLUSTERS: "Barcode,Cluster\na-1,0\n"}, "nonpositive clusters"),
            ({CLUSTERS: "Barcode,Cluster\na-1,x\n"}, "malformed CSV"),
            ({PCA: "Barcode,PC-1,PC-2\na-1,inf,2\n"}, "nonfinite projections"),
            ({PCA: "Barcode,PC-1,PC-2\na-1,,2\n"}, r"malformed CSV \(.*invalid value ''"),
            ({PCA: '"Barcode\n'}, "malformed CSV"),
        ],
        ids=[
            "cluster-header",
            "unknown",
            "repeated",
            "nonpositive",
            "text-cluster",
            "infinite",
            "empty",
            "header",
        ],
    )
    def test_rejects_malformed_members(self, tmp_path: Path, members: dict[str, str], match: str) -> None:
        with pytest.raises(ReaderFormatError, match=match):
            read_analysis(_directory(tmp_path, members), BARCODES, FEATURE_IDS, context=CONTEXT)

    @pytest.mark.parametrize("names", [(CLUSTERS, CLUSTERS), (CLUSTERS, f"analysis/{CLUSTERS}")])
    def test_duplicate_archive_identities_are_rejected_before_csv_parsing(
        self, tmp_path: Path, mocker: MockerFixture, names: tuple[str, str]
    ) -> None:
        payload = b"Barcode,Cluster\na-1,1\n"
        path = tmp_path / "analysis.tar.gz"
        with tarfile.open(path, "w:gz") as archive:
            for name in names:
                info = tarfile.TarInfo(name)
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
        parse = mocker.spy(_analysis, "_table")
        with pytest.raises(ReaderFormatError, match="repeated analysis identity"):
            read_analysis(AnalysisArchive(ArtifactFile(path)), BARCODES, FEATURE_IDS, context=CONTEXT)
        parse.assert_not_called()

    def test_duplicate_extracted_identities_are_rejected(self, tmp_path: Path) -> None:
        source = _directory(
            tmp_path, {CLUSTERS: "Barcode,Cluster\na-1,1\n", f"analysis/{CLUSTERS}": "Barcode,Cluster\na-1,2\n"}
        )
        with pytest.raises(ReaderFormatError, match="repeated analysis identity"):
            read_analysis(source, BARCODES, FEATURE_IDS, context=CONTEXT)

    def test_archive_physical_read_and_output_order(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = tmp_path / "analysis.tar.gz"
        with tarfile.open(path, "w:gz") as archive:
            for method, cluster in (("bravo", 2), ("alpha", 1)):
                payload = f"Barcode,Cluster\na-1,{cluster}\n".encode()
                info = tarfile.TarInfo(f"clustering/{method}/clusters.csv")
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))

        extract = mocker.spy(tarfile.TarFile, "extractfile")
        seek = mocker.spy(tarfile.ExFileObject, "seek")
        result = read_analysis(AnalysisArchive(ArtifactFile(path)), BARCODES, FEATURE_IDS, context=CONTEXT)

        offsets = [call.args[1].offset for call in extract.call_args_list]
        assert len(offsets) == 2
        assert offsets == sorted(offsets)
        seek.assert_not_called()
        assert list(result.clusters) == ["alpha", "bravo"]
        assert result.clusters["alpha"].categories.tolist() == ["1"]
        assert result.clusters["bravo"].categories.tolist() == ["2"]

    @pytest.mark.parametrize("kind", ["non-gzip", "truncated"])
    def test_malformed_archive(self, tmp_path: Path, kind: str) -> None:
        path = tmp_path / "analysis.tar.gz"
        if kind == "non-gzip":
            path.write_bytes(b"not a gzip archive")
        else:
            payload = b"Barcode,Cluster\n" + b"a-1,1\n" * 500
            with tarfile.open(path, "w:gz") as archive:
                info = tarfile.TarInfo(CLUSTERS)
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
            compressed = path.read_bytes()
            path.write_bytes(compressed[: len(compressed) // 2])

        with pytest.raises(ReaderFormatError, match="malformed analysis archive") as caught:
            read_analysis(AnalysisArchive(ArtifactFile(path)), BARCODES, FEATURE_IDS, context=CONTEXT)

        assert caught.value.context == CONTEXT
        assert caught.value.path == path

    @pytest.mark.parametrize("problem", ["checksum", "truncated-header"])
    def test_damaged_second_member_rejects_whole_archive(
        self, tmp_path: Path, mocker: MockerFixture, problem: str
    ) -> None:
        path = tmp_path / "analysis.tar.gz"
        tar = io.BytesIO()
        with tarfile.open(fileobj=tar, mode="w") as archive:
            for name in (CLUSTERS, CLUSTERS.replace("graphclust", "second")):
                payload = b"Barcode,Cluster\na-1,1\n"
                info = tarfile.TarInfo(name)
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
        raw = tar.getvalue()
        second_header = 2 * tarfile.BLOCKSIZE
        if problem == "checksum":
            damaged = raw[:second_header] + b"!" + raw[second_header + 1 :]
        else:
            damaged = raw[: second_header + 1]
        path.write_bytes(gzip.compress(damaged))

        parse = mocker.spy(_analysis, "_table")
        with pytest.raises(ReaderFormatError, match="malformed analysis archive"):
            read_analysis(AnalysisArchive(ArtifactFile(path)), BARCODES, FEATURE_IDS, context=CONTEXT)
        parse.assert_not_called()

    def test_data_bom_is_part_of_the_literal_barcode(self, tmp_path: Path) -> None:
        source = _directory(tmp_path, {CLUSTERS: "Barcode,Cluster\n\ufeffa-1,1\n"})

        with pytest.raises(ReaderFormatError, match="unknown or repeated barcodes"):
            read_analysis(source, BARCODES, FEATURE_IDS, context=CONTEXT)

    def test_identities_ignore_letter_case(self, tmp_path: Path) -> None:
        # SpatialData compares obs and obsm names ignoring case, so these would collide.
        source = _directory(
            tmp_path,
            {
                "pca/Method/projection.csv": "Barcode,PC-1\na-1,1.0\n",
                "pca/method/projection.csv": "Barcode,PC-1\na-1,2.0\n",
            },
        )

        with pytest.raises(ReaderFormatError, match=r"repeated analysis identity \('pca', 'method'\)") as caught:
            read_analysis(source, BARCODES, FEATURE_IDS, context=CONTEXT)

        assert caught.value.context == CONTEXT

    def test_extracted_csv_streams_directly_into_arrow(self, tmp_path: Path, mocker: MockerFixture) -> None:
        source = _directory(tmp_path, {CLUSTERS: "Barcode,Cluster\na-1,1\n"})
        handle = io.BytesIO(b"Barcode,Cluster\na-1,1\n")
        read = mocker.spy(handle, "read")
        parsed = mocker.spy(_analysis, "_table")
        mocker.patch.object(type(source.files[0][1]), "open", return_value=handle)
        result = read_analysis(source, BARCODES, FEATURE_IDS, context=CONTEXT)
        assert parsed.call_args.args[0] is handle
        assert result.clusters["graphclust"].codes.tolist() == [0, -1, -1]
        assert all(call.args and call.args[0] > 0 for call in read.call_args_list)
        assert handle.closed

    @pytest.mark.parametrize("kind", ["clusters", "projection"])
    def test_header_only_analysis_remains_empty(self, tmp_path: Path, kind: str) -> None:
        name, header = (CLUSTERS, "Barcode,Cluster\n") if kind == "clusters" else (PCA, "Barcode,PC-1,PC-2\n")
        result = read_analysis(_directory(tmp_path, {name: header}), BARCODES, FEATURE_IDS, context=CONTEXT)
        if kind == "clusters":
            assert result.clusters["graphclust"].codes.tolist() == [-1, -1, -1]
        else:
            assert np.isnan(result.projections["pca_gene_expression_2_components"]).all()

    @pytest.mark.parametrize("malformed", [False, True])
    def test_archive_payload_handles_close_on_success_and_parser_failure(
        self, tmp_path: Path, mocker: MockerFixture, *, malformed: bool
    ) -> None:
        payload = b"Barcode,Cluster\na-1,x\n" if malformed else b"Barcode,Cluster\na-1,1\n"
        path = tmp_path / "analysis.tar.gz"
        with tarfile.open(path, "w:gz") as archive:
            info = tarfile.TarInfo(CLUSTERS)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        extract = mocker.spy(tarfile.TarFile, "extractfile")
        parsed = mocker.spy(_analysis, "_table")
        opened = mocker.spy(tarfile, "open")
        source = AnalysisArchive(ArtifactFile(path))
        if malformed:
            with pytest.raises(ReaderFormatError, match="malformed CSV"):
                read_analysis(source, BARCODES, FEATURE_IDS, context=CONTEXT)
        else:
            read_analysis(source, BARCODES, FEATURE_IDS, context=CONTEXT)
        assert extract.spy_return is not None
        assert parsed.call_args.args[0] is extract.spy_return
        assert extract.spy_return.closed
        assert opened.spy_return.closed
