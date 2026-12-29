"""MCMICRO workflow-mode and marker-panel parsing under explicit resource ownership."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

import pandas as pd
import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.mcmicro._metadata import read_markers, read_nfcore, read_workflow

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


def _write(tmp_path: Path, text: str, name: str = "params.yml") -> ArtifactFile:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return ArtifactFile(path)


class TestReadWorkflow:
    """Only an actual YAML boolean at workflow.tma selects the layout."""

    @pytest.mark.parametrize(
        ("text", "mode"),
        [
            ("workflow:\n  tma: false\n", "wsi"),
            ("workflow:\n  tma: true\n", "tma"),
            ("workflow:\n  tma: True\n  start-at: registration\nmodules: {}\n", "tma"),
            ("workflow: {tma: no}\n", "wsi"),
            ("﻿workflow:\n  tma: on\n", "tma"),
        ],
    )
    def test_boolean_modes(self, tmp_path: Path, text: str, mode: str) -> None:
        assert read_workflow(_write(tmp_path, text)).tma == (mode == "tma")

    @pytest.mark.parametrize(
        "unrelated", ["other: 1\nother: 2\n", "modules: {key: 1, key: 2}\n", "workflow_note: {tma: 1, tma: 2}\n"]
    )
    def test_unrelated_duplicate_keys_are_not_interpreted(self, tmp_path: Path, unrelated: str) -> None:
        assert not read_workflow(_write(tmp_path, "workflow: {tma: false}\n" + unrelated)).tma

    def test_unrelated_aliases_are_not_expanded(self, tmp_path: Path) -> None:
        text = "workflow:\n  tma: false\nbomb: &a [*a, *a]\n"
        assert not read_workflow(_write(tmp_path, text)).tma

    @pytest.mark.parametrize(
        ("text", "match"),
        [
            ('workflow:\n  tma: "false"\n', "workflow.tma tagged"),
            ("workflow:\n  tma: 1\n", "workflow.tma tagged"),
            ("workflow:\n  tma: [true]\n", "workflow.tma tagged"),
            ("workflow:\n  tma: true\n  tma: false\n", "2 'tma' entries"),
            ("workflow:\n  tma: true\nworkflow:\n  tma: true\n", "2 'workflow' entries"),
            ("workflow:\n  other: 1\n", "0 'tma' entries"),
            ("workflow: {tma: !!bool bogus}", "workflow.tma"),
            ("workflow: [tma]\n", "mapping"),
            ("- workflow\n", "mapping"),
            ("", "empty document"),
            ("workflow: [unclosed\n", "malformed YAML"),
            ("workflow:\n  tma: false\n---\nsecond: 1\n", "malformed YAML"),
        ],
    )
    def test_rejects(self, tmp_path: Path, text: str, match: str) -> None:
        path = _write(tmp_path, text)
        with pytest.raises(ReaderFormatError, match=match) as caught:
            read_workflow(path)
        assert any(str(path) in note for note in caught.value.__notes__)

    def test_excessive_depth(self, tmp_path: Path) -> None:
        with pytest.raises(ReaderFormatError, match="malformed YAML"):
            read_workflow(_write(tmp_path, "[" * 100_000 + "]" * 100_000))

    def test_invalid_utf8(self, tmp_path: Path) -> None:
        path = tmp_path / "params.yml"
        path.write_bytes(b"workflow:\n  tma: \xff\n")
        with pytest.raises(ReaderFormatError, match="invalid UTF-8") as caught:
            read_workflow(ArtifactFile(path))
        assert isinstance(caught.value.__cause__, UnicodeDecodeError)


class TestReadMarkers:
    """The panel keeps quoted text exactly and rejects malformed records."""

    @pytest.mark.parametrize(
        "payload", [b"marker_name\nA\n", b"marker_name,marker_name\nA,B\n", b"marker_name,note\nA\n"]
    )
    def test_source_closes_on_every_parse_result(self, tmp_path: Path, mocker: MockerFixture, payload: bytes) -> None:
        source = io.BytesIO(payload)
        mocker.patch("pathlib.Path.open", return_value=source)
        if payload == b"marker_name\nA\n":
            assert read_markers(ArtifactFile(tmp_path / "markers.csv")).features == ("A",)
        else:
            with pytest.raises(ReaderFormatError):
                read_markers(ArtifactFile(tmp_path / "markers.csv"))
        assert source.closed

    def test_quoted_text_and_order(self, tmp_path: Path) -> None:
        panel = read_markers(
            _write(tmp_path, 'marker_name,note\nDAPI,"a, b"\nNa/K ATPase,\nDAPI,0001\n', "markers.csv")
        )
        assert panel.features == ("DAPI_1", "Na/K ATPase", "DAPI_2")
        assert panel.var["note"].tolist() == ["a, b", "", "0001"]

    def test_open_error_preserves_type_and_context(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = ArtifactFile(tmp_path / "markers.csv")
        mocker.patch("pathlib.Path.open", side_effect=PermissionError("denied"))
        with pytest.raises(PermissionError) as caught:
            read_markers(path)
        assert any("mcmicro" in note and str(path) in note for note in caught.value.__notes__)

    @pytest.mark.parametrize(
        "name", ["/private/run", r"C:\private\run", r"\\host\private", "https://user:private@host"]
    )
    def test_private_marker_name(self, tmp_path: Path, name: str) -> None:
        path = _write(tmp_path, f"marker_name\n{name}\n", "markers.csv")
        with pytest.raises(ReaderFormatError, match="marker_name") as caught:
            read_markers(path)
        assert "private" not in str(caught.value)
        assert any(str(path) in note for note in caught.value.__notes__)

    @pytest.mark.parametrize(
        ("text", "match"),
        [
            ("", "malformed CSV"),
            ("marker_name,marker_name\nA,B\n", "repeated column"),
            (",marker_name\n0,A\n", "nonempty field names"),
            ('"unterminated\n', "malformed CSV"),
            ("marker_name\n", "no markers"),
            ("marker_name,x\nA\n", r"malformed CSV \("),
            ("channel_number\n1,wrong,width\n", "marker_name"),
        ],
    )
    def test_rejects(self, tmp_path: Path, text: str, match: str) -> None:
        # The artifact name is the stable role, not the file name.
        path = _write(tmp_path, text, "panel_v2.csv")
        with pytest.raises(ReaderFormatError, match=match) as caught:
            read_markers(path)
        assert any(str(path) in note for note in caught.value.__notes__)


def test_yaml_open_failure_has_context(tmp_path: Path, mocker: MockerFixture) -> None:
    mocker.patch("pathlib.Path.open", side_effect=PermissionError("denied"))
    with pytest.raises(PermissionError) as caught:
        read_workflow(ArtifactFile(tmp_path / "params.yml"))
    assert any("workflow parameters" in note for note in caught.value.__notes__)


@pytest.mark.parametrize("options", ["coreograph: '--outputChan 1 2'", "mcquant: [unresolved]"])
def test_unsupported_options_only_affect_consumers(tmp_path: Path, options: str) -> None:
    path = _write(tmp_path, "workflow: {tma: true}\noptions:\n  " + options)
    with pytest.raises(ReaderFormatError):
        read_workflow(path)
    assert read_workflow(path, masks=False, table=False, cores=False).tma


@pytest.mark.parametrize(
    "text",
    [
        '{"tma_dearray":false,"backsub":"false"}',
        '{"tma_dearray":false,"backsub":false,"segmentation":[]}',
        '{"tma_dearray":false,"backsub":false,"segmentation":"mesmer,mesmer"}',
    ],
)
def test_invalid_nfcore_reports(tmp_path: Path, text: str) -> None:
    with pytest.raises(ReaderFormatError):
        read_nfcore(_write(tmp_path, text, "params.json"), masks=True)


@pytest.mark.parametrize("extra", ["1\tmarker_name\tsecond\n", "2\tcycle_number\t1\n", "3\tmarker_name\tCD3\n"])
def test_report_requires_identifiable_rows(tmp_path: Path, extra: str) -> None:
    text = "row_id\tvariable_name\tvalue\n1\tmarker_name\tA\n1\tchannel_number\t1\n1\tcycle_number\t1\n"
    with pytest.raises(ReaderFormatError):
        read_markers(_write(tmp_path, text + extra), panel_format="prelude")


def test_report_ignores_unnamed_index(tmp_path: Path) -> None:
    text = "row_id\tvariable_name\tvalue\n1\tmarker_name\tA\n1\tchannel_number\t1\n1\tcycle_number\t1\n"
    indexed = "\trow_id\tvariable_name\tvalue\n0\t1\tmarker_name\tA\n1\t1\tchannel_number\t1\n2\t1\tcycle_number\t1\n"
    expected = read_markers(_write(tmp_path, text, "report.tsv"), panel_format="prelude")
    panel = read_markers(_write(tmp_path, indexed, "indexed.tsv"), panel_format="prelude")
    assert panel.features == expected.features == ("A",)
    pd.testing.assert_frame_equal(panel.var, expected.var)


def test_ambiguous_marker_report(tmp_path: Path) -> None:
    text = "row_id\tvariable_name\tvalue\n1\tmarker_name\tnan\n1\tchannel_number\t1\n1\tcycle_number\t1\n"
    with pytest.raises(ReaderFormatError, match="markers_file"):
        read_markers(_write(tmp_path, text), panel_format="prelude")


@pytest.mark.parametrize(
    ("version", "options", "expected"),
    [
        ("1.5.0", "", "ignoreCytoplasm"),
        ("1.5.7", "", "ignoreCytoplasm"),
        ("1.5.7", "--segmentCytoplasm segmentCytoplasm", "segmentCytoplasm"),
        ("1.5.7", "--segmentCytoplasm $MODE", None),
        ("2.0.0", "", None),
        ("2.0.0", "--segmentCytoplasm=ignoreCytoplasm", "ignoreCytoplasm"),
    ],
)
def test_cytoplasm_default(tmp_path: Path, version: str, options: str, expected: str | None) -> None:
    path = _write(
        tmp_path,
        "workflow: {tma: false}\n"
        f"modules: {{watershed: {{name: s3seg, version: {version}}}}}\n"
        f"options: {{s3seg: '{options}'}}\n",
    )
    assert read_workflow(path).cytoplasm == expected


def test_unresolved_compartment_and_private_revision(tmp_path: Path) -> None:
    path = _write(tmp_path, "workflow: {tma: false}\noptions: {s3seg: '--segmentCytoplasm $MODE'}")
    metadata = _write(tmp_path, "githubTag: /private/workflow\n", "metadata.yml")
    workflow = read_workflow(path, metadata=metadata)
    assert workflow.cytoplasm is None
    assert workflow.revision is None


def test_missing_report_field_identifies_panel(tmp_path: Path) -> None:
    report = _write(tmp_path, "row_id\tvariable_name\n1\tmarker_name\n", "report.tsv")
    with pytest.raises(ReaderFormatError, match="value") as caught:
        read_markers(report, panel_format="prelude")
    assert sum(str(report) in note for note in caught.value.__notes__) == 1
