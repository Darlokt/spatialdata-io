"""Experiment, metrics and panel metadata become typed JSON-serializable records."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.xenium._metadata import (
    GeneCoverage,
    read_experiment,
    read_gene_panel,
    read_metrics,
    read_protein_panel,
)

if TYPE_CHECKING:
    from pathlib import Path


EXPERIMENT = {
    "major_version": 5,
    "minor_version": 2,
    "patch_version": 0,
    "run_name": "run",
    "pixel_size": 0.2125,
    "z_step_size": 3.0,
    "analysis_sw_version": "xenium-3.0.0.15",
    "images": {"morphology_focus_filepath": "morphology_focus/morphology_focus_0000.ome.tif"},
    "xenium_explorer_files": {"cells_zarr_filepath": "cells.zarr.zip"},
    "xenium_ranger": {
        "run_id": "XRrun",
        "version": "xenium-3.1.0.5",
        "command_line": "xeniumranger relabel --xenium-bundle=/home/someone/outs",
        "original_analysis_uuid": "fd0b49ea",
    },
}


PANEL = ReaderErrorContext("xenium", "panel", "6.0.0")
METRICS = ReaderErrorContext("xenium", "metrics_summary.csv", "6.0.0")


def _json(path: Path, payload: object) -> ArtifactFile:
    path.write_text(json.dumps(payload))
    return ArtifactFile(path)


class TestReadExperiment:
    """experiment.xenium yields the version, family, calibration and kept attributes."""

    def test_only_selected_run_fields_are_published(self, tmp_path: Path) -> None:
        payload = EXPERIMENT | {
            "run_name": r"C:\private\experiment",
            "instrument_sn": "/private/instrument",
            "credential": "secret",
            "region_name": {"source": "/private/input"},
            "protein_subpanel_ids": ["one", "two"],
        }
        attrs = read_experiment(_json(tmp_path / "experiment.xenium", payload)).attrs
        assert attrs["protein_subpanel_ids"] == ["one", "two"]
        assert {"run_name", "credential", "region_name", "instrument_sn"}.isdisjoint(attrs)
        json.dumps(dict(attrs), allow_nan=False)

    def test_version_family_calibration_and_attrs(self, tmp_path: Path) -> None:
        experiment = read_experiment(_json(tmp_path / "experiment.xenium", EXPERIMENT))

        assert experiment.version == "5.2.0"
        assert experiment.family == "polygon_sets"
        assert experiment.pixel_size == 0.2125
        assert experiment.images == {"morphology_focus_filepath": "morphology_focus/morphology_focus_0000.ome.tif"}
        # Path blocks and the Ranger command line (local paths) are excluded.
        assert "images" not in experiment.attrs
        assert "xenium_explorer_files" not in experiment.attrs
        assert experiment.attrs["xenium_ranger"] == {
            "version": "xenium-3.1.0.5",
            "run_id": "XRrun",
            "original_analysis_uuid": "fd0b49ea",
        }
        assert experiment.attrs["run_name"] == "run"
        json.dumps(dict(experiment.attrs))

    @pytest.mark.parametrize(
        ("key", "value", "match"),
        [
            ("pixel_size", 0, "a positive pixel_size"),
            ("pixel_size", -0.2, "a positive pixel_size"),
            ("pixel_size", True, "a positive pixel_size"),
            ("pixel_size", "0.2125", "a positive pixel_size"),
            ("pixel_size", None, "a positive pixel_size"),
            ("z_step_size", 0, "a positive z_step_size"),
            ("analysis_sw_version", 1, "software version string"),
            ("images", [], "images as a JSON object"),
            ("images", {"morphology_focus_filepath": ""}, "nonempty relative image paths"),
            ("xenium_ranger", "XRrun", "xenium_ranger as a JSON object"),
        ],
    )
    def test_rejects_malformed_keys(self, tmp_path: Path, key: str, value: object, match: str) -> None:
        with pytest.raises(ReaderFormatError, match=match) as caught:
            read_experiment(_json(tmp_path / "experiment.xenium", EXPERIMENT | {key: value}))

        # The software version is checked before the format version is known.
        version = None if key == "analysis_sw_version" else "5.2.0"
        assert caught.value.context == ReaderErrorContext("xenium", "experiment.xenium", version)

    def test_missing_pixel_size(self, tmp_path: Path) -> None:
        experiment = {key: value for key, value in EXPERIMENT.items() if key != "pixel_size"}

        result = read_experiment(_json(tmp_path / "experiment.xenium", experiment))
        assert result.pixel_size is None
        assert "pixel_size" not in result.attrs

    def test_optional_blocks_may_be_absent(self, tmp_path: Path) -> None:
        minimal = {"major_version": 4, "minor_version": 0, "pixel_size": 0.2125, "analysis_sw_version": "R&D"}

        experiment = read_experiment(_json(tmp_path / "experiment.xenium", minimal))

        assert experiment.images == {}
        assert dict(experiment.attrs) == minimal


class TestReadMetrics:
    """metrics_summary.csv is one record with typed metrics and literal extensions."""

    def test_exact_counts_and_literal_extensions(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "metrics_summary.csv")
        path.write_text(
            "num_cells_detected,region_area,id,count,location\n18446744073709551615,0.125,007,1e400,/private\n"
        )
        metrics = read_metrics(path, context=METRICS)
        assert metrics == {"num_cells_detected": 2**64 - 1, "region_area": 0.125, "id": "007", "count": "1e400"}
        json.dumps(metrics, allow_nan=False)

    def test_oversized_summary(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "metrics_summary.csv")
        path.write_bytes(b"a\n" + b"x" * 2**20)
        with pytest.raises(ReaderFormatError, match="at most 1 MiB"):
            read_metrics(path, context=METRICS)

    def test_typed_values_and_missing_fields(self, tmp_path: Path) -> None:
        path = tmp_path / "metrics_summary.csv"
        path.write_text('run_name,num_cells_detected,fraction,empty,label,flag\n"run, 1",7275,0.875,,1e-3x,true\n')

        metrics = read_metrics(ArtifactFile(path), context=METRICS)

        assert metrics == {
            "run_name": "run, 1",
            "num_cells_detected": 7275,
            "fraction": "0.875",
            "empty": None,
            "label": "1e-3x",
            "flag": "true",
        }
        assert isinstance(metrics["num_cells_detected"], int)

    def test_quoted_newlines_and_dates_keep_their_text(self, tmp_path: Path) -> None:
        path = tmp_path / "metrics_summary.csv"
        path.write_text('run_name,date,time,count\n"run\n1",2024-01-01,12:00:00,3\n')

        metrics = read_metrics(ArtifactFile(path), context=METRICS)

        assert metrics == {"run_name": "run\n1", "date": "2024-01-01", "time": "12:00:00", "count": "3"}

    @pytest.mark.parametrize(
        ("payload", "match"),
        [
            (b"region_area\ninf\n", "nonfinite metric"),
            (b"a,b\n1\n", "Expected 2 columns, got 1"),
            (b"a,a\n1,2\n", "repeated column names"),
            (b"a,b\n1,2\n3,4\n", "2 records"),
            (b"a,b\n", "0 records"),
            (b",b\n1,2\n", "empty column name"),
            (b"a\n\xff\n", "invalid UTF8"),
        ],
        ids=["nonfinite", "width", "duplicate", "two-records", "no-record", "empty-name", "utf8"],
    )
    def test_rejects_malformed_tables(self, tmp_path: Path, payload: bytes, match: str) -> None:
        path = tmp_path / "metrics_summary.csv"
        path.write_bytes(payload)

        with pytest.raises(ReaderFormatError, match=match) as caught:
            read_metrics(ArtifactFile(path), context=METRICS)

        assert caught.value.context == METRICS


class TestReadGenePanel:
    """Gene panels contribute scalar identity and optionally source-specific coverage."""

    @staticmethod
    def _target(category: str, count: object, *, name: str = "A") -> dict[str, object]:
        return {
            "type": {"descriptor": "gene", "data": {"id": "ENSG001", "name": name}},
            "source": {"category": category},
            "info": {"gene_coverage": count},
        }

    @staticmethod
    def _panel(path: Path, targets: object, *, spec: str = "0.1.0") -> ArtifactFile:
        return _json(path, {"payload": {"panel": {}, "spec_version": spec, "targets": targets}})

    def test_identity_only(self, tmp_path: Path) -> None:
        panel = {
            "metadata": {"sha256_checksum": "0" * 64},
            "payload": {
                "panel": {
                    "identity": {"design_id": "hBreast_v1", "name": "Breast", "version": "1.0.0", "extra": [1]},
                    "num_gene_targets": 280,
                    "species": "Human",
                    "tissue": "Breast",
                },
                "spec_version": "0.1.0",
                "targets": [{"type": {"data": {"name": "GeneA"}}}],
            },
        }

        result = read_gene_panel(_json(tmp_path / "gene_panel.json", panel), include_coverage=False, context=PANEL)

        assert result.identity == {
            "design_id": "hBreast_v1",
            "name": "Breast",
            "version": "1.0.0",
            "num_gene_targets": 280,
            "species": "Human",
            "tissue": "Breast",
            "spec_version": "0.1.0",
        }
        assert not result.coverage

    def test_boosted_targets_are_matched_by_id_name_and_source(self, tmp_path: Path) -> None:
        targets = [
            self._target("current", 8),
            {"type": {"descriptor": "negative_control"}},
            self._target("current", 0, name="Different name"),
            self._target("base", 4),
        ]
        result = read_gene_panel(
            self._panel(tmp_path / "gene_panel.json", targets), include_coverage=True, context=PANEL
        )

        assert result.coverage == {
            ("ENSG001", "A"): GeneCoverage(base=4, current=8),
            ("ENSG001", "Different name"): GeneCoverage(current=0),
        }

    def test_unknown_spec_keeps_identity(self, tmp_path: Path) -> None:
        result = read_gene_panel(
            self._panel(tmp_path / "gene_panel.json", None, spec="future"), include_coverage=True, context=PANEL
        )
        assert result.identity == {"spec_version": "future"}
        assert not result.coverage

    def test_missing_targets_keeps_identity(self, tmp_path: Path) -> None:
        path = _json(tmp_path / "gene_panel.json", {"payload": {"panel": {}, "spec_version": "0.1.0"}})
        result = read_gene_panel(path, include_coverage=True, context=PANEL)
        assert result.identity == {"spec_version": "0.1.0"}
        assert not result.coverage

    @pytest.mark.parametrize(
        ("targets", "message"),
        [
            (None, "payload.targets as a list"),
            (["record"], "target as a JSON object"),
            ([{"type": {"descriptor": "gene"}}], "gene target.type.data as a JSON object"),
        ],
    )
    def test_invalid_target_structure(self, tmp_path: Path, targets: object, message: str) -> None:
        with pytest.raises(ReaderFormatError, match=message):
            read_gene_panel(self._panel(tmp_path / "gene_panel.json", targets), include_coverage=True, context=PANEL)

    @pytest.mark.parametrize(("category", "coverage"), [("other", 1), ("base", -1), ("current", True), ("", 2**64)])
    def test_invalid_coverage_record(self, tmp_path: Path, category: str, coverage: object) -> None:
        with pytest.raises(ReaderFormatError, match="uint64 gene_coverage"):
            read_gene_panel(
                self._panel(tmp_path / "gene_panel.json", [self._target(category, coverage)]),
                include_coverage=True,
                context=PANEL,
            )

    @pytest.mark.parametrize("category", ["base", "current"])
    def test_duplicate_within_one_source(self, tmp_path: Path, category: str) -> None:
        with pytest.raises(ReaderFormatError, match=f"duplicate {category} coverage"):
            read_gene_panel(
                self._panel(tmp_path / "gene_panel.json", [self._target(category, 4), self._target(category, 8)]),
                include_coverage=True,
                context=PANEL,
            )

    def test_requires_payload_panel(self, tmp_path: Path) -> None:
        with pytest.raises(ReaderFormatError, match=r"payload\.panel as a JSON object"):
            read_gene_panel(
                _json(tmp_path / "gene_panel.json", {"payload": {"panel": []}}), include_coverage=True, context=PANEL
            )


class TestReadProteinPanel:
    """The protein panel maps each public ID to exactly one target."""

    @staticmethod
    def _panel(targets: list[object] | str) -> dict[str, object]:
        return {
            "payload": {
                "panel": {
                    "identity": {"design_id": "protein-panel", "name": "protein-panel"},
                    "num_targets": len(targets),
                    "panel_type": "PANEL_TYPE_PROTEIN",
                    "spec_version": "1.0.0",
                    "targets": targets,
                }
            }
        }

    def test_one_to_one_targets_and_identity(self, tmp_path: Path) -> None:
        target = {
            "public_id": "TXP000019",
            "short_name": "PD-1",
            "long_name": "PD 1",
            "clone": "n/a",
            "codeword_index": 16,
        }

        panel = read_protein_panel(_json(tmp_path / "protein_panel.json", self._panel([target])), context=PANEL)

        assert panel.targets["TXP000019"].long_name == "PD 1"
        assert panel.targets["TXP000019"].codeword_index == 16
        assert panel.identity == {
            "design_id": "protein-panel",
            "name": "protein-panel",
            "num_targets": 1,
            "panel_type": "PANEL_TYPE_PROTEIN",
            "spec_version": "1.0.0",
        }

    @pytest.mark.parametrize("value", [0, 2**63 + 1, 2**64 - 1])
    def test_codeword_index_unsigned_range(self, tmp_path: Path, value: int) -> None:
        target = {"public_id": "TXP1", "long_name": "a", "clone": "c", "codeword_index": value}
        panel = read_protein_panel(_json(tmp_path / "protein_panel.json", self._panel([target])), context=PANEL)
        assert panel.targets["TXP1"].codeword_index == value

    @pytest.mark.parametrize("value", [-1, 2**64, True])
    def test_codeword_index_rejects_invalid_domain(self, tmp_path: Path, value: int) -> None:
        target = {"public_id": "TXP1", "long_name": "a", "clone": "c", "codeword_index": value}
        with pytest.raises(ReaderFormatError, match="uint64 codeword_index"):
            read_protein_panel(_json(tmp_path / "protein_panel.json", self._panel([target])), context=PANEL)

    @pytest.mark.parametrize(
        ("targets", "match"),
        [
            ("none", "targets as a list"),
            ([{"public_id": "TXP1", "long_name": "a", "clone": "c", "codeword_index": "16"}], "uint64 codeword_index"),
            (
                [
                    {"public_id": "TXP1", "long_name": "a", "clone": "c", "codeword_index": 1},
                    {"public_id": "TXP1", "long_name": "b", "clone": "c", "codeword_index": 2},
                ],
                "duplicate public_id",
            ),
        ],
        ids=["not-a-list", "codeword", "duplicate"],
    )
    def test_rejects_malformed_targets(self, tmp_path: Path, targets: list[object] | str, match: str) -> None:
        with pytest.raises(ReaderFormatError, match=match):
            read_protein_panel(_json(tmp_path / "protein_panel.json", self._panel(targets)), context=PANEL)
