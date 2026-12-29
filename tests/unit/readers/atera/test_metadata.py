"""Bounded manifest decoding and normalized Atera metadata fields."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.atera._metadata import read_manifest
from tests.integration.readers.atera._fixtures import IMAGE_ENTRY, write_manifest

if TYPE_CHECKING:
    from pathlib import Path

    from spatialdata_io.readers.atera._metadata import SpacingField


class TestReadManifest:
    def test_disappearing_manifest_keeps_path_and_reader(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "experiment.spatial")
        with pytest.raises(FileNotFoundError) as raised:
            read_manifest(path)
        assert raised.value.filename == str(path)
        assert any("atera" in note for note in raised.value.__notes__)

    @pytest.mark.parametrize("release", ["/private/run", "atera --key secret", " 1.0", True])
    def test_release_must_be_a_token(self, tmp_path: Path, release: object) -> None:
        path = write_manifest(tmp_path)
        path.write_text(json.dumps({**json.loads(path.read_text()), "analysis_sw_version": release}))
        with pytest.raises(ReaderFormatError, match="release token"):
            read_manifest(ArtifactFile(path))

    def test_literal_release_and_unfamiliar_format_version(self, tmp_path: Path) -> None:
        path = write_manifest(tmp_path)
        data = json.loads(path.read_text())
        data.update(minor_version=12, analysis_sw_version="atera-new-build")
        path.write_text(json.dumps(data))

        manifest = read_manifest(ArtifactFile(path))

        assert manifest.version == "1.12"
        assert manifest.analysis_version == "atera-new-build"

    @pytest.mark.parametrize(
        ("field", "value", "expected"),
        [
            ("major_version", -1, "nonnegative integer"),
            ("minor_version", True, "nonnegative integer"),
            ("chemistry_version", "Xenium v1", "native Atera chemistry"),
            ("analysis_sw_version", 42, "nonempty analysis_sw_version"),
            ("analysis_sw_version", "  ", "nonempty analysis_sw_version"),
        ],
    )
    def test_malformed_identity(self, tmp_path: Path, field: str, value: object, expected: str) -> None:
        path = write_manifest(tmp_path)
        data = json.loads(path.read_text())
        data[field] = value
        path.write_text(json.dumps(data))

        with pytest.raises(ReaderFormatError, match=expected) as error:
            read_manifest(ArtifactFile(path))
        assert any(str(path) in note for note in error.value.__notes__)

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            pytest.param(b"\xff", "UTF-8 JSON", id="invalid-encoding"),
            pytest.param(b" " * (1024**2 + 1), "at most 1048576 bytes", id="over-limit"),
            pytest.param(b'{"a":1,"a":2}', "duplicate", id="duplicate-key"),
        ],
    )
    def test_manifest_boundary(self, tmp_path: Path, raw: bytes, expected: str) -> None:
        path = tmp_path / "experiment.spatial"
        path.write_bytes(raw)
        with pytest.raises(ReaderFormatError, match=expected) as error:
            read_manifest(ArtifactFile(path))
        assert any(str(path) in note for note in error.value.__notes__)

    def test_accepts_exact_byte_limit(self, tmp_path: Path) -> None:
        path = write_manifest(tmp_path)
        path.write_bytes(path.read_bytes().ljust(1024**2))
        assert read_manifest(ArtifactFile(path)).version == "1.2"


class TestRequiredReference:
    def test_keeps_the_declared_text_and_context(self, tmp_path: Path) -> None:
        path = write_manifest(tmp_path)
        manifest = read_manifest(ArtifactFile(path))

        reference, context = manifest.required_reference("images", "morphology_2d_filepath")

        assert reference == IMAGE_ENTRY
        assert context.artifact == "images.morphology_2d_filepath"
        assert context.version == "1.2"

    @pytest.mark.parametrize(
        "explorer",
        [None, {}, {"cells_zarr_filepath": 10}, {"cells_zarr_filepath": " "}, {"cells_zarr_filepath": "cells\x00.zip"}],
    )
    def test_rejects_nontext_or_missing_reference(self, tmp_path: Path, explorer: object) -> None:
        path = write_manifest(tmp_path)
        data = json.loads(path.read_text())
        data["explorer_files"] = explorer
        path.write_text(json.dumps(data))
        manifest = read_manifest(ArtifactFile(path))

        reason = "manifest object" if explorer is None else "nonempty native artifact path"
        with pytest.raises(ReaderFormatError, match=reason) as error:
            manifest.required_reference("explorer_files", "cells_zarr_filepath")
        assert any(str(path) in note for note in error.value.__notes__)


class TestCscReference:
    def test_absent_optional_reference(self, tmp_path: Path) -> None:
        path = write_manifest(tmp_path)
        data = json.loads(path.read_text())
        del data["explorer_files"]["cell_feature_viz_zarr_filepath"]
        path.write_text(json.dumps(data))
        assert read_manifest(ArtifactFile(path)).csc_reference() is None

    def test_rejects_malformed_declaration(self, tmp_path: Path) -> None:
        path = write_manifest(tmp_path)
        data = json.loads(path.read_text())
        data["explorer_files"]["cell_feature_viz_zarr_filepath"] = 42
        path.write_text(json.dumps(data))
        with pytest.raises(ReaderFormatError, match="nonempty native artifact path") as error:
            read_manifest(ArtifactFile(path)).csc_reference()
        assert any("cell_feature_viz_zarr_filepath" in note and str(path) in note for note in error.value.__notes__)


class TestSpacing:
    def test_independent_xy_and_z_micrometre_spacing(self, tmp_path: Path) -> None:
        manifest = read_manifest(ArtifactFile(write_manifest(tmp_path)))
        assert manifest.spacing("pixel_size") == 0.25
        assert manifest.spacing("z_step_size") == 3.0

    @pytest.mark.parametrize(("field", "value"), [("pixel_size", 0), ("pixel_size", True), ("z_step_size", None)])
    def test_rejects_invalid_selected_spacing(self, tmp_path: Path, field: SpacingField, value: object) -> None:
        path = write_manifest(tmp_path)
        data = json.loads(path.read_text())
        data[field] = value
        path.write_text(json.dumps(data))
        manifest = read_manifest(ArtifactFile(path))

        with pytest.raises(ReaderFormatError, match="positive finite length in µm"):
            manifest.spacing(field)
