"""CLI selectors for native Atera products."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from spatialdata_io._cli import cli

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import CliRunner
    from pytest_mock import MockerFixture


class TestAteraCommand:
    def test_feature_and_level_selections(self, tmp_path: Path, mocker: MockerFixture, runner: CliRunner) -> None:
        reader = mocker.patch("spatialdata_io.readers.atera.atera")
        result = runner.invoke(
            cli,
            [
                "atera",
                "-i",
                str(tmp_path),
                "-o",
                str(tmp_path / "out.zarr"),
                "--include-table",
                "--table-target",
                "none",
                "--feature-types",
                "all",
                "--table-bbox",
                "0.5",
                "2",
                "3",
                "4",
                "--include-aligned-images",
                "--he-alignment",
                "affine",
                "--no-include-cell-labels",
                "--morphology-level",
                "none",
                "--morphology-3d-level",
                "3",
                "--scale-factors",
                "2",
                "--scale-factors",
                "3",
                "--chunks",
                "1",
                "--chunks",
                "2",
                "--chunks",
                "64",
                "--chunks",
                "128",
                "--include-transcripts",
                "--transcript-features",
                "B",
                "--transcript-features",
                "A",
            ],
        )
        assert result.exit_code == 0, result.output
        reader.assert_called_once_with(
            tmp_path,
            include_table=True,
            table_target=None,
            feature_types="all",
            feature_ids=None,
            table_cell_ids=None,
            table_bbox=(0.5, 2.0, 3.0, 4.0),
            cell_boundary_level=None,
            cell_boundary_bbox=None,
            include_cell_labels=False,
            include_nucleus_labels=False,
            include_cell_boundaries=False,
            include_nucleus_boundaries=False,
            invalid_geometries="keep",
            include_transcripts=True,
            transcript_features=("B", "A"),
            morphology_level=None,
            morphology_3d_level=3,
            include_aligned_images=True,
            he_alignment="affine",
            scale_factors=(2, 3),
            chunks=(1, 2, 64, 128),
            path_policy="strict",
        )
        reader.return_value.write.assert_called_once_with(
            tmp_path / "out.zarr", raster_compressor=None, shapes_geometry_encoding=None
        )

    @pytest.mark.parametrize("value", ["-1", "2.5", "other"])
    def test_rejects_bad_level(self, tmp_path: Path, runner: CliRunner, value: str) -> None:
        result = runner.invoke(
            cli, ["atera", "-i", str(tmp_path), "-o", str(tmp_path / "out.zarr"), "--morphology-level", value]
        )
        assert result.exit_code == 2
        assert "--morphology-level" in result.output

    def test_scale_factors_must_downsample(self, tmp_path: Path, runner: CliRunner) -> None:
        result = runner.invoke(
            cli, ["atera", "-i", str(tmp_path), "-o", str(tmp_path / "out.zarr"), "--scale-factors", "1"]
        )
        assert result.exit_code == 2
        assert "--scale-factors" in result.output
