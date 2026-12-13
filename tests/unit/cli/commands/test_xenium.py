"""Xenium CLI translation of named selections into reader arguments."""

from __future__ import annotations

from typing import TYPE_CHECKING

from spatialdata_io._cli.commands.xenium import xenium_command

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import CliRunner
    from pytest_mock import MockerFixture


class TestXeniumCommand:
    """Keep explicit product selection aligned with the reader signature."""

    def test_repeated_values_and_explicit_unlinked_table(
        self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture
    ) -> None:
        reader = mocker.patch("spatialdata_io.readers.xenium.xenium")
        arguments = [
            "-i",
            str(tmp_path),
            "-o",
            str(tmp_path / "output.zarr"),
            "--transcripts-source",
            "explorer",
            "--elements",
            "transcripts",
            "--feature-types",
            "Protein Expression",
            "--feature-types",
            "Gene Expression",
            "--table-target",
            "none",
            "--elements",
            "cell_circles",
            "--elements",
            "table",
            "--analysis",
            "--invalid-geometries",
            "drop",
        ]

        result = runner.invoke(xenium_command, arguments)

        assert result.exit_code == 0, result.output
        options = reader.call_args.kwargs
        assert options["elements"] == ("transcripts", "cell_circles", "table")
        assert options["transcripts_source"] == "explorer"
        assert options["analysis"] is True
        assert options["feature_types"] == ("Protein Expression", "Gene Expression")
        assert options["table_target"] is None
        assert options["invalid_geometries"] == "drop"
