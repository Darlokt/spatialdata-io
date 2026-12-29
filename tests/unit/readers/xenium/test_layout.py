"""One discovery resolves only the artifacts that the selected products need."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from spatialdata_io.readers._explorer.alignment import AlignmentPair
from spatialdata_io.readers._utils.counts.mtx import MtxFiles
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.xenium._layout import (
    AnalysisArchive,
    AnalysisDirectory,
    Element,
    H5Counts,
    MorphologyImage,
    MtxArchive,
    PointsSource,
    TableSource,
    discover_layout,
)
from tests.integration.readers.xenium import _fixtures as fx

if TYPE_CHECKING:
    from pathlib import Path

NOTHING = frozenset()


def _experiment(root: Path, **changes: object) -> None:
    path = root / "experiment.xenium"
    path.write_text(json.dumps(json.loads(path.read_text()) | changes))


def _table(root: Path, *, analysis: bool = False) -> TableSource:
    layout = discover_layout(root, frozenset({"table"}), analysis=analysis)
    assert isinstance(layout.expression, TableSource)
    return layout.expression


class TestDiscoverLayout:
    """One discovery resolves every selected artifact of a family deterministically."""

    @pytest.mark.parametrize(
        ("profile", "family", "version"),
        [
            (fx.XOA_1_0, "integer_ids", None),
            (fx.XOA_1_3, "hex_ids", "2.0"),
            (fx.XOA_1_9, "hex_ids", "3.0.0"),
            (fx.XOA_2_0, "polygon_sets", "4.0.0"),
            (fx.FORMAT_6_1, "polygon_sets", "6.1.0"),
        ],
    )
    def test_families_and_complete_selection(
        self, tmp_path: Path, profile: fx.Profile, family: str, version: str | None
    ) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, profile)

        layout = discover_layout(tmp_path, None)

        assert layout.experiment.family == family
        assert layout.experiment.version == version
        assert layout.cells_store == tmp_path / "cells.zarr.zip"
        assert isinstance(layout.expression, TableSource)
        assert layout.expression.cells.kind == "parquet"
        assert layout.expression.transcripts is not None
        assert layout.expression.transcripts.file.name == "transcripts.parquet"
        assert isinstance(layout.expression.matrix, H5Counts)
        assert layout.focus is not None
        assert layout.focus.entry == tmp_path / bundle.focus_entry
        assert layout.metrics == tmp_path / "metrics_summary.csv"
        assert layout.gene_panel == tmp_path / "gene_panel.json"
        assert layout.protein_panel is None
        assert layout.aligned == ()

    def test_unselected_products_are_never_touched(self, tmp_path: Path) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(cells_store=False, images=False, transcripts=None))
        for name in (
            "cells.parquet",
            "cell_boundaries.parquet",
            "nucleus_boundaries.parquet",
            "cell_feature_matrix.h5",
        ):
            (tmp_path / name).unlink()

        layout = discover_layout(tmp_path, NOTHING)

        assert (layout.cells_store, layout.circle_cells, layout.expression, layout.focus) == (None, None, None, None)

    def test_store_required_for_labels_and_optional_otherwise(self, tmp_path: Path) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(cells_store=False))
        tables_only: frozenset[Element] = frozenset({"table", "cell_boundaries"})

        assert discover_layout(tmp_path, tables_only).cells_store is None
        with pytest.raises(FileNotFoundError) as caught:
            discover_layout(tmp_path, frozenset({"nucleus_labels"}))
        assert caught.value.filename == str(tmp_path / "cells.zarr.zip")

    def test_csv_twins(self, tmp_path: Path) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(tables="csv_gz"))
        selection: frozenset[Element] = frozenset({"table", "cell_boundaries", "nucleus_boundaries"})

        layout = discover_layout(tmp_path, selection)

        assert isinstance(layout.expression, TableSource)
        assert (layout.expression.cells.file.name, layout.expression.cells.kind) == ("cells.csv.gz", "csv_gz")
        assert layout.nucleus_boundaries is not None
        assert layout.nucleus_boundaries.kind == "csv_gz"

        # A parquet file always wins over its twins.
        fx.write_xenium_bundle(tmp_path, fx.XOA_3_0)
        cells = discover_layout(tmp_path, selection).expression
        assert isinstance(cells, TableSource)
        assert cells.cells.kind == "parquet"

    def test_ambiguous_and_missing_twins(self, tmp_path: Path) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(tables="csv_gz"))
        (tmp_path / "cells.csv").write_bytes(b"cell_id\n")

        with pytest.raises(ReaderFormatError, match=r"both cells.csv and cells.csv.gz") as caught:
            discover_layout(tmp_path, frozenset({"table"}))
        assert any("xenium" in note and "5.0.0" in note and str(tmp_path) in note for note in caught.value.__notes__)

        (tmp_path / "cells.csv").unlink()
        (tmp_path / "cells.csv.gz").unlink()
        with pytest.raises(FileNotFoundError) as caught:
            discover_layout(tmp_path, frozenset({"table"}))
        assert caught.value.filename == str(tmp_path / "cells.parquet")

    def test_transcript_sources(self, tmp_path: Path) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(transcripts="csv"))
        selection: frozenset[Element] = frozenset({"transcripts"})

        layout = discover_layout(tmp_path, selection)
        assert isinstance(layout.expression, PointsSource)
        assert layout.expression.transcripts.kind == "csv"
        assert isinstance(layout.expression.matrix, H5Counts)

        (tmp_path / "transcripts.csv").rename(tmp_path / "transcripts.csv.gz")
        compressed = discover_layout(tmp_path, selection)
        assert isinstance(compressed.expression, PointsSource)
        assert compressed.expression.transcripts.kind == "csv_gz"

        (tmp_path / "transcripts.csv.gz").unlink()
        with pytest.raises(FileNotFoundError) as caught:
            discover_layout(tmp_path, selection)
        assert caught.value.filename == str(tmp_path / "transcripts.parquet")

    def test_transcripts_require_the_count_vocabulary_without_a_table(self, tmp_path: Path) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_3_0)
        (tmp_path / "cell_feature_matrix.h5").unlink()

        with pytest.raises(FileNotFoundError) as caught:
            discover_layout(tmp_path, frozenset({"transcripts"}))
        assert caught.value.filename == str(tmp_path / "cell_feature_matrix.h5")

    def test_count_sources(self, tmp_path: Path) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(counts=("h5", "mtx", "mtx_archive")))

        assert isinstance(_table(tmp_path).matrix, H5Counts)
        (tmp_path / "cell_feature_matrix.h5").unlink()
        assert isinstance(_table(tmp_path).matrix, MtxFiles)
        (tmp_path / "cell_feature_matrix" / "matrix.mtx.gz").unlink()
        with pytest.raises(FileNotFoundError) as caught:
            _table(tmp_path)
        assert caught.value.filename == str(tmp_path / "cell_feature_matrix/matrix.mtx.gz")
        for path in (tmp_path / "cell_feature_matrix").iterdir():
            path.unlink()
        (tmp_path / "cell_feature_matrix").rmdir()
        assert isinstance(_table(tmp_path).matrix, MtxArchive)
        (tmp_path / "cell_feature_matrix.tar.gz").unlink()
        with pytest.raises(FileNotFoundError) as caught:
            _table(tmp_path)
        assert caught.value.filename == str(tmp_path / "cell_feature_matrix.h5")

    def test_focus_set_lists_every_ome_tiff_beside_the_entry(self, tmp_path: Path) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_2_0)
        (tmp_path / "morphology_focus" / "._morphology_focus_0000.ome.tif").write_bytes(b"AppleDouble")
        (tmp_path / "morphology_focus" / "notes.txt").write_text("not an image")

        layout = discover_layout(tmp_path, frozenset({"morphology_focus"}))

        assert layout.focus is not None
        assert layout.focus.entry == tmp_path / "morphology_focus" / "morphology_focus_0000.ome.tif"
        assert layout.focus.name == "morphology_focus_0000.ome.tif"
        assert layout.focus.members == {f"morphology_focus_{i:04d}.ome.tif" for i in range(4)}

    def test_focus_set_members_must_be_files(self, tmp_path: Path) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_2_0)
        (tmp_path / "morphology_focus" / "morphology_focus_0004.ome.tif").mkdir()

        with pytest.raises(IsADirectoryError) as caught:
            discover_layout(tmp_path, frozenset({"morphology_focus"}))
        assert caught.value.filename == str(tmp_path / "morphology_focus/morphology_focus_0004.ome.tif")

    def test_image_entries(self, tmp_path: Path) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_2_0)

        with pytest.raises(ReaderFormatError, match=r"XOA 2\.0\+ bundles have no maximum-intensity projection"):
            discover_layout(tmp_path, frozenset({"morphology_mip"}))

        _experiment(tmp_path, images={})
        with pytest.raises(ReaderFormatError, match=r"images\.morphology_focus_filepath"):
            discover_layout(tmp_path, frozenset({"morphology_focus"}))

        _experiment(tmp_path, images={"morphology_focus_filepath": "../outside.ome.tif"})
        with pytest.raises(ReaderFormatError, match="contained by dataset root"):
            discover_layout(tmp_path, frozenset({"morphology_focus"}))

    def test_mip_of_single_file_bundles(self, tmp_path: Path) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_1_9)

        layout = discover_layout(tmp_path, frozenset({"morphology_mip"}))

        mip = tmp_path / "morphology_mip.ome.tif"
        assert layout.mip == MorphologyImage(ArtifactFile(mip), mip.name, frozenset({mip.name}))

    def test_errors_name_the_detected_format_version(self, tmp_path: Path) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_2_0)

        with pytest.raises(ReaderFormatError, match=r"4\.0\.0"):
            discover_layout(tmp_path, frozenset({"morphology_mip"}))

    def test_aligned_images(self, tmp_path: Path) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_2_0, fx.Options(aligned=("he", "if")))
        selection: frozenset[Element] = frozenset({"he_image", "if_image"})

        layout = discover_layout(tmp_path, selection)

        assert [(image.name, image.file.name) for image in layout.aligned] == [
            ("he_image", "synthetic_he_image.ome.tif"),
            ("if_image", "synthetic_if_image.ome.tif"),
        ]
        assert layout.aligned[0].alignment == tmp_path / "synthetic_he_imagealignment.csv"
        assert layout.aligned[1].alignment is None

        (tmp_path / "other_he_image.ome.tif").write_bytes((tmp_path / "synthetic_he_image.ome.tif").read_bytes())
        with pytest.raises(ReaderFormatError, match="2 HE images"):
            discover_layout(tmp_path, selection)

    def test_aligned_images_ignore_appledouble_and_other_samples_keypoints(self, tmp_path: Path) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_2_0, fx.Options(aligned=("he",)))
        (tmp_path / "synthetic_he_imagealignment.csv").unlink()
        for name in ("._synthetic_he_image.ome.tif", "._synthetic_keypoints.csv", "other_keypoints.csv"):
            (tmp_path / name).touch()

        layout = discover_layout(tmp_path, frozenset({"he_image"}))

        assert [(image.file.name, image.alignment) for image in layout.aligned] == [
            ("synthetic_he_image.ome.tif", None)
        ]

    @pytest.mark.parametrize("with_he", [False, True])
    def test_explicit_he_fit_requires_image_and_matching_keypoints(self, tmp_path: Path, *, with_he: bool) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_2_0, fx.Options(aligned=("he", "if") if with_he else ("if",)))
        (tmp_path / "other_keypoints.csv").touch()
        message = "no matching H&E keypoints" if with_he else "no H&E image"

        with pytest.raises(ReaderFormatError, match=message):
            discover_layout(tmp_path, None, he_alignment="affine")

    @pytest.mark.parametrize("conflict", ["matrices", "keypoint files"])
    def test_auto_rejects_competing_he_sidecars(self, tmp_path: Path, conflict: str) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_2_0, fx.Options(aligned=("he",)))
        canonical = tmp_path / "synthetic_he_imagealignment.csv"
        if conflict == "matrices":
            canonical.write_text("1,0,0\n0,1,0\n0,0,1\n")
            second = tmp_path / "synthetic_he_alignment.csv"
        else:
            canonical.write_text("fixedX,fixedY,alignmentX,alignmentY\n")
            second = tmp_path / "synthetic_keypoints.csv"
        second.write_bytes(canonical.read_bytes())

        with pytest.raises(ReaderFormatError, match=f"competing H&E (alignment )?{conflict}") as caught:
            discover_layout(tmp_path, frozenset({"he_image"}))

        assert canonical.name in str(caught.value)
        assert second.name in str(caught.value)

    def test_auto_pairs_preview_matrix_with_landmarks_under_the_matrix_name(self, tmp_path: Path) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_2_0, fx.Options(aligned=("he",)))
        points = tmp_path / "synthetic_he_imagealignment.csv"
        matrix = points.rename(tmp_path / "synthetic_he_alignment.csv")
        points.write_text("fixedX,fixedY,alignmentX,alignmentY\n")

        layout = discover_layout(tmp_path, frozenset({"he_image"}))

        assert layout.aligned[0].alignment == AlignmentPair(ArtifactFile(matrix), ArtifactFile(points))

    def test_analysis_sources(self, tmp_path: Path) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(analysis="archive"))

        assert isinstance(_table(tmp_path, analysis=True).analysis, AnalysisArchive)
        fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(analysis="directory"))
        assert isinstance(_table(tmp_path, analysis=True).analysis, AnalysisDirectory)

    def test_missing_root_and_experiment(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            discover_layout(tmp_path / "missing", NOTHING)
        with pytest.raises(FileNotFoundError) as caught:
            discover_layout(tmp_path, NOTHING)
        assert caught.value.filename == str(tmp_path / "experiment.xenium")
        (tmp_path / "file").write_text("")
        with pytest.raises(NotADirectoryError):
            discover_layout(tmp_path / "file", NOTHING)
