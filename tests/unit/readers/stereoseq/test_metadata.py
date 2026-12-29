"""Selected GEF declaration checks and calibration-only inspection."""

from __future__ import annotations

import errno
from traceback import format_exception_only
from typing import TYPE_CHECKING

import h5py
import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.stereoseq._metadata import image_pitch, inspect_cells, inspect_square, reconcile_counts
from tests.integration.readers.stereoseq._fixtures import write_cell_gef, write_square_gef

if TYPE_CHECKING:
    from pathlib import Path


def test_missing_gef_reports_the_source(tmp_path: Path) -> None:
    path = ArtifactFile(tmp_path / "missing.gef")
    with pytest.raises(FileNotFoundError) as caught:
        inspect_square(path, (1,))

    assert caught.value.errno == errno.ENOENT
    diagnostic = "".join(format_exception_only(caught.value))
    assert "stereoseq" in diagnostic
    assert str(path) in diagnostic


class TestInspectCells:
    def test_declared_population_and_schema_errors_name_the_version(self, tmp_path: Path) -> None:
        path = ArtifactFile(write_cell_gef(tmp_path / "s.cellbin.gef"))
        with h5py.File(path, "r+") as data:
            data.attrs["bin_type"] = "Bin"
        with pytest.raises(ReaderFormatError, match="CellBin"):
            inspect_cells(path, "cells")
        with h5py.File(path, "r+") as data:
            data.attrs["bin_type"] = "CellBin"
            del data["cellBin/cellExp"]
        with pytest.raises(ReaderFormatError, match="cellExp") as caught:
            inspect_cells(path, "cells")
        diagnostic = "".join(format_exception_only(caught.value))
        assert "gef-2" in diagnostic
        assert str(path) in diagnostic

    def test_version_annotation_preserves_attribute_decode_failure(self, tmp_path: Path) -> None:
        path = ArtifactFile(write_cell_gef(tmp_path / "s.cellbin.gef"))
        with h5py.File(path, "r+") as data:
            data.attrs["bin_type"] = b"\xff"

        with pytest.raises(ReaderFormatError, match="bin_type") as caught:
            inspect_cells(path, "cells")

        assert isinstance(caught.value.__cause__, UnicodeEncodeError)
        assert caught.value.__cause__.object == "\udcff"
        assert any("gef-2" in note for note in caught.value.__notes__)


class TestInspectSquare:
    def test_real_group_names_and_selected_grid_agreement(self, tmp_path: Path) -> None:
        path = ArtifactFile(write_square_gef(tmp_path / "s.gef"))
        with h5py.File(path, "r+") as data:
            data.move("geneExp/bin1", "geneExp/bin001")
            data["geneExp/bin50/expression"].attrs["minX"] = 100
        assert inspect_square(path, (1,)).bins[0].group == "bin001"
        with pytest.raises(ReaderFormatError, match="inconsistent grid"):
            inspect_square(path, "all")


class TestImagePitch:
    def test_calibration_needs_only_consistent_pitch(self, tmp_path: Path) -> None:
        path = ArtifactFile(write_square_gef(tmp_path / "s.gef"))
        with h5py.File(path, "r+") as data:
            del data["geneExp/bin1/gene"]
        assert image_pitch(path, dataset_id="s", cell=False) == 500
        with h5py.File(path, "r+") as data:
            data["geneExp/bin50/expression"].attrs["resolution"] = 715
        with pytest.raises(ReaderFormatError, match="conflicting pitches"):
            image_pitch(path, dataset_id="s", cell=False)


class TestReconcileCounts:
    def test_only_a_common_version_is_recorded(self, tmp_path: Path) -> None:
        path = ArtifactFile(write_cell_gef(tmp_path / "s.cellbin.gef"))
        square = inspect_square(ArtifactFile(write_square_gef(tmp_path / "s.gef", profile="id_and_name")), (1,))
        with pytest.warns(UserWarning, match="different schema versions"):
            assert reconcile_counts((square, inspect_cells(path, "cells"))) == (500, None)
        with h5py.File(path, "r+") as data:
            del data.attrs["version"]
        assert reconcile_counts((square, inspect_cells(path, "cells"))) == (500, None)
