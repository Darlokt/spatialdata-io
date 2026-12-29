"""Reconcile the identities of selected Space Ranger matrices and feature slices."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import h5py
import numpy as np
import pytest

from spatialdata_io import visium_hd
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.visium_hd import _counts, _metadata, _reader
from tests._assertions import json_object
from tests.integration.readers.visium_hd._fixtures import write_bundle

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


_IDENTITY_SOURCES = (
    pytest.param("binned_outputs/square_016um/filtered_feature_bc_matrix.h5", id="bin"),
    pytest.param("segmented_outputs/filtered_feature_cell_matrix.h5", id="cell"),
    pytest.param("binned_outputs/square_002um/raw_feature_bc_matrix.h5", id="raw-nucleus"),
    pytest.param("feature_slice.h5", id="feature-slice"),
)


def _set_library(path: Path, value: str) -> None:
    with h5py.File(path, "r+") as source:
        source.attrs["library_ids"] = np.asarray([value], dtype="S32")


def _set_version(path: Path, value: str | None) -> None:
    with h5py.File(path, "r+") as source:
        if value is None:
            del source.attrs["software_version"]
        else:
            source.attrs["software_version"] = f"spaceranger-{value}"


def _remove_counts(root: Path) -> None:
    for path in root.glob("**/*matrix.h5"):
        path.unlink()


class TestSourceIdentity:
    def test_first_conflict_follows_bin_size_before_segmentation(self, tmp_path: Path) -> None:
        write_bundle(tmp_path)
        _set_library(tmp_path / "binned_outputs/square_002um/filtered_feature_bc_matrix.h5", "native")
        coarse = tmp_path / "binned_outputs/square_008um/filtered_feature_bc_matrix.h5"
        _set_library(coarse, "coarse")
        _set_library(tmp_path / "segmented_outputs/filtered_feature_cell_matrix.h5", "cells")

        with pytest.raises(ReaderFormatError) as error:
            visium_hd(tmp_path, elements="all", bin_sizes=(8, 2))
        assert any(str(coarse) in note for note in error.value.__notes__)
        assert "native" in str(error.value)

    @pytest.mark.parametrize(
        ("relative", "version"),
        [
            ("binned_outputs/square_016um/filtered_feature_bc_matrix.h5", "4.2.0"),
            ("binned_outputs/square_016um/filtered_feature_bc_matrix.h5", "4.0.1"),
            ("feature_slice.h5", "4.0.1"),
        ],
        ids=["newer-bin", "older-bin", "feature-slice"],
    )
    def test_conflicting_versions_precede_calibration(
        self, tmp_path: Path, mocker: MockerFixture, relative: str, version: str
    ) -> None:
        write_bundle(tmp_path, segmented=False)
        conflicting = tmp_path / relative
        _set_version(conflicting, version)
        fit = mocker.patch.object(_reader, "fit_slide_frame", side_effect=AssertionError("identity before fitting"))
        with pytest.raises(ReaderFormatError) as error:
            visium_hd(tmp_path, bin_sizes=(8, 16))
        message = str(error.value)
        assert any(str(conflicting) in note for note in error.value.__notes__)
        assert version in message
        assert "4.1.0" in message
        fit.assert_not_called()

    @pytest.mark.parametrize("relative", _IDENTITY_SOURCES)
    def test_selected_library_conflict_before_calibration(
        self, tmp_path: Path, mocker: MockerFixture, relative: str
    ) -> None:
        write_bundle(tmp_path)
        _set_library(tmp_path / "binned_outputs/square_008um/filtered_feature_bc_matrix.h5", "expected-library")
        conflicting = tmp_path / relative
        _set_library(conflicting, "other-library")
        fit = mocker.patch.object(_reader, "fit_slide_frame", side_effect=AssertionError("identity before fitting"))
        with pytest.raises(ReaderFormatError) as error:
            visium_hd(tmp_path, elements=("bins", "cell_table", "nucleus_table"), bin_sizes=(8, 16))
        message = str(error.value)
        assert any(str(conflicting) in note for note in error.value.__notes__)
        assert "expected-library" in message
        assert "other-library" in message
        fit.assert_not_called()

    @pytest.mark.parametrize("sizes", [(8, 16), (16, 8)])
    @pytest.mark.parametrize("relative", _IDENTITY_SOURCES)
    def test_sole_known_library_is_propagated(self, tmp_path: Path, relative: str, sizes: tuple[int, ...]) -> None:
        write_bundle(tmp_path)
        _set_library(tmp_path / relative, "known-library")
        result = visium_hd(tmp_path, elements=("bins", "cell_table", "nucleus_table"), bin_sizes=sizes)
        dataset = json_object(result.attrs, "spatialdata_io", "dataset")
        assert dataset["library_id"] == "known-library"
        assert json_object(dataset, "source")["spaceranger_version"] == "4.1.0"

    def test_unselected_matrices_do_not_contribute_identity(self, tmp_path: Path) -> None:
        write_bundle(tmp_path)
        selected = tmp_path / "binned_outputs/square_008um/filtered_feature_bc_matrix.h5"
        _set_library(selected, "selected-library")
        for path in tmp_path.glob("**/*matrix.h5"):
            if path != selected:
                _set_version(path, "9.0.0")
                _set_library(path, "unselected-library")
                with h5py.File(path, "r+") as source:
                    source.attrs["version"] = 12
        result = visium_hd(tmp_path, elements=("bins",), bin_sizes=(8,))
        assert set(result.tables) == {"square_008um_table"}
        dataset = json_object(result.attrs, "spatialdata_io", "dataset")
        assert dataset["library_id"] == "selected-library"
        assert json_object(dataset, "source", "count_matrix")["format_versions"] == [2]

    def test_consumed_matrix_versions_are_scoped_by_artifact_kind(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, segmented=False)
        matrix = tmp_path / "binned_outputs/square_008um/filtered_feature_bc_matrix.h5"
        with h5py.File(matrix, "r+") as source:
            source.attrs["version"] = 12
        with h5py.File(tmp_path / "feature_slice.h5", "r+") as source:
            source.attrs["version"] = "12.0.0-rc2"

        with pytest.warns(UserWarning, match="square_008um.*matrix format version 12") as caught:
            result = visium_hd(tmp_path, bin_sizes=(2, 8))
        assert len(caught) == 1

        metadata = json_object(result.attrs, "spatialdata_io", "dataset", "source")
        assert json_object(metadata, "count_matrix")["format_versions"] == [2, 12]
        assert json_object(metadata, "feature_slice")["format_version"] == "12.0.0-rc2"
        assert "format_version" not in json_object(result.attrs, "spatialdata_io")

    @pytest.mark.parametrize("discover", [False, True])
    def test_selected_raw_two_micron_identity_is_read_once(
        self, tmp_path: Path, mocker: MockerFixture, *, discover: bool
    ) -> None:
        write_bundle(tmp_path)
        raw = tmp_path / "binned_outputs/square_002um/raw_feature_bc_matrix.h5"
        _set_library(raw, "raw-library")
        identity = mocker.spy(_metadata, "read_run_metadata")
        decode = mocker.spy(_counts, "read_10x_h5")

        result = visium_hd(
            tmp_path,
            elements="all" if discover else ("bins", "cell_table", "nucleus_table"),
            bin_sizes=(2,),
            bin_counts="raw",
        )
        assert "nucleus_table" in result.tables
        assert json_object(result.attrs, "spatialdata_io", "dataset")["library_id"] == "raw-library"
        paths = [call.args[0] for call in identity.call_args_list]
        assert paths.count(raw) == 1
        assert [call.args[0] for call in decode.call_args_list].count(raw) == 1
        assert set(paths) == {
            raw,
            tmp_path / "segmented_outputs/filtered_feature_cell_matrix.h5",
            tmp_path / "feature_slice.h5",
        }

    @pytest.mark.parametrize("nucleus_only", [False, True], ids=["images", "nucleus-geometry"])
    def test_products_without_count_files(self, tmp_path: Path, *, nucleus_only: bool) -> None:
        write_bundle(tmp_path, segmented=nucleus_only, images=not nucleus_only)
        _remove_counts(tmp_path)
        _set_library(tmp_path / "feature_slice.h5", "feature-library")
        result = visium_hd(
            tmp_path,
            elements=("nucleus_boundaries",) if nucleus_only else ("hires_image", "lowres_image", "cytassist_image"),
        )
        assert not result.tables
        assert set(result.shapes) == ({"nucleus_boundaries"} if nucleus_only else set())
        assert set(result.images) == (set() if nucleus_only else {"hires_image", "lowres_image", "cytassist_image"})
        dataset = json_object(result.attrs, "spatialdata_io", "dataset")
        assert dataset["library_id"] == "feature-library"
        assert "bin_geometry" not in dataset
        metadata = json_object(dataset, "source")
        assert metadata["spaceranger_version"] == "4.1.0"
        assert "count_matrix" not in metadata
        assert json_object(metadata, "feature_slice")["format_version"] == "0.1.0"

    def test_source_without_version_takes_no_part_in_agreement(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, segmented=False)
        _set_version(tmp_path / "feature_slice.h5", None)
        result = visium_hd(tmp_path, bin_sizes=(8,))
        metadata = json_object(result.attrs, "spatialdata_io", "dataset", "source")
        assert metadata["spaceranger_version"] == "4.1.0"
        assert json_object(metadata, "feature_slice")["format_version"] == "0.1.0"

    def test_count_free_feature_without_version_omits_producer(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, segmented=False, images=True)
        _remove_counts(tmp_path)
        _set_version(tmp_path / "feature_slice.h5", None)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*untested")
            result = visium_hd(tmp_path, elements=("hires_image", "lowres_image"))
        assert set(result.images) == {"hires_image", "lowres_image"}
        provenance = json_object(result.attrs, "spatialdata_io")
        assert provenance["reader"] == "visium_hd"
        assert "format_version" not in provenance
        metadata = json_object(provenance, "dataset", "source")
        assert "spaceranger_version" not in metadata
        assert "spaceranger_version_labels" not in metadata
        assert json_object(metadata, "feature_slice")["format_version"] == "0.1.0"

    @pytest.mark.parametrize("unused_counts", [False, True], ids=["no-count-files", "unused-count-files"])
    def test_count_free_read_requires_feature_identity(self, tmp_path: Path, *, unused_counts: bool) -> None:
        write_bundle(tmp_path, segmented=False, images=True)
        if not unused_counts:
            _remove_counts(tmp_path)
        (tmp_path / "feature_slice.h5").unlink()
        with pytest.raises(FileNotFoundError) as caught:
            visium_hd(tmp_path, elements=("hires_image", "lowres_image"))
        assert caught.value.filename == str(tmp_path / "feature_slice.h5")

    @pytest.mark.parametrize(("version", "segmented"), [("4.2.0", True), ("9.0.0-rc1+vendor", False), ("dev", True)])
    def test_later_or_opaque_release_reads_by_artifacts(self, tmp_path: Path, version: str, *, segmented: bool) -> None:
        write_bundle(tmp_path, version=version, segmented=segmented)
        with h5py.File(tmp_path / "feature_slice.h5", "r+") as source:
            source.attrs["software_version"] = version
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*untested")
            result = visium_hd(tmp_path, elements=("bins", "cell_table", "nucleus_table") if segmented else ("bins",))
        metadata = json_object(result.attrs, "spatialdata_io", "dataset", "source")
        assert metadata["spaceranger_version"] == version
        assert metadata["spaceranger_version_labels"] == sorted([version, f"spaceranger-{version}"])
        assert set(result.tables) == {"square_002um_table", "square_008um_table", "square_016um_table"} | (
            {"cell_table", "nucleus_table"} if segmented else set()
        )

    def test_missing_requested_product_still_fails_without_counts(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, segmented=False, images=True)
        _remove_counts(tmp_path)
        with pytest.raises(FileNotFoundError) as caught:
            visium_hd(tmp_path, elements=("cell_table",))
        assert caught.value.filename == str(tmp_path / "segmented_outputs")
