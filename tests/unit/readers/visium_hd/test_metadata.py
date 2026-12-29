"""Calibration, nullable registration pairs and count identity."""

from __future__ import annotations

import errno
import json
import warnings
from typing import TYPE_CHECKING

import h5py
import numpy as np
import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.visium_hd import _metadata as metadata
from tests.integration.readers.visium_hd._fixtures import HOMOGRAPHY, write_bundle

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


def _source(tmp_path: Path) -> ArtifactFile:
    return ArtifactFile(tmp_path / "feature_slice.h5")


def _replace_metadata(path: ArtifactFile, text: str) -> None:
    with h5py.File(path, "r+") as handle:
        handle.attrs["metadata_json"] = text


class TestReadFeatureSliceMetadata:
    """Verify read source metadata contracts."""

    def test_independent_homogeneous_scales(self, tmp_path: Path) -> None:
        write_bundle(tmp_path)
        path = _source(tmp_path)
        with h5py.File(path, "r") as handle:
            values = json.loads(handle.attrs["metadata_json"])
        matrices = values["transform_matrices"]
        # The forward and inverse representatives can have independent scales.
        for key in ("spot_colrow_to_microscope_colrow", "microscope_colrow_to_spot_colrow"):
            matrices[key] = (np.array(matrices[key]) * 1e160).tolist()
        _replace_metadata(path, json.dumps(values))
        actual = metadata.read_feature_slice_metadata(path)
        assert actual.microscope is not None
        np.testing.assert_allclose(actual.microscope / actual.microscope[2, 2], HOMOGRAPHY)

    @pytest.mark.parametrize("null", [None, "microscope", "cytassist"])
    def test_metadata(self, tmp_path: Path, null: str | None) -> None:
        write_bundle(tmp_path)
        if null is not None:
            with h5py.File(_source(tmp_path), "r+") as handle:
                values = json.loads(handle.attrs["metadata_json"])
                values["transform_matrices"][f"spot_colrow_to_{null}_colrow"] = None
                values["transform_matrices"][f"{null}_colrow_to_spot_colrow"] = None
                handle.attrs["metadata_json"] = json.dumps(values)
        result = metadata.read_feature_slice_metadata(_source(tmp_path))
        assert result.shape == (17, 17)
        assert (result.microscope is None) == (null == "microscope")
        if result.microscope is not None:
            assert not result.microscope.flags.writeable
            np.testing.assert_array_equal(result.microscope, HOMOGRAPHY)
        assert (result.cytassist is None) == (null == "cytassist")
        if result.cytassist is not None:
            assert not result.cytassist.flags.writeable
            np.testing.assert_array_equal(result.cytassist, [[2, 0, 2], [0, 2, 3], [0, 0, 1]])
        with h5py.File(_source(tmp_path), "r+"):
            pass

    @pytest.mark.parametrize("text", ["[]", "{", '{"a":1,"a":2}', '{"a":1e309}', '"string"', "{}", ""])
    def test_bad_json(self, tmp_path: Path, text: str) -> None:
        write_bundle(tmp_path)
        _replace_metadata(_source(tmp_path), text)
        with pytest.raises(ReaderFormatError):
            metadata.read_feature_slice_metadata(_source(tmp_path))

    @pytest.mark.parametrize(
        "mode",
        [
            "nrows",
            "ncols",
            "pitch",
            "unsupported-pitch",
            "matrices",
            "missing",
            "part-null",
            "shape",
            "singular",
            "boolean",
            "text",
            "nonfinite",
            "inverse",
        ],
    )
    def test_bad_contracts(self, tmp_path: Path, mode: str) -> None:
        write_bundle(tmp_path)
        path = _source(tmp_path)
        with h5py.File(path, "r+") as handle:
            values = json.loads(handle.attrs["metadata_json"])
        matrices = values["transform_matrices"]
        key = "spot_colrow_to_microscope_colrow"
        replacements: dict[str, object] = {
            "nrows": True,
            "ncols": 0,
            "pitch": -1,
            "unsupported-pitch": 4,
            "matrices": [],
        }
        keys = {
            "pitch": "spot_pitch",
            "unsupported-pitch": "spot_pitch",
            "matrices": "transform_matrices",
        }
        if mode in replacements:
            values[keys.get(mode, mode)] = replacements[mode]
        elif mode == "missing":
            del matrices[key]
        else:
            matrix_replacements: dict[str, object] = {
                "part-null": None,
                "shape": [1, 2],
                "singular": [0] * 9,
                "boolean": [True, 0, 0, 0, 1, 0, 0, 0, 1],
                "text": ["1", 0, 0, 0, 1, 0, 0, 0, 1],
                "nonfinite": [float("nan")] * 9,
                "inverse": np.eye(3).ravel().tolist(),
            }
            matrices[key] = matrix_replacements[mode]
        _replace_metadata(path, json.dumps(values))
        with pytest.raises(ReaderFormatError):
            metadata.read_feature_slice_metadata(path)

    def test_unconsumed_fields_are_ignored(self, tmp_path: Path) -> None:
        write_bundle(tmp_path)
        path = _source(tmp_path)
        with h5py.File(path, "r") as handle:
            values = json.loads(handle.attrs["metadata_json"])
        del values["sample_id"]
        values["hd_layout_json"] = "not JSON"
        _replace_metadata(path, json.dumps(values))
        result = metadata.read_feature_slice_metadata(path)
        assert result.shape == (17, 17)
        np.testing.assert_array_equal(result.microscope, HOMOGRAPHY)

    @pytest.mark.parametrize("value", [np.bytes_(b"\xff"), b"\xff"], ids=["fixed-length", "variable-length"])
    def test_invalid_utf8(self, tmp_path: Path, value: bytes) -> None:
        write_bundle(tmp_path)
        path = _source(tmp_path)
        with h5py.File(path, "r+") as handle:
            # h5py stores Python bytes as a variable-length string and returns "\udcff".
            handle.attrs["metadata_json"] = value
        with pytest.raises(ReaderFormatError, match="non-UTF-8 bytes in attribute 'metadata_json'"):
            metadata.read_feature_slice_metadata(path)

    def test_missing_attribute_and_io(self, tmp_path: Path) -> None:
        write_bundle(tmp_path)
        path = _source(tmp_path)
        with h5py.File(path, "r+") as handle:
            del handle.attrs["metadata_json"]
        with pytest.raises(ReaderFormatError, match="attribute 'metadata_json' with value type NoneType"):
            metadata.read_feature_slice_metadata(path)
        path.unlink()
        with pytest.raises(FileNotFoundError) as error:
            metadata.read_feature_slice_metadata(path)
        assert error.value.errno == errno.ENOENT


class TestReadRunMetadata:
    """Read run identifiers and version labels from one HDF5 artifact."""

    @pytest.mark.parametrize(
        "version",
        ["spaceranger-3.0.0", "spaceranger-3.1.2", "spaceranger-4.0.1", "4.1.0", "spaceranger-2.1.0", "5.0.0"],
    )
    def test_versions(self, tmp_path: Path, version: str) -> None:
        path = ArtifactFile(tmp_path / "identity.h5")
        with h5py.File(path, "w") as handle:
            handle.attrs["software_version"] = version
            handle.attrs["library_ids"] = np.array([b"sample"])
        result = metadata.read_run_metadata(path)
        assert result.spaceranger_version == version.removeprefix("spaceranger-")
        assert result.spaceranger_version_labels == (version,)
        assert result.library_id == "sample"
        with h5py.File(path, "r+") as handle:
            del handle.attrs["library_ids"]
        assert metadata.read_run_metadata(path).library_id is None

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("spaceranger-4.0.1-rc1", "4.0.1-rc1"),
            ("cellranger-9", "cellranger-9"),
            ("4.1", "4.1"),
            ("dev", "dev"),
            (b"spaceranger-4.1", "4.1"),
            ("spaceranger-", "spaceranger-"),
            (None, None),
        ],
        ids=["release-candidate", "cellranger-major", "major-minor", "dev", "bytes", "literal-prefix", "missing"],
    )
    def test_software_release_labels_are_kept(
        self, tmp_path: Path, value: str | bytes | None, expected: str | None
    ) -> None:
        path = ArtifactFile(tmp_path / "identity.h5")
        with h5py.File(path, "w") as handle:
            if value is not None:
                handle.attrs["software_version"] = value
            handle.attrs["library_ids"] = np.array([b"sample"])
        original = value.decode() if isinstance(value, bytes) else value
        result = metadata.read_run_metadata(path)
        assert result.spaceranger_version == expected
        assert result.spaceranger_version_labels == (() if original is None else (original,))
        assert result.library_id == "sample"

    @pytest.mark.parametrize(
        ("value", "found"),
        [
            (np.bytes_(b"\xff"), "non-UTF-8 bytes in attribute 'software_version'"),
            (b"spaceranger-\xff", "non-UTF-8 bytes in attribute 'software_version'"),
            ("", "empty attribute 'software_version'"),
            (3, "attribute 'software_version' with value type"),
        ],
    )
    def test_malformed_version_text(self, tmp_path: Path, value: object, found: str) -> None:
        path = ArtifactFile(tmp_path / "identity.h5")
        with h5py.File(path, "w") as handle:
            handle.attrs["software_version"] = value
        with pytest.raises(ReaderFormatError) as error:
            metadata.read_run_metadata(path)
        assert any(str(path) in note for note in error.value.__notes__)
        assert found in str(error.value)

    @pytest.mark.parametrize(
        ("value", "found"),
        [
            (np.array([b"one", b"two"]), "2 library IDs"),
            (np.array([], dtype="S1"), "0 library IDs"),
            (np.array([b"run\x00other"]), "NUL in attribute 'library_ids'"),
            (np.array([b"\xff"]), "non-UTF-8 bytes in attribute 'library_ids'"),
            (b"\xff", "non-UTF-8 bytes in attribute 'library_ids'"),
            (np.array([b""]), "empty attribute 'library_ids'"),
        ],
    )
    def test_invalid_library_ids(self, tmp_path: Path, value: object, found: str) -> None:
        path = ArtifactFile(tmp_path / "identity.h5")
        with h5py.File(path, "w") as handle:
            handle.attrs["software_version"] = "4.1.0"
            handle.attrs["library_ids"] = value
        with pytest.raises(ReaderFormatError) as error:
            metadata.read_run_metadata(path)
        assert any("4.1.0" in note for note in error.value.__notes__)
        assert found in str(error.value)

    @pytest.mark.parametrize(
        "value",
        ["sample", b"sample", np.bytes_(b"sample"), np.array(b"sample")],
        ids=["str", "bytes", "numpy-bytes", "zero-dimensional"],
    )
    def test_library_id_storage_forms(self, tmp_path: Path, value: object) -> None:
        path = ArtifactFile(tmp_path / "identity.h5")
        with h5py.File(path, "w") as handle:
            handle.attrs["software_version"] = "4.1.0"
            handle.attrs["library_ids"] = value
        assert metadata.read_run_metadata(path) == metadata.RunMetadata("4.1.0", "sample", ("4.1.0",))

    def test_rejects_malformed_matrix_format_version(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "counts.h5")
        with h5py.File(path, "w") as handle:
            handle.attrs["version"] = -2

        with pytest.raises(ReaderFormatError, match="positive integer matrix format version") as error:
            metadata.read_run_metadata(path)
        assert any(str(path) in note for note in error.value.__notes__)

    def test_feature_slice_version_requires_text(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "feature_slice.h5")
        with h5py.File(path, "w") as handle:
            handle.attrs["version"] = 2

        with pytest.raises(ReaderFormatError, match="attribute 'version'") as error:
            metadata.read_run_metadata(path, feature_slice=True)
        assert any(str(path) in note for note in error.value.__notes__)

    def test_attribute_io_failure_is_attributed_once(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = ArtifactFile(tmp_path / "identity.h5")
        with h5py.File(path, "w") as handle:
            handle.attrs["software_version"] = "4.1.0"
        failure = OSError(errno.EIO, "I/O error", str(path))
        mocker.patch.object(h5py.AttributeManager, "__getitem__", side_effect=failure)

        with pytest.raises(OSError, check=lambda error: error is failure):
            metadata.read_run_metadata(path)

        assert sum("visium_hd count identity" in note for note in failure.__notes__) == 1

    def test_unreadable_file(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "identity.h5")
        with pytest.raises(FileNotFoundError) as error:
            metadata.read_run_metadata(path)
        assert "count identity" in "".join(error.value.__notes__)


class TestReadBinScaleFactors:
    """Validate bin calibration and the order of scale-factor diagnostics."""

    @pytest.mark.parametrize(("spacing", "reason"), [(0, "microns_per_pixel"), (0.5, "finite inverse preview scales")])
    def test_inverse_scale_follows_spacing_and_precedes_diameter(
        self, tmp_path: Path, spacing: float, reason: str
    ) -> None:
        path = ArtifactFile(tmp_path / "scales.json")
        values = {
            "tissue_hires_scalef": 1e-310,
            "tissue_lowres_scalef": 0.25,
            "microns_per_pixel": spacing,
            "spot_diameter_fullres": 0,
            "bin_size_um": 2,
        }
        path.write_text(json.dumps(values))

        with pytest.raises(ReaderFormatError, match=reason):
            metadata.read_bin_scale_factors(path, 2)

    def test_values(self, tmp_path: Path) -> None:
        write_bundle(tmp_path)
        path = ArtifactFile(tmp_path / "binned_outputs/square_002um/spatial/scalefactors_json.json")
        assert metadata.read_bin_scale_factors(path, 2) == metadata.ScaleFactors(
            hires=0.5, lowres=0.25, microns_per_pixel=0.5
        )

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("tissue_hires_scalef", None),
            ("tissue_lowres_scalef", True),
            ("spot_diameter_fullres", "2"),
            ("microns_per_pixel", 0),
            ("bin_size_um", -1),
            ("tissue_hires_scalef", float("inf")),
            ("tissue_lowres_scalef", 5e-324),
        ],
    )
    def test_bad_values(self, tmp_path: Path, field: str, value: object) -> None:
        write_bundle(tmp_path)
        path = ArtifactFile(tmp_path / "binned_outputs/square_002um/spatial/scalefactors_json.json")
        values = json.loads(path.read_text())
        values[field] = value
        path.write_text(json.dumps(values))
        with pytest.raises(ReaderFormatError):
            metadata.read_bin_scale_factors(path, 2)

    def test_missing_bin_size(self, tmp_path: Path) -> None:
        write_bundle(tmp_path)
        path = ArtifactFile(tmp_path / "binned_outputs/square_002um/spatial/scalefactors_json.json")
        values = json.loads(path.read_text())
        del values["bin_size_um"]
        path.write_text(json.dumps(values))
        with pytest.raises(ReaderFormatError, match="bin_size_um"):
            metadata.read_bin_scale_factors(path, 2)

    @pytest.mark.parametrize("mode", ["valid", "size", "diameter"])
    def test_calibration(self, tmp_path: Path, mode: str) -> None:
        write_bundle(tmp_path)
        path = ArtifactFile(tmp_path / "binned_outputs/square_002um/spatial/scalefactors_json.json")
        values = json.loads(path.read_text())
        if mode == "size":
            values["bin_size_um"] = 8
        elif mode == "diameter":
            values["spot_diameter_fullres"] = 9
        path.write_text(json.dumps(values))
        if mode == "valid":
            assert metadata.read_bin_scale_factors(path, 2).microns_per_pixel == 0.5
        else:
            with pytest.raises(ReaderFormatError):
                metadata.read_bin_scale_factors(path, 2)


class TestReconcileRunMetadata:
    """Every consumed source must belong to one coherent producer export."""

    @staticmethod
    def _write(path: ArtifactFile, version: str | None, library_id: str | None) -> None:
        with h5py.File(path, "w") as handle:
            if version is not None:
                handle.attrs["software_version"] = version
            if library_id is not None:
                handle.attrs["library_ids"] = np.array([library_id.encode()])

    @pytest.mark.parametrize("reverse", [False, True])
    def test_missing_ids_and_normalized_versions(self, tmp_path: Path, *, reverse: bool) -> None:
        paths = [ArtifactFile(tmp_path / name) for name in ("feature_slice.h5", "counts.h5")]
        self._write(paths[0], "spaceranger-4.0.1", None)
        self._write(paths[1], "4.0.1", "sample")
        if reverse:
            paths.reverse()
        assert metadata.reconcile_run_metadata(paths) == metadata.RunMetadata(
            "4.0.1", "sample", ("4.0.1", "spaceranger-4.0.1")
        )

    def test_all_missing_ids_and_distinct_path_reads(self, tmp_path: Path, mocker: MockerFixture) -> None:
        paths = [ArtifactFile(tmp_path / name) for name in ("raw.h5", "feature_slice.h5")]
        for path in paths:
            self._write(path, "3.1.2", None)
        spy = mocker.spy(metadata, "read_run_metadata")
        assert metadata.reconcile_run_metadata([paths[0], paths[1], paths[0]]) == metadata.RunMetadata(
            "3.1.2", None, ("3.1.2",)
        )
        assert spy.call_count == 2
        assert [call.args[0] for call in spy.call_args_list] == paths

    @pytest.mark.parametrize("version", ["2.0.0", "4.1.0", "4.0.2", "4.0.1-rc1", "dev"])
    def test_nonfirst_version_conflict(self, tmp_path: Path, version: str) -> None:
        paths = [ArtifactFile(tmp_path / name) for name in ("first.h5", "second.h5")]
        self._write(paths[0], "4.0.1", "sample")
        self._write(paths[1], version, "sample")
        with pytest.raises(ReaderFormatError) as caught:
            metadata.reconcile_run_metadata(paths)
        assert any(str(paths[1]) in note for note in caught.value.__notes__)
        assert any(version in note for note in caught.value.__notes__)

    def test_known_library_conflict_after_unknown(self, tmp_path: Path) -> None:
        paths = [ArtifactFile(tmp_path / name) for name in ("unknown.h5", "first.h5", "second.h5")]
        for path, library_id in zip(paths, (None, "sample", "other"), strict=True):
            self._write(path, "4.0.1", library_id)
        with pytest.raises(ReaderFormatError) as caught:
            metadata.reconcile_run_metadata(paths)
        assert any(str(paths[2]) in note for note in caught.value.__notes__)
        assert any("4.0.1" in note for note in caught.value.__notes__)
        assert "sample" in str(caught.value)
        assert "other" in str(caught.value)

    def test_empty_sources(self) -> None:
        with pytest.raises(ReaderFormatError, match="identity-bearing"):
            metadata.reconcile_run_metadata([])

    @pytest.mark.parametrize("position", [0, 1, 2])
    def test_sources_without_version_do_not_constrain(self, tmp_path: Path, position: int) -> None:
        versions: list[str | None] = ["spaceranger-4.1.0", "4.1.0"]
        versions.insert(position, None)
        paths = [ArtifactFile(tmp_path / f"{index}.h5") for index in range(3)]
        for path, version in zip(paths, versions, strict=True):
            self._write(path, version, None)
        assert metadata.reconcile_run_metadata(paths) == metadata.RunMetadata(
            "4.1.0", None, ("4.1.0", "spaceranger-4.1.0")
        )

    def test_no_source_with_version(self, tmp_path: Path) -> None:
        paths = [ArtifactFile(tmp_path / name) for name in ("first.h5", "second.h5")]
        self._write(paths[0], None, "sample")
        self._write(paths[1], None, None)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert metadata.reconcile_run_metadata(paths) == metadata.RunMetadata(None, "sample")

    def test_conflict_across_source_without_version(self, tmp_path: Path) -> None:
        paths = [ArtifactFile(tmp_path / name) for name in ("first.h5", "second.h5", "third.h5")]
        for path, version in zip(paths, ("4.0.1", None, "spaceranger-4.1.0"), strict=True):
            self._write(path, version, None)
        with pytest.raises(ReaderFormatError) as caught:
            metadata.reconcile_run_metadata(paths)
        assert any(str(paths[2]) in note for note in caught.value.__notes__)
        assert "software_version='4.1.0'" in str(caught.value)
        assert "software_version='4.0.1' shared by all consumed sources" in str(caught.value)

    def test_library_conflict_without_version_names_known_version(self, tmp_path: Path) -> None:
        paths = [ArtifactFile(tmp_path / name) for name in ("first.h5", "second.h5")]
        self._write(paths[0], "4.0.1", "sample")
        self._write(paths[1], None, "other")
        with pytest.raises(ReaderFormatError) as caught:
            metadata.reconcile_run_metadata(paths)
        assert any(str(paths[1]) in note for note in caught.value.__notes__)
