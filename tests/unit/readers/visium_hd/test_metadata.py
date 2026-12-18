"""Calibration, nullable registration pairs and count identity."""

from __future__ import annotations

import json
import warnings
from typing import TYPE_CHECKING

import h5py
import numpy as np
import pytest

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.visium_hd import _metadata as metadata
from tests.integration.readers.visium_hd._fixtures import HOMOGRAPHY, VERSION, write_bundle

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


def _source(tmp_path: Path) -> ArtifactFile:
    return ArtifactFile(tmp_path / "feature_slice.h5")


def _replace_metadata(path: ArtifactFile, text: str) -> None:
    with h5py.File(path, "r+") as handle:
        handle.attrs["metadata_json"] = text


class TestReadSourceMetadata:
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
        actual = metadata.read_source_metadata(path, version=VERSION)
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
        result = metadata.read_source_metadata(_source(tmp_path), version=VERSION)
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
            metadata.read_source_metadata(_source(tmp_path), version=VERSION)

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
            metadata.read_source_metadata(path, version=VERSION)

    def test_unconsumed_fields_are_ignored(self, tmp_path: Path) -> None:
        write_bundle(tmp_path)
        path = _source(tmp_path)
        with h5py.File(path, "r") as handle:
            values = json.loads(handle.attrs["metadata_json"])
        del values["sample_id"]
        values["hd_layout_json"] = "not JSON"
        _replace_metadata(path, json.dumps(values))
        result = metadata.read_source_metadata(path, version=VERSION)
        assert result.shape == (17, 17)
        np.testing.assert_array_equal(result.microscope, HOMOGRAPHY)

    @pytest.mark.parametrize("value", [np.bytes_(b"\xff"), b"\xff"], ids=["fixed-length", "variable-length"])
    def test_invalid_utf8(self, tmp_path: Path, value: bytes) -> None:
        write_bundle(tmp_path)
        path = _source(tmp_path)
        with h5py.File(path, "r+") as handle:
            # h5py stores Python bytes as a variable-length string and returns "\udcff".
            handle.attrs["metadata_json"] = value
        with pytest.raises(ReaderFormatError, match="non-UTF-8 bytes in attribute 'metadata_json'") as error:
            metadata.read_source_metadata(path, version=VERSION)
        assert error.value.context == ReaderErrorContext("visium_hd", "feature slice metadata", VERSION)
        assert error.value.path == path

    def test_missing_attribute_and_io(self, tmp_path: Path) -> None:
        write_bundle(tmp_path)
        path = _source(tmp_path)
        with h5py.File(path, "r+") as handle:
            del handle.attrs["metadata_json"]
        with pytest.raises(ReaderFormatError, match="attribute 'metadata_json' with value type NoneType"):
            metadata.read_source_metadata(path, version=VERSION)
        path.unlink()
        with pytest.raises(FileNotFoundError) as error:
            metadata.read_source_metadata(path, version=VERSION)
        assert "detected version '4.1.0'" in "".join(error.value.__notes__)


class TestReadIdentity:
    """Verify read identity contracts."""

    @pytest.mark.parametrize(
        "version",
        ["spaceranger-3.0.0", "spaceranger-3.1.2", "spaceranger-4.0.1", "4.1.0", "spaceranger-2.1.0", "5.0.0"],
    )
    def test_versions(self, tmp_path: Path, version: str) -> None:
        path = ArtifactFile(tmp_path / "identity.h5")
        with h5py.File(path, "w") as handle:
            handle.attrs["software_version"] = version
            handle.attrs["library_ids"] = np.array([b"sample"])
        result = metadata.read_identity(path)
        assert result.spaceranger_version == version.removeprefix("spaceranger-")
        assert result.source_software_versions == (version,)
        assert result.library_id == "sample"
        with h5py.File(path, "r+") as handle:
            del handle.attrs["library_ids"]
        assert metadata.read_identity(path).library_id is None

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
        result = metadata.read_identity(path)
        assert result.spaceranger_version == expected
        assert result.source_software_versions == (() if original is None else (original,))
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
            metadata.read_identity(path)
        assert error.value.context == ReaderErrorContext("visium_hd", "count identity")
        assert error.value.path == path
        assert found in error.value.found

    @pytest.mark.parametrize(
        ("value", "found"),
        [
            (np.array([b"one", b"two"]), "2 library IDs"),
            (np.array([], dtype="S1"), "0 library IDs"),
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
            metadata.read_identity(path)
        assert error.value.context.detected_version == "4.1.0"
        assert found in error.value.found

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
        assert metadata.read_identity(path) == metadata.Identity("4.1.0", "sample", ("4.1.0",))

    @pytest.mark.parametrize("value", [True, 0, -2, "2", np.asarray([2])])
    def test_rejects_malformed_matrix_format_version(self, tmp_path: Path, value: object) -> None:
        path = ArtifactFile(tmp_path / "counts.h5")
        with h5py.File(path, "w") as handle:
            handle.attrs["version"] = value

        with pytest.raises(ReaderFormatError, match="positive integer matrix format version") as error:
            metadata.read_identity(path)
        assert error.value.context.artifact == "count identity"
        assert error.value.path == path

    def test_feature_slice_version_requires_text(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "feature_slice.h5")
        with h5py.File(path, "w") as handle:
            handle.attrs["version"] = 2

        with pytest.raises(ReaderFormatError, match="attribute 'version'") as error:
            metadata.read_identity(path, feature_slice=True)
        assert error.value.context.artifact == "feature slice identity"
        assert error.value.path == path

    def test_unreadable_file(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "identity.h5")
        with pytest.raises(FileNotFoundError) as error:
            metadata.read_identity(path)
        assert "artifact 'count identity'" in "".join(error.value.__notes__)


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
            metadata.read_bin_scale_factors(path, 2, version=VERSION)

    def test_values(self, tmp_path: Path) -> None:
        write_bundle(tmp_path)
        path = ArtifactFile(tmp_path / "binned_outputs/square_002um/spatial/scalefactors_json.json")
        assert metadata.read_bin_scale_factors(path, 2, version=VERSION) == metadata.ScaleFactors(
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
            metadata.read_bin_scale_factors(path, 2, version=VERSION)

    def test_missing_bin_size(self, tmp_path: Path) -> None:
        write_bundle(tmp_path)
        path = ArtifactFile(tmp_path / "binned_outputs/square_002um/spatial/scalefactors_json.json")
        values = json.loads(path.read_text())
        del values["bin_size_um"]
        path.write_text(json.dumps(values))
        with pytest.raises(ReaderFormatError, match="bin_size_um"):
            metadata.read_bin_scale_factors(path, 2, version=VERSION)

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
            assert metadata.read_bin_scale_factors(path, 2, version=VERSION).microns_per_pixel == 0.5
        else:
            with pytest.raises(ReaderFormatError):
                metadata.read_bin_scale_factors(path, 2, version=VERSION)


class TestReconcileIdentities:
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
        assert metadata.reconcile_identities(paths) == metadata.Identity(
            "4.0.1", "sample", ("4.0.1", "spaceranger-4.0.1")
        )

    def test_all_missing_ids_and_distinct_path_reads(self, tmp_path: Path, mocker: MockerFixture) -> None:
        paths = [ArtifactFile(tmp_path / name) for name in ("raw.h5", "feature_slice.h5")]
        for path in paths:
            self._write(path, "3.1.2", None)
        spy = mocker.spy(metadata, "read_identity")
        assert metadata.reconcile_identities([paths[0], paths[1], paths[0]]) == metadata.Identity(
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
            metadata.reconcile_identities(paths)
        assert caught.value.path == paths[1]
        assert caught.value.context.reader == "visium_hd"
        assert caught.value.context.artifact == "count identity"
        assert caught.value.context.detected_version == version

    def test_known_library_conflict_after_unknown(self, tmp_path: Path) -> None:
        paths = [ArtifactFile(tmp_path / name) for name in ("unknown.h5", "first.h5", "second.h5")]
        for path, library_id in zip(paths, (None, "sample", "other"), strict=True):
            self._write(path, "4.0.1", library_id)
        with pytest.raises(ReaderFormatError) as caught:
            metadata.reconcile_identities(paths)
        assert caught.value.path == paths[2]
        assert caught.value.context.detected_version == "4.0.1"
        assert "sample" in caught.value.expected
        assert "other" in caught.value.found

    def test_empty_sources(self) -> None:
        with pytest.raises(ReaderFormatError, match="identity-bearing"):
            metadata.reconcile_identities([])

    @pytest.mark.parametrize("position", [0, 1, 2])
    def test_sources_without_version_do_not_constrain(self, tmp_path: Path, position: int) -> None:
        versions: list[str | None] = ["spaceranger-4.1.0", "4.1.0"]
        versions.insert(position, None)
        paths = [ArtifactFile(tmp_path / f"{index}.h5") for index in range(3)]
        for path, version in zip(paths, versions, strict=True):
            self._write(path, version, None)
        assert metadata.reconcile_identities(paths) == metadata.Identity("4.1.0", None, ("4.1.0", "spaceranger-4.1.0"))

    def test_no_source_with_version(self, tmp_path: Path) -> None:
        paths = [ArtifactFile(tmp_path / name) for name in ("first.h5", "second.h5")]
        self._write(paths[0], None, "sample")
        self._write(paths[1], None, None)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert metadata.reconcile_identities(paths) == metadata.Identity(None, "sample")

    def test_conflict_across_source_without_version(self, tmp_path: Path) -> None:
        paths = [ArtifactFile(tmp_path / name) for name in ("first.h5", "second.h5", "third.h5")]
        for path, version in zip(paths, ("4.0.1", None, "spaceranger-4.1.0"), strict=True):
            self._write(path, version, None)
        with pytest.raises(ReaderFormatError) as caught:
            metadata.reconcile_identities(paths)
        assert caught.value.path == paths[2]
        assert caught.value.context == ReaderErrorContext("visium_hd", "count identity", "4.1.0")
        assert caught.value.found == "software_version='4.1.0'"
        assert caught.value.expected == "software_version='4.0.1' shared by all consumed sources"

    def test_library_conflict_without_version_names_known_version(self, tmp_path: Path) -> None:
        paths = [ArtifactFile(tmp_path / name) for name in ("first.h5", "second.h5")]
        self._write(paths[0], "4.0.1", "sample")
        self._write(paths[1], None, "other")
        with pytest.raises(ReaderFormatError) as caught:
            metadata.reconcile_identities(paths)
        assert caught.value.path == paths[1]
        assert caught.value.context == ReaderErrorContext("visium_hd", "count identity", "4.0.1")
