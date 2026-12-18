"""Tests for Visium metadata parsing."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import h5py
import numpy as np
import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.visium._metadata import CountMetadata, read_count_metadata, read_scale_factors

if TYPE_CHECKING:
    from pathlib import Path


class TestReadScaleFactors:
    """Validate required numerical scale-factor semantics and mapping ownership."""

    def test_preserves_complete_mapping(self, tmp_path: Path) -> None:
        path = tmp_path / "scales.json"
        path.write_text(
            json.dumps(
                {
                    "tissue_hires_scalef": 0.5,
                    "tissue_lowres_scalef": 0.25,
                    "spot_diameter_fullres": 6,
                    "fiducial_diameter_fullres": 8.5,
                }
            ),
            encoding="utf-8",
        )

        result = read_scale_factors(ArtifactFile(path), version=None)

        assert result.hires == 0.5
        assert result.lowres == 0.25
        assert result.radius == 3.0
        assert result.values["fiducial_diameter_fullres"] == 8.5

    @pytest.mark.parametrize("value", [None, True, 0, -1, float("inf"), float("nan"), 10**400])
    def test_rejects_missing_or_nonpositive_required_values(self, tmp_path: Path, value: object) -> None:
        path = tmp_path / "scales.json"
        values: dict[str, object] = {
            "tissue_hires_scalef": value,
            "tissue_lowres_scalef": 0.25,
            "spot_diameter_fullres": 6,
        }
        path.write_text(json.dumps(values), encoding="utf-8")

        with pytest.raises(ReaderFormatError, match=r"positive|finite"):
            read_scale_factors(ArtifactFile(path), version=None)

    def test_accepts_small_scales_with_finite_inverse(self, tmp_path: Path) -> None:
        path = tmp_path / "scales.json"
        tiny = 1e-308
        path.write_text(
            json.dumps({"tissue_hires_scalef": tiny, "tissue_lowres_scalef": tiny, "spot_diameter_fullres": 6}),
            encoding="utf-8",
        )

        result = read_scale_factors(ArtifactFile(path), version=None)

        assert result.hires == tiny
        assert result.lowres == tiny
        np.testing.assert_array_equal([1 / result.hires, 1 / result.lowres], [1e308, 1e308])

    def test_diameter_precedes_inverse_scale(self, tmp_path: Path) -> None:
        """Validate all three required numbers before deriving any inverse."""
        path = ArtifactFile(tmp_path / "scales.json")
        path.write_text(
            json.dumps({"tissue_hires_scalef": 1e-310, "tissue_lowres_scalef": 0.25, "spot_diameter_fullres": 0})
        )

        with pytest.raises(ReaderFormatError, match="positive numeric 'spot_diameter_fullres'"):
            read_scale_factors(path, version=None)

    def test_accepts_smallest_representable_positive_radius(self, tmp_path: Path) -> None:
        path = tmp_path / "scales.json"
        radius = float(np.nextafter(0.0, 1.0))
        path.write_text(
            json.dumps({"tissue_hires_scalef": 0.5, "tissue_lowres_scalef": 0.25, "spot_diameter_fullres": 2 * radius}),
            encoding="utf-8",
        )

        result = read_scale_factors(ArtifactFile(path), version=None)

        assert result.radius == radius

    @pytest.mark.parametrize(
        ("key", "value", "reason"),
        [
            ("tissue_lowres_scalef", 1e-310, "inverse scale"),
            ("spot_diameter_fullres", 5e-324, "radius"),
            ("extra", [{"x": 1}], "flat scalar"),
            ("extra", "x" * 65536, "oversized"),
        ],
    )
    def test_rejects_unrepresentable_metadata(self, tmp_path: Path, key: str, value: object, reason: str) -> None:
        path = tmp_path / "scales.json"
        path.write_text(
            json.dumps(
                {"tissue_hires_scalef": 0.5, "tissue_lowres_scalef": 0.25, "spot_diameter_fullres": 6, key: value}
            )
        )
        with pytest.raises(ReaderFormatError, match=reason):
            read_scale_factors(ArtifactFile(path), version=None)


class TestReadCountMetadata:
    """Read optional attributes while the HDF5 owner is open."""

    @pytest.mark.parametrize(
        "library_ids", [np.asarray([b"library"]), b"library", "library"], ids=["array", "bytes", "str"]
    )
    def test_reads_single_library_and_optional_text(self, tmp_path: Path, library_ids: object) -> None:
        path = tmp_path / "counts.h5"
        with h5py.File(path, "w") as source:
            source.attrs["library_ids"] = library_ids
            source.attrs["chemistry_description"] = "chemistry"
            source.attrs["software_version"] = b"spaceranger-2.1.0"
            source.attrs["version"] = np.int32(2)

        result = read_count_metadata(ArtifactFile(path))

        assert result == CountMetadata("library", "chemistry", "spaceranger-2.1.0", matrix_format_version=2)
        assert result.spaceranger_version == "2.1.0"

    @pytest.mark.parametrize("value", [True, 0, -2, "2", np.asarray([2])])
    def test_rejects_malformed_matrix_format_version(self, tmp_path: Path, value: object) -> None:
        path = ArtifactFile(tmp_path / "counts.h5")
        with h5py.File(path, "w") as source:
            source.attrs["version"] = value

        with pytest.raises(ReaderFormatError, match="positive integer matrix format version") as caught:
            read_count_metadata(path)
        assert caught.value.path == path

    def test_absent_attributes_are_none(self, tmp_path: Path) -> None:
        path = tmp_path / "counts.h5"
        h5py.File(path, "w").close()

        assert read_count_metadata(ArtifactFile(path)) == CountMetadata(None, None, None)

    @pytest.mark.parametrize("library_ids", [np.asarray([], dtype="S1"), np.asarray([b"a", b"b"])])
    def test_rejects_non_single_library_h5(self, tmp_path: Path, library_ids: np.ndarray) -> None:
        path = tmp_path / "counts.h5"
        with h5py.File(path, "w") as source:
            source.attrs["library_ids"] = library_ids

        with pytest.raises(ReaderFormatError, match="exactly one library ID"):
            read_count_metadata(ArtifactFile(path))

    @pytest.mark.parametrize(
        ("value", "message"),
        [
            # h5py stores bytes as a variable-length string and returns it decoded with surrogateescape.
            (b"\xff", "non-UTF-8 bytes"),
            (np.bytes_(b"\xff"), "non-UTF-8 bytes"),
            (b"", "empty attribute"),
            (np.int64(1), "value type int64"),
            (np.asarray([b"spaceranger-2.1.0"]), "value type ndarray"),
        ],
        ids=["variable-length", "fixed-length", "empty", "integer", "array"],
    )
    def test_rejects_malformed_text(self, tmp_path: Path, value: object, message: str) -> None:
        path = tmp_path / "counts.h5"
        with h5py.File(path, "w") as source:
            source.attrs["software_version"] = value

        with pytest.raises(ReaderFormatError, match=message) as caught:
            read_count_metadata(ArtifactFile(path))

        assert caught.value.context.artifact == "count metadata"
        assert caught.value.path == path

    def test_unreadable_file_keeps_its_error_with_context(self, tmp_path: Path) -> None:
        path = tmp_path / "counts.h5"
        path.write_bytes(b"not hdf5")

        with pytest.raises(OSError, match="signature") as caught:
            read_count_metadata(ArtifactFile(path))

        assert any("count metadata" in note for note in caught.value.__notes__)
