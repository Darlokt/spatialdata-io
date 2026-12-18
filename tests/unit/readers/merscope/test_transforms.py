"""Affine parsing with explicit direction and numerically stable invertibility."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.merscope._transforms import read_transform

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


class TestReadTransform:
    """Invert the source affine once without discarding its geometric components."""

    def test_valid_matrix_above_former_byte_limit(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "transform.csv")
        path.write_text("1" + " " * (70 * 1024) + "0 0\n0 1 0\n0 0 1\n", encoding="utf-8")
        assert path.stat().st_size > 64 * 1024
        np.testing.assert_array_equal(read_transform(path).matrix, np.eye(3))

    def test_blank_lines_and_utf8_whitespace_do_not_count_as_rows(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "transform.csv")
        path.write_text("\n\t\n1\u20030\t0\n \n0 1 0\n\u2003\n0 0 1\n\n", encoding="utf-8")
        np.testing.assert_array_equal(read_transform(path).matrix, np.eye(3))

    def test_fourth_nonempty_row_fails_after_blank_lines(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "transform.csv")
        path.write_text("1 0 0\n0 1 0\n0 0 1\n\n \t\n0 0 1\n", encoding="utf-8")
        with pytest.raises(ReaderFormatError, match="malformed transform") as caught:
            read_transform(path)
        assert any(str(path) in note for note in caught.value.__notes__)
        assert isinstance(caught.value.__cause__, ValueError)
        assert "three rows of three coefficients" in str(caught.value.__cause__)

    def test_nonidentity_affine_direction(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "transform.csv")
        expected = np.asarray([[2, 0.25, 10], [0, 3, -7], [0, 0, 1]])
        np.savetxt(path, expected)
        actual = read_transform(path).to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y"))
        np.testing.assert_array_equal(actual, np.linalg.inv(expected))
        np.testing.assert_allclose(actual @ [14.5, -1, 1], [2, 2, 1], rtol=1e-15, atol=1e-15)

    @pytest.mark.parametrize("scale", [1e-200, float(2**600)])
    def test_invertible_scale_is_not_rejected_by_determinant_underflow_or_overflow(
        self, tmp_path: Path, scale: float
    ) -> None:
        path = ArtifactFile(tmp_path / "transform.csv")
        expected = np.diag([scale, scale, 1])
        coefficient = str(2**600) if scale > 1 else repr(scale)
        path.write_text(f"{coefficient} 0 0\n0 {coefficient} 0\n0 0 1\n", encoding="utf-8")
        np.testing.assert_array_equal(read_transform(path).matrix, np.linalg.inv(expected))

    @pytest.mark.parametrize(
        "content",
        [
            b"not numeric",
            b"\xff",
            b"1 0\n0 1\n",
            b"1 0 0\n0 nan 0\n0 0 1\n",
            b"1 0 0\n0 1 0\n0 0 2\n",
            b"1 2 0\n2 4 0\n0 0 1\n",
        ],
    )
    def test_invalid_transform(self, tmp_path: Path, content: bytes) -> None:
        path = ArtifactFile(tmp_path / "transform.csv")
        path.write_bytes(content)
        with pytest.raises(ReaderFormatError):
            read_transform(path)

    @pytest.mark.parametrize(
        "rows", ["1 nan 0\n0 1 0", "1 inf 0\n0 1 0", "inf 0 0\n0 1 0", "1 0 0\n0 -inf 0", "1e999 0 0\n0 1 0"]
    )
    def test_nonfinite_coefficient_fails(self, tmp_path: Path, rows: str) -> None:
        """Reject nonfinite coefficients, including diagonal ones whose inverse would be finite."""
        path = ArtifactFile(tmp_path / "transform.csv")
        path.write_text(f"{rows}\n0 0 1\n", encoding="utf-8")
        with pytest.raises(ReaderFormatError, match="finite 3x3 matrix") as caught:
            read_transform(path)
        assert any(str(path) in note for note in caught.value.__notes__)

    @pytest.mark.parametrize(("coefficient", "value"), [("1e-400", 0.0), ("9007199254740993", 2.0**53)])
    def test_coefficients_round_to_float64(self, tmp_path: Path, coefficient: str, value: float) -> None:
        path = ArtifactFile(tmp_path / "transform.csv")
        path.write_text(f"1 {coefficient} 0\n0 1 0\n0 0 1\n", encoding="utf-8")
        expected = np.asarray([[1, value, 0], [0, 1, 0], [0, 0, 1]])
        np.testing.assert_array_equal(read_transform(path).matrix, np.linalg.inv(expected))

    def test_unrepresentable_inverse_fails(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "transform.csv")
        path.write_text("1e-320 0 0\n0 1 0\n0 0 1\n", encoding="utf-8")
        with pytest.raises(ReaderFormatError, match="inverse"):
            read_transform(path)

    def test_io_error_retains_identity_context_and_resource_cleanup(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        path = ArtifactFile(tmp_path / "transform.csv")
        error = OSError("injected")
        handle = mocker.MagicMock()
        handle.__iter__.side_effect = error
        owner = mocker.patch("pathlib.Path.open")
        owner.return_value.__enter__.return_value = handle
        with pytest.raises(OSError, match="injected") as caught:
            read_transform(path)
        assert caught.value is error
        assert any("merscope" in note and str(path) in note for note in error.__notes__)
        owner.return_value.__exit__.assert_called_once()
