"""Validate the common 10x Explorer alignment formats."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from spatialdata_io.readers._utils._alignment import read_alignment, read_keypoint_alignment
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths import ArtifactFile

if TYPE_CHECKING:
    from pathlib import Path


# Rows of a real Xenium Explorer H&E alignment (pancreas, XOA 1.6.0.8).
MATRIX = [[0.00184638, 0.64417243, 1433.27392], [-0.6441724, 0.00184638, 12184.7121], [0.0, 0.0, 1.0]]
CONTEXT = ReaderErrorContext("xenium", "image alignment", "6.0.0")


def _csv(path: Path, rows: list[list[float]] | str) -> ArtifactFile:
    path.write_text(rows if isinstance(rows, str) else "\n".join(",".join(repr(v) for v in row) for row in rows) + "\n")
    return ArtifactFile(path)


class TestReadAlignment:
    """Alignment files are finite, invertible 3 x 3 affine matrices."""

    def test_real_matrix(self, tmp_path: Path) -> None:
        np.testing.assert_array_equal(read_alignment(_csv(tmp_path / "a.csv", MATRIX), context=CONTEXT), MATRIX)

    def test_invertible_scale_with_underflowing_determinant(self, tmp_path: Path) -> None:
        path = _csv(tmp_path / "a.csv", "1e-200,0,0\n0,1e-200,0\n0,0,1\n")
        np.testing.assert_array_equal(read_alignment(path, context=CONTEXT), np.diag([1e-200, 1e-200, 1.0]))

    @pytest.mark.parametrize("scale", ["5e-324", "1e308"])
    def test_singular_linear_part_at_extreme_scales(self, tmp_path: Path, scale: str) -> None:
        path = _csv(tmp_path / "a.csv", f"{scale},{scale},0\n-{scale},-{scale},0\n0,0,1\n")
        with pytest.raises(ReaderFormatError, match="invertible matrix"):
            read_alignment(path, context=CONTEXT)

    @pytest.mark.parametrize(
        ("text", "match"),
        [
            ("1,0,0\n0,1,0\n", "3 x 3"),
            ("1,0,0\n0,1,0\n0,0,2\n", "3 x 3"),
            ("0,0,0\n0,0,0\n0,0,1\n", "3 x 3"),
            ("1,0,x\n0,1,0\n0,0,1\n", "invalid value 'x'"),
            ("1,0,inf\n0,1,0\n0,0,1\n", "3 x 3"),
            ("1,0,0\n0,1,0\n0,0,1\n0,0,1\n", "3 x 3"),
        ],
        ids=["rows", "last-row", "singular", "text", "infinite", "extra-row"],
    )
    def test_rejects_malformed_matrices(self, tmp_path: Path, text: str, match: str) -> None:
        with pytest.raises(ReaderFormatError, match=match) as caught:
            read_alignment(_csv(tmp_path / "a.csv", text), context=CONTEXT)

        assert caught.value.context == CONTEXT


class TestReadKeypointAlignment:
    """Keypoint pairs determine one similarity transform."""

    def test_projected_fields_and_least_squares_fit(self, tmp_path: Path) -> None:
        path = _csv(
            tmp_path / "sample_keypoints.csv",
            "alignmentY,note,fixedY,alignmentX,fixedX\n"
            "-1,first,-3,-1,5\n-1,second,1,1,3\n1,third,-3,-1,-1\n1,fourth,1,1,1\n",
        )

        matrix = read_keypoint_alignment(path, context=CONTEXT)

        # The points use x/y scales of 2 with an extra x residual of ±1.
        # Isotropic least squares projects the residual out of the similarity.
        np.testing.assert_allclose(matrix, [[0, -2, 2], [2, 0, -1], [0, 0, 1]], atol=1e-14)

    @pytest.mark.parametrize(
        ("text", "match"),
        [
            ("fixedX,fixedY,alignmentX,other\n", "missing columns"),
            ("fixedX,fixedY,alignmentX,alignmentX\n", "repeated column names"),
            ("fixedX,fixedY,alignmentX,alignmentY\n1,2,3,4\n", "too few"),
            ("fixedX,fixedY,alignmentX,alignmentY\n0,0,0,0\n0,1,0,1\n1,0,1,nan\n", "nonfinite"),
            ("fixedX,fixedY,alignmentX,alignmentY\n0,0,0,0\n0,1,0,1\n1,0,0,2\n", "degenerate"),
            ("fixedX,fixedY,alignmentX,alignmentY\n0,0,0,0\n0,1,0,1\n0,2,1,0\n", "degenerate"),
            ("fixedX,fixedY,alignmentX,alignmentY\n0,0,0,0\n0,1e200,0,1e200\n1e200,0,1e200,0\n", "overflow"),
        ],
        ids=["missing", "duplicate", "short", "nan", "source-line", "fixed-line", "overflow"],
    )
    def test_invalid_keypoints(self, tmp_path: Path, text: str, match: str) -> None:
        path = _csv(tmp_path / "sample_keypoints.csv", text)

        with pytest.raises(ReaderFormatError, match=match) as caught:
            read_keypoint_alignment(path, context=CONTEXT)

        assert caught.value.path == path
        assert caught.value.context == CONTEXT
