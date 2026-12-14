"""Validate the common 10x Explorer alignment formats."""

from __future__ import annotations

import json
import warnings
from typing import TYPE_CHECKING

import numpy as np
import pytest

from spatialdata_io.readers._explorer import alignment
from spatialdata_io.readers._explorer.alignment import (
    AlignmentKeypoints,
    AlignmentPair,
    image_registration,
    read_alignment,
    read_global_transformation,
    read_keypoint_alignment,
)
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture

    from spatialdata_io.readers._explorer.transforms import RecoveredPitch


pytestmark = [pytest.mark.atera, pytest.mark.xenium]


# Rows of a real Xenium Explorer H&E alignment (pancreas, XOA 1.6.0.8).
MATRIX = [[0.00184638, 0.64417243, 1433.27392], [-0.6441724, 0.00184638, 12184.7121], [0.0, 0.0, 1.0]]
CONTEXT = ReaderErrorContext("xenium", "image alignment", "6.0.0")
KEYPOINT_HEADER = "fixedX,fixedY,alignmentX,alignmentY\n"


def test_image_metadata_survives_json_round_trip() -> None:
    pitch: RecoveredPitch = {"source": "mask_transform", "pixel_size_um": 0.25}
    records: dict[str, alignment.ImageRegistration] = {
        "he_image": {
            "coordinate_system": "global",
            "units": "micrometres",
            "source": "matrix",
            "landmark_check": "passed",
            "landmark_count": 4,
            "median_residual_px": 0.125,
        }
    }
    assert json.loads(json.dumps(alignment.image_metadata(pitch))) == pitch
    assert json.loads(json.dumps(alignment.image_metadata(records))) == records


def _csv(path: Path, rows: list[list[float]] | str) -> ArtifactFile:
    path.write_text(rows if isinstance(rows, str) else "\n".join(",".join(repr(v) for v in row) for row in rows) + "\n")
    return ArtifactFile(path)


class TestReadAlignment:
    """Alignment files are finite, invertible 3 x 3 affine matrices."""

    def test_rejects_excess_rows_with_bounded_diagnostic(self, tmp_path: Path, mocker: MockerFixture) -> None:
        # A late malformed record must never reach the decoder.
        mocker.patch.object(alignment, "_MATRIX_BLOCK_BYTES", 128)
        path = _csv(tmp_path / "wrong.csv", "1,0,0\n" * 50_000 + "trailing,invalid,values\n")
        with pytest.raises(ReaderFormatError, match="3 x 3") as caught:
            read_alignment(path, context=CONTEXT)
        assert caught.value.found == "more than three matrix rows"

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
    """Fit keypoints using the selected least-squares model."""

    def test_projected_fields_and_least_squares_fit(self, tmp_path: Path) -> None:
        path = _csv(
            tmp_path / "sample_keypoints.csv",
            "alignmentY,note,fixedY,alignmentX,fixedX\n"
            "-1,first,-3,-1,5\n-1,second,1,1,3\n1,third,-3,-1,-1\n1,fourth,1,1,1\n",
        )

        matrix = read_keypoint_alignment(path, context=CONTEXT, model="similarity")

        # The points use x/y scales of 2 with an extra x residual of ±1.
        # Isotropic least squares projects the residual out of the similarity.
        np.testing.assert_allclose(matrix, [[0, -2, 2], [2, 0, -1], [0, 0, 1]], atol=1e-14)

    def test_explicit_and_automatic_fits(self, tmp_path: Path, recwarn: pytest.WarningsRecorder) -> None:
        points = _csv(tmp_path / "points.csv", KEYPOINT_HEADER + "10,20,0,0\n14,20,2,0\n10,28,0,2\n")
        explicit, facts = image_registration(
            AlignmentKeypoints(points), pixel_size=1, pixel_frame="he_image_pixels", context=CONTEXT
        )
        assert not recwarn
        with pytest.warns(UserWarning, match="no alignment matrix.*similarity.*points.csv"):
            auto, automatic = image_registration(
                AlignmentKeypoints(points, automatic=True), pixel_size=1, pixel_frame="he_image_pixels", context=CONTEXT
            )
        assert automatic == facts
        assert auto == explicit

    def test_default_fit_has_one_scale(self, tmp_path: Path) -> None:
        points = _csv(tmp_path / "points.csv", KEYPOINT_HEADER + "10,20,0,0\n14,20,2,0\n10,28,0,2\n14,28,2,2\n")
        transform, facts = read_global_transformation(AlignmentKeypoints(points), pixel_size=1, context=CONTEXT)
        assert facts == {
            "coordinate_system": "global",
            "units": "micrometres",
            "source": "keypoints",
            "fit_model": "similarity",
            "landmark_check": "not_applicable",
        }
        np.testing.assert_allclose(transform.matrix, [[3, 0, 9], [0, 3, 21], [0, 0, 1]], atol=1e-14)

    def test_affine_least_squares_fit(self, tmp_path: Path) -> None:
        path = _csv(
            tmp_path / "sample_keypoints.csv", KEYPOINT_HEADER + "8,22,-1,-1\n10,24,1,-1\n8,16,-1,1\n14,18,1,1\n"
        )

        matrix = read_keypoint_alignment(path, context=CONTEXT, model="affine")

        # The source square has an x residual of ±1 orthogonal to the affine design.
        np.testing.assert_allclose(matrix, [[2, 1, 10], [1, -3, 20], [0, 0, 1]], atol=1e-14, rtol=0)

    @pytest.mark.parametrize(
        ("rows", "match"),
        [
            ("0,0,0,0\n0,1,0,1\n1,0,0,2\n", "degenerate source keypoints"),
            ("0,0,0,0\n1,2,1,0\n2,4,0,1\n", "singular affine fit"),
            ("1e308,0,0,0\n1e308,1,1,0\n1e308,0,0,1\n", "keypoint fit overflow"),
            ("0,0,0,0\n1e155,0,1e-155,0\n0,1e155,0,1e-155\n", "unrepresentable keypoint fit"),
        ],
        ids=["source-line", "fixed-line", "overflow-centering", "overflow-solution"],
    )
    def test_invalid_affine_fit(self, tmp_path: Path, rows: str, match: str) -> None:
        path = _csv(tmp_path / "sample_keypoints.csv", KEYPOINT_HEADER + rows)

        with np.errstate(all="raise"), pytest.raises(ReaderFormatError, match=match) as caught:
            read_keypoint_alignment(path, context=CONTEXT, model="affine")

        assert caught.value.path == path
        assert caught.value.context == CONTEXT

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
            read_keypoint_alignment(path, context=CONTEXT, model="similarity")

        assert caught.value.path == path
        assert caught.value.context == CONTEXT


class TestReadGlobalTransformation:
    def test_scaling_overflow_identifies_the_registration(self, tmp_path: Path) -> None:
        matrix = _csv(tmp_path / "alignment.csv", "1,0,1e308\n0,1,0\n0,0,1\n")
        with pytest.raises(ReaderFormatError, match="unrepresentable alignment") as caught:
            read_global_transformation(matrix, pixel_size=2.0, context=CONTEXT)
        assert caught.value.path == matrix
        assert isinstance(caught.value.__cause__, np.linalg.LinAlgError)

    @pytest.mark.parametrize("offset", [0, 10])
    def test_paired_keypoints_within_threshold(self, tmp_path: Path, offset: int) -> None:
        matrix = _csv(tmp_path / "alignment.csv", "0,-2,40\n2,0,20\n0,0,1\n")
        points = _csv(
            tmp_path / "keypoints.csv",
            KEYPOINT_HEADER + f"{40 + offset},20,0,0\n{40 + offset},24,2,0\n{34 + offset},20,0,3\n",
        )

        with warnings.catch_warnings(record=True) as caught:
            transform, facts = read_global_transformation(
                AlignmentPair(matrix, points), pixel_size=0.25, context=CONTEXT
            )

        assert facts == {
            "coordinate_system": "global",
            "units": "micrometres",
            "source": "matrix",
            "landmark_check": "passed",
            "landmark_count": 3,
            "median_residual_px": float(offset),
            "max_residual_px": float(offset),
        }
        assert not caught
        np.testing.assert_array_equal(transform.matrix, [[0, -0.5, 10], [0.5, 0, 5], [0, 0, 1]])

    def test_warns_with_pixel_and_micrometre_residuals(self, tmp_path: Path) -> None:
        matrix = _csv(tmp_path / "alignment.csv", "0,-2,40\n2,0,20\n0,0,1\n")
        points = _csv(tmp_path / "keypoints.csv", KEYPOINT_HEADER + "52,20,0,0\n52,24,2,0\n46,20,0,3\n50,24,2,3\n")

        with pytest.warns(
            UserWarning,
            match=r"alignment\.csv.*median residual of 12\.00 px \(3\.00 µm\) across 4 landmarks.*"
            r"keypoints\.csv.*10 morphology pixels.*maximum residual is 16\.00 px \(4\.00 µm\)",
        ):
            transform, facts = read_global_transformation(
                AlignmentPair(matrix, points), pixel_size=0.25, context=CONTEXT
            )

        np.testing.assert_array_equal(transform.matrix, [[0, -0.5, 10], [0.5, 0, 5], [0, 0, 1]])

        assert facts == {
            "coordinate_system": "global",
            "units": "micrometres",
            "source": "matrix",
            "landmark_check": "high_residual",
            "landmark_count": 4,
            "median_residual_px": 12.0,
            "max_residual_px": 16.0,
        }

    @pytest.mark.parametrize(
        ("contents", "message"),
        [
            (None, "No such file"),
            ("fixedX,alignmentX\n1,2\n", "missing columns"),
            (KEYPOINT_HEADER + "0,0,0,0\n0,1,1e308,1\n1,0,1,0\n", "unrepresentable landmark residuals"),
        ],
        ids=["missing", "malformed", "overflow"],
    )
    def test_warns_when_optional_check_cannot_run(self, tmp_path: Path, contents: str | None, message: str) -> None:
        matrix = _csv(tmp_path / "alignment.csv", "2,0,0\n0,2,0\n0,0,1\n")
        points_path = tmp_path / "keypoints.csv"
        points = ArtifactFile(points_path) if contents is None else _csv(points_path, contents)

        with pytest.warns(UserWarning, match=rf"could not check H&E alignment using 'keypoints\.csv'.*{message}"):
            transform, facts = read_global_transformation(
                AlignmentPair(matrix, points), pixel_size=0.25, context=CONTEXT
            )

        assert facts["landmark_check"] == "unavailable"
        assert "median_residual_px" not in facts
        np.testing.assert_array_equal(transform.matrix, np.diag([0.5, 0.5, 1.0]))

    def test_invalid_matrix_still_raises(self, tmp_path: Path) -> None:
        matrix = _csv(tmp_path / "alignment.csv", "0,0,0\n0,0,0\n0,0,1\n")
        points = _csv(tmp_path / "keypoints.csv", KEYPOINT_HEADER + "0,0,0,0\n0,1,0,1\n1,0,1,0\n")

        with pytest.raises(ReaderFormatError, match="invertible matrix"):
            read_global_transformation(AlignmentPair(matrix, points), pixel_size=0.25, context=CONTEXT)
