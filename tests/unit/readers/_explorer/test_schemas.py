"""Distinguish keypoint headers from numeric first rows."""

from __future__ import annotations

from pathlib import Path

import pytest

from spatialdata_io.readers._explorer._schemas import is_keypoint_header, validate_keypoint_header
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

pytestmark = [pytest.mark.atera, pytest.mark.xenium]


_CONTEXT = ReaderErrorContext("xenium", "registration")
_PATH = ArtifactFile(Path("landmarks.csv"))


class TestIsKeypointHeader:
    @pytest.mark.parametrize(
        ("record", "expected"),
        [
            (b"1,0,0\n", False),
            (b'\xef\xbb\xbf"alignmentY",fixedY,fixedX,alignmentX,note\r\n', True),
            (b"fixedX,fixedY,alignmentX,alignmentYextra\n", False),
        ],
    )
    def test_named_fields(self, record: bytes, *, expected: bool) -> None:
        assert is_keypoint_header(record, path=_PATH, context=_CONTEXT) is expected

    def test_duplicate_keypoint_name(self) -> None:
        with pytest.raises(ReaderFormatError, match="repeated column names"):
            is_keypoint_header(b"fixedX,fixedY,alignmentX,alignmentY,fixedX\n", path=_PATH, context=_CONTEXT)


class TestValidateKeypointHeader:
    def test_extra_columns_must_be_named(self) -> None:
        with pytest.raises(ReaderFormatError, match="nonempty"):
            validate_keypoint_header(("fixedX", "fixedY", "alignmentX", "alignmentY", ""), path=_PATH, context=_CONTEXT)
