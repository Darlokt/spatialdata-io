"""Check 10x format versions independently of producer releases."""

from __future__ import annotations

import pytest

from spatialdata_io.readers._explorer.version import format_version
from spatialdata_io.readers._utils.errors import ReaderFormatError


def test_minor_versions_are_independent_of_the_major() -> None:
    assert format_version(5, 23, source="transcripts.zarr.zip", known_majors=(4, 5)) == "5.23"
    assert format_version(0, 0, source="transcripts.zarr.zip", known_majors=(0,)) == "0.0"


@pytest.mark.parametrize(("major", "minor"), [(True, 1), (3, False), (-1, 3), (2, -1), ("3", 2), (None, None)])
def test_invalid_component(major: object, minor: object) -> None:
    with pytest.raises(ReaderFormatError, match="nonnegative integer"):
        format_version(major, minor, source="transcripts.zarr.zip", known_majors=(1, 2, 3))


def test_unfamiliar_major_preserves_declared_version() -> None:
    with pytest.warns(UserWarning, match=r"transcripts.zarr.zip.*6\.0"):
        assert format_version(6, 0, source="transcripts.zarr.zip", known_majors=(4, 5)) == "6.0"
