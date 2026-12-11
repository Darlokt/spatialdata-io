"""Version metadata identifies the recorded export independently of product schemas."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.atera._version import native_version

if TYPE_CHECKING:
    from pathlib import Path


class TestNativeVersion:
    def test_unfamiliar_or_zero_components(self, tmp_path: Path) -> None:
        assert native_version(81, 209, artifact=ArtifactFile(tmp_path)) == "81.209"
        assert native_version(0, 0, artifact=ArtifactFile(tmp_path)) == "0.0"

    @pytest.mark.parametrize(("major", "minor"), [(True, 1), (3, False), (-1, 3), (2, -1), ("3", 2), (None, None)])
    def test_invalid_component(self, tmp_path: Path, major: object, minor: object) -> None:
        with pytest.raises(ReaderFormatError, match="nonnegative integer"):
            native_version(major, minor, artifact=ArtifactFile(tmp_path))
