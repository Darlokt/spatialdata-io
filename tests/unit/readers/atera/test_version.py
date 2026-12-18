"""Version metadata identifies the recorded export independently of product schemas."""

from __future__ import annotations

import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.atera._version import native_version


class TestNativeVersion:
    def test_unfamiliar_or_zero_components(self) -> None:
        assert native_version(81, 209) == "81.209"
        assert native_version(0, 0) == "0.0"

    @pytest.mark.parametrize(("major", "minor"), [(True, 1), (3, False), (-1, 3), (2, -1), ("3", 2), (None, None)])
    def test_invalid_component(self, major: object, minor: object) -> None:
        with pytest.raises(ReaderFormatError, match="nonnegative integer"):
            native_version(major, minor)
