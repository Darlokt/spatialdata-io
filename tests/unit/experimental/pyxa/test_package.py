"""Experimental Pyxa's expression reader and derived-label writer."""

from __future__ import annotations

from importlib import import_module

import spatialdata_io
from spatialdata_io import experimental


class TestPyxaPackage:
    def test_namespace(self) -> None:
        package = import_module("spatialdata_io.experimental.pyxa")
        assert package.__all__ == ["pyxa"]
        for name in package.__all__:
            assert getattr(experimental, name) is getattr(package, name)
            assert name not in spatialdata_io.__all__
