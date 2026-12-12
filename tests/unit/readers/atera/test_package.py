"""Stable package export for the native Atera reader."""

from __future__ import annotations

from importlib import import_module

import spatialdata_io


class TestAtera:
    def test_exports_the_same_public_reader(self) -> None:
        package = import_module("spatialdata_io.readers.atera")
        assert package.__all__ == ["atera"]
        assert package.atera is spatialdata_io.atera
