"""Intentional Steinbock package exports and lazy root import contract."""

from __future__ import annotations

import importlib


class TestPackage:
    """Preserve the established public reader path while exporting only its entry point."""

    def test_public_entry_point_and_root_identity(self) -> None:
        package = importlib.import_module("spatialdata_io.readers.steinbock")
        implementation = importlib.import_module("spatialdata_io.readers.steinbock._reader")
        root = importlib.import_module("spatialdata_io")

        assert package.__all__ == ["steinbock"]
        assert package.steinbock is implementation.steinbock is root.steinbock
