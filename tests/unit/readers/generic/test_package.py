"""Tests for the generic reader's public package surface."""

from __future__ import annotations

import inspect

import spatialdata_io
import spatialdata_io.readers.generic as generic_package


class TestGenericPackage:
    """Protect the package and lazy root imports."""

    def test_exports_only_reader_functions(self) -> None:
        assert generic_package.__all__ == ["generic", "geojson", "image"]

    def test_root_exports_are_the_package_functions(self) -> None:
        assert spatialdata_io.generic is generic_package.generic
        assert spatialdata_io.geojson is generic_package.geojson
        assert spatialdata_io.image is generic_package.image

    def test_artifact_options_are_keyword_only(self) -> None:
        for entry in (
            spatialdata_io.generic,
            spatialdata_io.image,
            spatialdata_io.geojson,
            spatialdata_io.generic_to_zarr,
        ):
            path, *options = inspect.signature(entry).parameters.values()
            assert path.name == "path"
            assert path.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
            assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in options)
            assert inspect.signature(entry).parameters["coordinate_system"].default is inspect.Parameter.empty
