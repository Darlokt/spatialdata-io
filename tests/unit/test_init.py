"""Public exports, lazy loading and dataset reader signatures."""

from __future__ import annotations

import inspect
import subprocess
import sys
from importlib import import_module

import pytest

import spatialdata_io
from tests._readers import EXPERIMENTAL, READERS, STABLE

_EXTRA_EXPORTS = {
    "generic": ("geojson", "image"),
    "xenium": ("xenium_aligned_image", "xenium_explorer_selection"),
}


def test_root_exports() -> None:
    expected = {*STABLE, "generic_to_zarr", *_EXTRA_EXPORTS["generic"], *_EXTRA_EXPORTS["xenium"]}
    assert spatialdata_io.__version__
    assert set(spatialdata_io.__all__) == set(spatialdata_io._LAZY_IMPORTS) == expected
    assert expected <= set(dir(spatialdata_io))
    assert spatialdata_io.generic_to_zarr is import_module("spatialdata_io.converters.generic_to_zarr").generic_to_zarr


def test_lazy_root_import() -> None:
    # Collection imports the readers, so this check needs a clean interpreter.
    code = """
import sys
import spatialdata_io as io

prefixes = ("spatialdata_io.readers.", "spatialdata_io.converters.", "spatialdata_io.experimental")
assert not any(name.startswith(prefixes) for name in sys.modules)
for name in io.__all__:
    assert callable(getattr(io, name)), name
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)  # noqa: S603 - Fixed import probe.


@pytest.mark.parametrize("reader", [pytest.param(name, marks=getattr(pytest.mark, name)) for name in READERS])
def test_reader_exports(reader: str) -> None:
    experimental = reader in EXPERIMENTAL
    namespace = import_module("spatialdata_io.experimental") if experimental else spatialdata_io
    group = "experimental" if experimental else "readers"
    package = import_module(f"spatialdata_io.{group}.{reader}")
    assert package.__all__ == [reader, *_EXTRA_EXPORTS.get(reader, ())]
    for name in package.__all__:
        entry = getattr(package, name)
        assert callable(entry)
        assert getattr(namespace, name) is entry
        if experimental:
            assert name not in dir(spatialdata_io)
            assert not hasattr(spatialdata_io, name)

    entry = getattr(package, reader)
    assert entry is getattr(import_module(f"{package.__name__}._reader"), reader)
    path, *options = inspect.signature(entry).parameters.values()
    assert path.name == "path"
    assert path.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert path.default is inspect.Parameter.empty
    assert all(option.kind is inspect.Parameter.KEYWORD_ONLY for option in options)
