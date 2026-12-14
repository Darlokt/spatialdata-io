"""Public exports, lazy loading and dataset reader signatures."""

from __future__ import annotations

import inspect
import re
import subprocess
import sys
from importlib import import_module
from pathlib import Path

import pytest

import spatialdata_io
from spatialdata_io.converters import legacy_anndata
from tests._readers import EXPERIMENTAL, READERS, STABLE

_EXTRA_EXPORTS = {
    "generic": ("geojson", "image"),
    "xenium": ("xenium_aligned_image", "xenium_explorer_selection"),
}


def test_root_exports() -> None:
    expected = {
        *STABLE,
        "generic_to_zarr",
        "write_atera_cell_feature_matrix",
        "write_atera_proseg",
        *_EXTRA_EXPORTS["generic"],
        *_EXTRA_EXPORTS["xenium"],
    }
    assert spatialdata_io.__version__
    assert set(spatialdata_io.__all__) == set(spatialdata_io._LAZY_IMPORTS) == expected
    assert dir(spatialdata_io) == sorted([*expected, "__version__"])
    assert spatialdata_io.generic_to_zarr is import_module("spatialdata_io.converters.generic_to_zarr").generic_to_zarr


@pytest.mark.atera
def test_atera_writer_exports() -> None:
    writers = import_module("spatialdata_io.writers")
    atera = import_module("spatialdata_io.writers.atera")
    assert atera.__all__ == ["write_atera_cell_feature_matrix", "write_atera_proseg"]
    for name in atera.__all__:
        assert getattr(spatialdata_io, name) is getattr(writers, name) is getattr(atera, name)


def test_api_reference_lists_public_functions() -> None:
    contents = (Path(__file__).parents[2] / "docs" / "reference" / "api.md").read_text(encoding="utf-8")
    summaries = re.findall(r"^\.\. autosummary::(.*?)^```", contents, flags=re.MULTILINE | re.DOTALL)
    listed = [
        line.strip()
        for block in summaries
        for line in block.splitlines()
        if line.strip() and not line.lstrip().startswith(":")
    ]
    expected = [
        *spatialdata_io.__all__,
        *(f"experimental.{name}" for name in EXPERIMENTAL),
        *(f"converters.legacy_anndata.{name}" for name in legacy_anndata.__all__),
    ]
    assert sorted(listed) == sorted(expected)


def test_experimental_name_is_not_exported() -> None:
    """Require Python and Pyrefly to reject the same invalid root lookup."""
    with pytest.raises(AttributeError, match="iss"):
        _ = spatialdata_io.iss  # pyrefly: ignore[missing-attribute] - This name must remain experimental.


def test_lazy_root_import(tmp_path: Path) -> None:
    # Collection imports the readers, so this check needs a clean interpreter.
    code = """
import sys

before = set(sys.modules)
import spatialdata_io as io

loaded = set(sys.modules) - before
assert "importlib.metadata" not in loaded
assert {name for name in loaded if name.startswith("spatialdata_io.")} == {"spatialdata_io._version"}
assert not set(io.__all__).intersection(vars(io))
assert not {"numpy", "anndata", "spatialdata", "click"}.intersection(sys.modules)
assert not hasattr(io, "visum")

# A missing reader must not poison the cache or prevent a later import.
sys.modules["spatialdata_io.readers.visium"] = None
try:
    io.visium
except ModuleNotFoundError:
    assert "visium" not in vars(io)
else:
    raise AssertionError("Reader import failure was hidden")
finally:
    del sys.modules["spatialdata_io.readers.visium"]

for name in io.__all__:
    entry = getattr(io, name)
    assert callable(entry), name
    assert vars(io)[name] is entry is getattr(io, name)
assert "spatialdata_io.experimental" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, check=True, timeout=60)  # noqa: S603 - Fixed import probe.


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
