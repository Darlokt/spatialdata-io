from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
from click.testing import CliRunner

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

    from scripts.test_data_downloader.manifest import TestDataset as TestDatasetType


def _load_dataset_manifest() -> ModuleType:
    manifest_path = Path(__file__).parents[1] / "scripts" / "test_data_downloader" / "manifest.py"
    spec = importlib.util.spec_from_file_location("manifest", manifest_path)
    if spec is None or spec.loader is None:
        msg = f"Could not import {manifest_path}"
        raise RuntimeError(msg)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_DATASET_MANIFEST = _load_dataset_manifest()
_TEST_ROOT = Path(__file__).parent

_READER_MARKS = {
    "atera",
    "codex",
    "cosmx",
    "curio",
    "dbit",
    "generic",
    "iss",
    "macsima",
    "mcmicro",
    "merscope",
    "phenocycler",
    "pyxa",
    "seqfish",
    "steinbock",
    "stereoseq",
    "visium",
    "visium_hd",
    "xenium",
}


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture
def link_outside_root(tmp_path_factory: pytest.TempPathFactory) -> Callable[[Path], Path]:
    """Return a function that moves a dataset file to an external store and links it back.

    The moved file is named by a content hash without a suffix, as in a DVC
    cache or git-annex object store, so readers must keep the link's own name.
    """
    store = tmp_path_factory.mktemp("object-store")

    def _link_outside_root(artifact: Path) -> Path:
        target = store / hashlib.sha256(artifact.read_bytes()).hexdigest()
        artifact.rename(target)
        artifact.symlink_to(target)
        return target

    return _link_outside_root


@pytest.fixture(scope="session")
def test_data_dir() -> Path:
    """Return the directory containing optional test datasets."""
    return Path(os.environ.get("SPATIALDATA_IO_TEST_DATA_DIR", "data"))


@pytest.fixture
def require_test_dataset(test_data_dir: Path) -> Callable[[str], Path]:
    """Return a dataset path or skip the test if the dataset is unavailable."""

    def _require_test_dataset(dataset_key: str) -> Path:
        dataset = cast("TestDatasetType", _DATASET_MANIFEST.get_dataset(dataset_key))
        path: Path = test_data_dir / dataset.extracted_dir
        if dataset.test_path:
            path = path / dataset.test_path
        if not path.is_dir():
            pytest.skip(
                f"Test data for {dataset_key!r} not found at {path!s}. "
                f"Download it with `uv run python scripts/test_data_downloader --dataset {dataset_key}` or set "
                "SPATIALDATA_IO_TEST_DATA_DIR."
            )
        return path

    return _require_test_dataset


def _reader_for_test(path: Path) -> str | None:
    parts = path.parts
    if len(parts) >= 4 and parts[1] in {"readers", "experimental"}:
        reader = parts[2]
    elif parts[:-1] == ("unit", "cli", "commands"):
        reader = path.stem.removeprefix("test_")
    else:
        return None
    return reader if reader in _READER_MARKS else None


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Apply scope, interface, reader, and dataset markers before selection."""
    for item in items:
        if not item.path.is_relative_to(_TEST_ROOT):
            continue
        path = item.path.relative_to(_TEST_ROOT)
        parts = path.parts
        scope = parts[0]
        if scope not in {"unit", "integration"}:
            continue

        markers = [scope]
        if parts[:2] == ("unit", "cli") or (scope == "integration" and path.name == "test_cli.py"):
            markers.append("cli")
        reader = _reader_for_test(path)
        if reader is not None:
            markers.append(reader)
        if "require_test_dataset" in getattr(item, "fixturenames", ()):
            markers.append("data")
        for marker in markers:
            if item.get_closest_marker(marker) is None:
                item.add_marker(getattr(pytest.mark, marker))
