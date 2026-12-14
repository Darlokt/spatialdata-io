from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
from click.testing import CliRunner

from tests._readers import READERS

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
        # These local demos are absent from the manifest pending STOmics permission for automated downloads.
        if dataset_key in {"stereoseq_mouse_eyeball", "stereoseq_mouse_kidney_saw7"}:
            local_path = test_data_dir / dataset_key
            if not local_path.is_dir():
                pytest.skip(f"Local STOmics demo not found at {local_path}. Automatic downloads are disabled.")
            return local_path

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
    return reader if reader in READERS else None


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


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--check-reader-collection",
        action="store_true",
        help="Require offline API examples and command, alignment and CLI integration tests in this selection.",
    )


def _check_docstring_collection(items: list[pytest.Item]) -> None:
    # Load the public namespaces only for the full check, keeping focused collection lazy.
    packages = ("spatialdata_io", "spatialdata_io.experimental", "spatialdata_io.converters.legacy_anndata")
    missing = {name for package in packages for name in importlib.import_module(package).__all__}
    for item in items:
        if item.get_closest_marker("integration") is None or not item.name.startswith("test_docstring_"):
            continue
        if "run_docstring" not in getattr(item, "fixturenames", ()):
            continue
        if any(item.get_closest_marker(mark) for mark in ("data", "skip", "skipif", "xfail")):
            continue
        missing.discard(item.name.removeprefix("test_docstring_"))
    if missing:
        msg = f"Missing offline docstring tests for {sorted(missing)}"
        raise pytest.UsageError(msg)


def pytest_collection_finish(session: pytest.Session) -> None:
    """Check the complete offline CI selection once without parsing pytest output."""
    if not session.config.getoption("--check-reader-collection"):
        return
    _check_docstring_collection(session.items)
    missing = {kind: set(READERS) for kind in ("command", "alignment", "workflow")}
    for item in session.items:
        if item.get_closest_marker("cli") is None or item.get_closest_marker("data") is not None:
            continue
        if item.get_closest_marker("integration") is not None:
            kind = "workflow"
        elif item.path.parent.name == "commands":
            kind = "command"
        elif item.path.name == "test_cli_alignment.py":
            kind = "alignment"
        else:
            continue
        missing[kind].difference_update(mark.name for mark in item.iter_markers())

    for kind, readers in missing.items():
        if readers:
            msg = f"Missing offline CLI {kind} tests for {sorted(readers)}"
            raise pytest.UsageError(msg)
