"""Tests for the narrow reader-facing path package surface."""

from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError
from inspect import getattr_static
from pathlib import Path

import pytest

from spatialdata_io.readers._utils.paths import artifacts


class TestPathsPackage:
    def test_artifact_types_are_allocation_free_path_markers(self) -> None:
        path = Path("artifact")
        directory = artifacts.ArtifactDirectory(path)
        file = artifacts.ArtifactFile(path)

        assert directory is path
        assert file is path
        assert getattr_static(artifacts.ArtifactDirectory, "__supertype__") is Path
        assert getattr_static(artifacts.ArtifactFile, "__supertype__") is Path
        assert artifacts.ArtifactDirectory is not artifacts.ArtifactFile

    def test_dataset_root_is_an_immutable_directory_and_policy_pair(self) -> None:
        root = artifacts.DatasetRoot(artifacts.ArtifactDirectory(Path("root")), "relaxed")

        assert root.path == Path("root")
        assert root.path_policy == "relaxed"
        assert not hasattr(root, "__dict__")
        with pytest.raises(FrozenInstanceError):
            root.path_policy = "strict"  # pyrefly: ignore[read-only] - Frozen runtime contract.

    @pytest.mark.parametrize("package", ["readers", "experimental"])
    def test_only_artifacts_module_mints_validated_path_markers(self, package: str) -> None:
        repository_root = Path(__file__).resolve().parents[5]
        readers = repository_root / "src" / "spatialdata_io" / package
        assert readers.is_dir(), f"reader source directory does not exist: {readers}"
        constructors = {"ArtifactDirectory", "ArtifactFile", "DatasetRoot"}

        for path in readers.rglob("*.py"):
            if path == readers / "_utils" / "paths" / "artifacts.py":
                continue
            tree = ast.parse(path.read_text())
            calls: set[str] = set()
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                if isinstance(node.func, ast.Name):
                    name = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    name = node.func.attr
                else:
                    continue
                if name in constructors:
                    calls.add(name)
            assert not calls, f"{path} constructs validated path markers directly: {sorted(calls)}"

    @pytest.mark.parametrize("package", ["readers", "experimental"])
    def test_only_discovery_module_lists_directories(self, package: str) -> None:
        """Readers list through list_directory, which adds context and skips AppleDouble files."""
        repository_root = Path(__file__).resolve().parents[5]
        readers = repository_root / "src" / "spatialdata_io" / package
        listing = {"iterdir", "glob", "rglob", "walk", "scandir", "listdir"}

        for path in readers.rglob("*.py"):
            if path == readers / "_utils" / "paths" / "discovery.py":
                continue
            calls = {
                node.func.attr
                for node in ast.walk(ast.parse(path.read_text()))
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in listing
            }
            assert not calls, f"{path} lists a directory directly: {sorted(calls)}"
