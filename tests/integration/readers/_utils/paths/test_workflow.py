"""Composition tests for reader-owned layout discovery."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import (
    DatasetRoot,
)
from spatialdata_io.readers._utils.paths.discovery import list_directory, require_unique_path

if TYPE_CHECKING:
    from spatialdata_io.readers._utils.counts.h5 import read_10x_h5
    from spatialdata_io.readers._utils.image.jpeg import read_jpeg
    from spatialdata_io.readers._utils.image.png import read_png
    from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactDirectory, ArtifactFile, PathPolicy

    def _consumer_type_contract(
        file_path: ArtifactFile,
        directory: ArtifactDirectory,
        root: DatasetRoot,
    ) -> None:
        """Prove that validated paths compose with current ecosystem boundaries."""
        _ = read_10x_h5(file_path, context=_CONTEXT)
        _ = directory.iterdir()
        _ = root.path.iterdir()
        _ = inspect_tiff(file_path, context=_RASTER_CONTEXT)
        _ = read_png(file_path, context=_RASTER_CONTEXT)
        _ = read_jpeg(file_path, context=_RASTER_CONTEXT)


_RASTER_CONTEXT = ReaderErrorContext("test", "raster")
_CONTEXT = ReaderErrorContext(reader="example", artifact="counts")


def _annexed_dataset(tmp_path: Path) -> tuple[Path, Path]:
    """Build a git-annex style dataset whose files link into an object store outside the root."""
    repository = tmp_path / "repository"
    objects = repository / ".git" / "annex" / "objects" / "Xk" / "4m"
    objects.mkdir(parents=True)
    target = objects / "SHA256E-s9--5e1f.csv"
    target.write_text("a,b\n1,2\n")
    root = repository / "dataset"
    (root / "outs").mkdir(parents=True)
    (root / "outs" / "counts.csv").symlink_to(target)
    (root / "notes.txt").touch()
    return root, target


class TestPathWorkflow:
    def test_discovers_and_validates_one_file(self, tmp_path: Path) -> None:
        (tmp_path / "notes.txt").touch()
        counts = tmp_path / "counts.csv"
        counts.touch()
        root = DatasetRoot.open(tmp_path, context=_CONTEXT, path_policy="strict")

        entries = list_directory(root.path, context=_CONTEXT)
        selected = root.unique_file((p for p in entries if p.suffix == ".csv"), context=_CONTEXT)
        assert selected == counts.resolve()
        with pytest.raises(FileNotFoundError) as missing:
            root.unique_file([], context=_CONTEXT)
        assert missing.value.filename == str(root.path)
        with pytest.raises(ReaderFormatError, match="2 candidates") as ambiguous:
            root.unique_file(entries, context=_CONTEXT)
        assert ambiguous.value.path == root.path

    def test_relative_project_allows_sibling_but_independent_root_does_not(self, tmp_path: Path) -> None:
        project = DatasetRoot.open(tmp_path, context=_CONTEXT, path_policy="strict")
        folder = tmp_path / "data"
        folder.mkdir()
        sibling = tmp_path / "shared.csv"
        sibling.touch()
        (folder / "counts.csv").symlink_to(sibling)
        owner, directory = project.caller_directory("data", context=_CONTEXT)
        (entry,) = list_directory(directory, context=_CONTEXT)
        assert owner.file(entry, context=_CONTEXT) == sibling.resolve()
        absolute, _ = project.caller_directory(folder, context=_CONTEXT)
        assert absolute == project.caller_root("data", context=_CONTEXT)
        with pytest.raises(ReaderFormatError, match="resolving outside"):
            absolute.file(entry, context=_CONTEXT)

    def test_list_under_staged_ancestor(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        project = tmp_path / "project"
        project.mkdir()
        (tmp_path / "cache/mex").mkdir(parents=True)
        (tmp_path / "cache/mex/counts.csv").touch()
        (project / "staged").symlink_to(tmp_path / "cache", target_is_directory=True)
        monkeypatch.chdir(tmp_path)
        root = DatasetRoot.open(project, context=_CONTEXT, path_policy="relaxed")
        owner, folder = root.caller_directory("staged/mex", context=_CONTEXT)
        (entry,) = list_directory(folder, context=_CONTEXT)
        assert owner is root
        assert owner.file(entry, context=_CONTEXT) == project.resolve() / "staged/mex/counts.csv"

    def test_discovers_and_validates_one_directory(self, tmp_path: Path) -> None:
        context = ReaderErrorContext(reader="example", artifact="analysis outputs")
        analysis = tmp_path / "analysis-v2"
        analysis.mkdir()
        (tmp_path / "analysis-notes.txt").touch()
        root = DatasetRoot.open(tmp_path, context=context, path_policy="strict")

        selected = require_unique_path(
            (path for path in root.path.iterdir() if path.name.startswith("analysis-") and path.suffix == ""),
            context=context,
            search_path=root.path,
        )

        assert root.directory(selected, context=context) == analysis.resolve()

    def test_canonical_result_is_stable_after_alias_retarget(self, tmp_path: Path) -> None:
        context = ReaderErrorContext(reader="example", artifact="transcripts")
        internal = tmp_path / "internal.csv"
        internal.write_text("internal")
        external = tmp_path / "external.csv"
        external.write_text("external")
        alias = tmp_path / "transcripts.csv"
        alias.symlink_to(internal)
        root = DatasetRoot.open(tmp_path, context=context, path_policy="strict")

        validated = root.file(alias, context=context)
        alias.unlink()
        alias.symlink_to(external)

        assert validated.read_text() == "internal"


class TestAnnexedDatasetWorkflow:
    """One annexed dataset under both policies: the root decides, discovery code is unchanged."""

    @staticmethod
    def _discover(path: Path, path_policy: PathPolicy) -> ArtifactFile:
        root = DatasetRoot.open(path, context=_CONTEXT, path_policy=path_policy)
        outs = root.directory("outs", context=_CONTEXT)
        candidate = require_unique_path(
            (entry for entry in outs.iterdir() if entry.suffix == ".csv"), context=_CONTEXT, search_path=outs
        )
        return root.file(candidate, context=_CONTEXT)

    def test_strict_rejects_the_annexed_artifact(self, tmp_path: Path) -> None:
        root, target = _annexed_dataset(tmp_path)

        with pytest.raises(ReaderFormatError, match="resolving outside the dataset root") as raised:
            self._discover(root, "strict")

        assert str(target) in str(raised.value)
        assert raised.value.path == root.resolve() / "outs" / "counts.csv"

    def test_relaxed_reads_the_annexed_artifact_under_its_dataset_name(self, tmp_path: Path) -> None:
        root, _ = _annexed_dataset(tmp_path)

        counts = self._discover(root, "relaxed")

        assert counts == root.resolve() / "outs" / "counts.csv"
        assert counts.read_text() == "a,b\n1,2\n"

    @pytest.mark.parametrize("path_policy", ["strict", "relaxed"])
    def test_metadata_named_escapes_are_rejected_under_both_policies(
        self, tmp_path: Path, path_policy: PathPolicy
    ) -> None:
        path, target = _annexed_dataset(tmp_path)
        root = DatasetRoot.open(path, context=_CONTEXT, path_policy=path_policy)
        escapes = (Path("..") / ".git" / "annex" / "objects" / "Xk" / "4m" / target.name, str(target))

        for escape in escapes:
            with pytest.raises(ReaderFormatError, match="lexically outside the dataset root"):
                root.file(escape, context=_CONTEXT)

    @pytest.mark.parametrize("path_policy", ["strict", "relaxed"])
    def test_caller_overrides_under_both_policies(self, tmp_path: Path, path_policy: PathPolicy) -> None:
        path, target = _annexed_dataset(tmp_path)
        root = DatasetRoot.open(path, context=_CONTEXT, path_policy=path_policy)

        # Absolute caller paths are unrestricted and keep the name the caller gave.
        assert root.caller_file(target, context=_CONTEXT) == target
        assert root.caller_file(path / "outs" / "counts.csv", context=_CONTEXT).name == "counts.csv"
        with pytest.raises(ReaderFormatError, match="lexically outside the dataset root"):
            root.caller_file(Path("..") / ".git", context=_CONTEXT)
        # Relative caller paths follow the root's policy.
        if path_policy == "strict":
            with pytest.raises(ReaderFormatError, match="resolving outside the dataset root"):
                root.caller_file("outs/counts.csv", context=_CONTEXT)
        else:
            counts = root.caller_file("outs/counts.csv", context=_CONTEXT)
            assert counts == path.resolve() / "outs" / "counts.csv"
            assert counts.read_text() == "a,b\n1,2\n"
