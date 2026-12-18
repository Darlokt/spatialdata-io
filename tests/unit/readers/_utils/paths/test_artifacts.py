"""Tests for deterministic reader filesystem primitives."""

from __future__ import annotations

import errno
import os
from pathlib import Path
from typing import TYPE_CHECKING, assert_type

import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths import artifacts
from spatialdata_io.readers._utils.paths.artifacts import (
    ArtifactDirectory,
    ArtifactFile,
    DatasetRoot,
    PathPolicy,
    require_directory,
    require_file,
)

if TYPE_CHECKING:
    from pytest_mock import MockerFixture


def _root(path: Path, path_policy: PathPolicy = "strict") -> DatasetRoot:
    return DatasetRoot.open(path, path_policy=path_policy)


def _annexed(tmp_path: Path, name: str = "artifact.csv") -> tuple[Path, Path]:
    """Return a dataset root holding ``name`` as a git-annex style link to an external object."""
    root = tmp_path / "root"
    root.mkdir(exist_ok=True)
    objects = tmp_path / "annex" / "objects"
    objects.mkdir(parents=True, exist_ok=True)
    target = objects / "SHA256E-s7--0123abcd.csv"
    target.write_text("content")
    (root / name).symlink_to(target)
    return root, target


@pytest.fixture
def external_directory_link(tmp_path: Path) -> Path:
    root = tmp_path / "root"
    root.mkdir()
    external = tmp_path / "external"
    external.mkdir()
    link = root / "linked"
    link.symlink_to(external, target_is_directory=True)
    return link


def _static_return_contract(path: Path, root: DatasetRoot) -> None:
    """Exercise the complete nominal return contract for strict type checkers."""
    assert_type(DatasetRoot.open(path, path_policy="strict"), DatasetRoot)
    assert_type(root.path, ArtifactDirectory)
    assert_type(root.path_policy, PathPolicy)
    assert_type(require_file(path), ArtifactFile)
    assert_type(require_directory(path), ArtifactDirectory)
    assert_type(root.caller_file(path), ArtifactFile)
    assert_type(root.caller_directory(path), tuple[DatasetRoot, ArtifactDirectory])
    assert_type(root.caller_root(path), DatasetRoot)
    assert_type(root.subroot(path), DatasetRoot)
    assert_type(root.unique_file([path]), ArtifactFile)
    assert_type(root.file(path), ArtifactFile)
    assert_type(root.optional_file(path), ArtifactFile | None)
    assert_type(root.directory(path), ArtifactDirectory)
    assert_type(root.optional_directory(path), ArtifactDirectory | None)


class TestDatasetRootOpen:
    def test_returns_canonical_directory(self, tmp_path: Path) -> None:
        target = tmp_path / "target"
        target.mkdir()
        alias = tmp_path / "alias"
        alias.symlink_to(target, target_is_directory=True)

        result = DatasetRoot.open(alias, path_policy="strict")

        assert result.path == target.resolve()
        assert result.path.is_absolute()

    @pytest.mark.parametrize("path_policy", ["strict", "relaxed"])
    def test_records_the_path_policy(self, tmp_path: Path, path_policy: PathPolicy) -> None:
        assert _root(tmp_path, path_policy) == DatasetRoot(ArtifactDirectory(tmp_path.resolve()), path_policy)

    def test_expands_user_path(self, tmp_path: Path, mocker: MockerFixture) -> None:
        root = tmp_path / "root"
        root.mkdir()
        expanduser = mocker.patch.object(Path, "expanduser", autospec=True, return_value=root)

        assert DatasetRoot.open("~/root", path_policy="strict").path == root.resolve()
        expanduser.assert_called_once()

    @pytest.mark.parametrize(
        ("path_policy", "error", "message"),
        [
            (None, TypeError, "path_policy must be a string, not NoneType"),
            (b"strict", TypeError, "path_policy must be a string, not bytes"),
            ("Strict", ValueError, "path_policy must be 'strict' or 'relaxed', not 'Strict'"),
            ("lenient", ValueError, "path_policy must be 'strict' or 'relaxed', not 'lenient'"),
        ],
    )
    def test_rejects_invalid_policy_before_filesystem_access(
        self, tmp_path: Path, mocker: MockerFixture, path_policy: object, error: type[Exception], message: str
    ) -> None:
        resolve = mocker.spy(artifacts, "_resolve_existing")

        with pytest.raises(error, match=message):
            DatasetRoot.open(tmp_path / "missing", path_policy=path_policy)  # pyrefly: ignore[bad-argument-type] - Invalid runtime input.

        resolve.assert_not_called()

    def test_rejects_missing_root_with_standard_fields(self, tmp_path: Path) -> None:
        missing = tmp_path / "missing"

        with pytest.raises(FileNotFoundError) as raised:
            DatasetRoot.open(missing, path_policy="strict")

        assert raised.value.errno == errno.ENOENT
        assert raised.value.filename == str(missing)
        assert isinstance(raised.value.__cause__, FileNotFoundError)

    def test_rejects_file_root(self, tmp_path: Path) -> None:
        path = tmp_path / "file"
        path.touch()

        with pytest.raises(NotADirectoryError) as raised:
            DatasetRoot.open(path, path_policy="strict")

        assert raised.value.errno == errno.ENOTDIR
        assert raised.value.filename == str(path)

    def test_rejects_unsupported_root(self, tmp_path: Path) -> None:
        fifo = tmp_path / "fifo"
        os.mkfifo(fifo)

        with pytest.raises(ReaderFormatError, match="non-regular"):
            DatasetRoot.open(fifo, path_policy="strict")


class TestOpenInput:
    def test_directory_with_scan_suffix_and_relative_scan(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        directory = tmp_path / "run.qptiff"
        directory.mkdir()
        (directory / "scan.qptiff").touch()
        monkeypatch.chdir(tmp_path)
        root, override = DatasetRoot.open_input("run.qptiff", path_policy="strict")
        assert root == _root(directory)
        assert override is None
        assert DatasetRoot.open_input("run.qptiff/scan.qptiff", path_policy="strict") == (
            root,
            Path("scan.qptiff"),
        )
        scan = directory / "scan.qptiff"
        assert DatasetRoot.open_input(scan, path_policy="strict") == (root, scan)

    def test_policy_precedes_missing_input(self, tmp_path: Path) -> None:
        path = tmp_path / "missing"
        with pytest.raises(ValueError, match="path_policy"):
            DatasetRoot.open_input(path, path_policy="other")  # pyrefly: ignore[bad-argument-type] - Invalid policy.
        with pytest.raises(FileNotFoundError) as raised:
            DatasetRoot.open_input(path, path_policy="strict")
        assert raised.value.filename == str(path)


class TestRequireFile:
    def test_expands_standalone_filename(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        (tmp_path / "scan").touch()
        assert require_file("~/scan") == tmp_path.resolve() / "scan"

    def test_returns_canonical_target(self, tmp_path: Path) -> None:
        target = tmp_path / "target.data"
        target.touch()
        alias = tmp_path / "artifact.csv"
        alias.symlink_to(target)

        assert require_file(alias) == target.resolve()

    def test_rejects_missing_and_dangling_paths(self, tmp_path: Path) -> None:
        missing = tmp_path / "missing"
        with pytest.raises(FileNotFoundError) as raised:
            require_file(missing)
        assert raised.value.errno == errno.ENOENT
        assert raised.value.filename == str(missing)

        dangling = tmp_path / "dangling"
        dangling.symlink_to(missing)
        with pytest.raises(FileNotFoundError) as raised:
            require_file(dangling)
        assert raised.value.filename == str(dangling)
        assert isinstance(raised.value.__cause__, FileNotFoundError)
        assert raised.value.__cause__.filename == str(missing)

    def test_rejects_directory_and_unsupported_kind(self, tmp_path: Path) -> None:
        with pytest.raises(IsADirectoryError) as raised:
            require_file(tmp_path)
        assert raised.value.errno == errno.EISDIR
        assert raised.value.filename == str(tmp_path)

        fifo = tmp_path / "fifo"
        os.mkfifo(fifo)
        with pytest.raises(ReaderFormatError, match="non-regular"):
            require_file(fifo)

    def test_preserves_resolution_error(self, tmp_path: Path, mocker: MockerFixture) -> None:
        error = RuntimeError("symlink loop")
        mocker.patch.object(Path, "resolve", side_effect=error)

        with pytest.raises(RuntimeError) as raised:
            require_file(tmp_path / "file")

        assert raised.value is error

    def test_preserves_stat_error(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = tmp_path / "file"
        path.touch()
        error = PermissionError("denied")
        mocker.patch.object(Path, "stat", side_effect=error)

        with pytest.raises(PermissionError) as raised:
            require_file(path)

        assert raised.value is error

    def test_reports_target_disappearing_during_kind_check(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = tmp_path / "file"
        path.touch()
        mocker.patch.object(artifacts, "_resolve_existing", return_value=path)
        path.unlink()

        with pytest.raises(FileNotFoundError) as raised:
            require_file(path)
        assert raised.value.filename == str(path)
        assert isinstance(raised.value.__cause__, FileNotFoundError)


class TestRequireDirectory:
    def test_returns_canonical_target(self, tmp_path: Path) -> None:
        target = tmp_path / "target"
        target.mkdir()
        alias = tmp_path / "alias"
        alias.symlink_to(target, target_is_directory=True)

        assert require_directory(alias) == target.resolve()

    def test_rejects_file_missing_and_unsupported_kind(self, tmp_path: Path) -> None:
        file_path = tmp_path / "file"
        file_path.touch()
        with pytest.raises(NotADirectoryError):
            require_directory(file_path)
        with pytest.raises(FileNotFoundError):
            require_directory(tmp_path / "missing")

        fifo = tmp_path / "fifo"
        os.mkfifo(fifo)
        with pytest.raises(ReaderFormatError):
            require_directory(fifo)


class TestDatasetRootCallerFile:
    def test_accepts_relative_internal_and_absolute_external_files(self, tmp_path: Path) -> None:
        root_path = tmp_path / "root"
        root_path.mkdir()
        internal = root_path / "internal"
        internal.touch()
        external = tmp_path / "external"
        external.touch()
        root = _root(root_path)

        assert root.caller_file("internal") == internal.resolve()
        assert root.caller_file(external) == external.resolve()

    def test_expands_user_path(self, tmp_path: Path, mocker: MockerFixture) -> None:
        root_path = tmp_path / "root"
        root_path.mkdir()
        external = tmp_path / "external"
        external.touch()
        root = _root(root_path)
        expanduser = mocker.patch.object(Path, "expanduser", autospec=True, return_value=external)

        assert root.caller_file("~/external") == external.resolve()
        expanduser.assert_called_once()

    def test_rejects_relative_traversal_and_symlink_escape(self, tmp_path: Path) -> None:
        root_path = tmp_path / "root"
        root_path.mkdir()
        external = tmp_path / "external"
        external.touch()
        (root_path / "alias").symlink_to(external)
        root = _root(root_path)

        with pytest.raises(ReaderFormatError, match="outside the dataset root"):
            root.caller_file(Path("..") / "external")
        with pytest.raises(ReaderFormatError, match="outside the dataset root"):
            root.caller_file("alias")

    def test_relative_symlink_follows_the_root_path_policy(self, tmp_path: Path) -> None:
        root_path, _ = _annexed(tmp_path)

        with pytest.raises(ReaderFormatError, match="pass path_policy='relaxed'"):
            _root(root_path).caller_file("artifact.csv")
        result = _root(root_path, "relaxed").caller_file("artifact.csv")

        assert result == root_path.resolve() / "artifact.csv"
        assert result.read_text() == "content"

    @pytest.mark.parametrize("path_policy", ["strict", "relaxed"])
    def test_relative_traversal_is_rejected_under_both_policies(self, tmp_path: Path, path_policy: PathPolicy) -> None:
        root_path, target = _annexed(tmp_path)
        root = _root(root_path, path_policy)

        with pytest.raises(ReaderFormatError, match="lexically outside the dataset root"):
            root.caller_file(Path("..") / "annex" / "objects" / target.name)

    @pytest.mark.parametrize("path_policy", ["strict", "relaxed"])
    def test_keeps_the_given_name_under_both_policies(self, tmp_path: Path, path_policy: PathPolicy) -> None:
        root_path, _ = _annexed(tmp_path)
        cache = tmp_path / "dvc-cache" / "files" / "md5" / "ab"
        cache.mkdir(parents=True)
        entry = cache / "cdef0123"
        entry.write_text("cached")
        (root_path / "image.tif").symlink_to(entry)
        (root_path / "nested").mkdir()
        (root_path / "nested" / "real.csv").write_text("real")
        (root_path / "alias.csv").symlink_to(root_path / "nested" / "real.csv")
        root = _root(root_path, path_policy)

        # Absolute links keep the caller's name and suffix, wherever their suffixless target lies.
        absolute = root.caller_file(root_path / "image.tif")
        assert absolute == root_path.resolve() / "image.tif"
        assert absolute.suffix == ".tif"
        assert absolute.read_text() == "cached"
        # The suffixless cache entry itself keeps its own name.
        assert root.caller_file(entry) == entry.resolve()
        # A relative in-root alias keeps the alias name, not the target's.
        assert root.caller_file("alias.csv") == root_path.resolve() / "alias.csv"

    def test_rejects_missing_relative_traversal_before_resolution(self, tmp_path: Path, mocker: MockerFixture) -> None:
        root_path = tmp_path / "root"
        root_path.mkdir()
        root = _root(root_path)
        resolve = mocker.spy(artifacts, "_resolve_existing")

        with pytest.raises(ReaderFormatError, match="lexically outside the dataset root"):
            root.caller_file(Path("..") / "missing")

        resolve.assert_not_called()

    def test_rejects_directory(self, tmp_path: Path) -> None:
        with pytest.raises(IsADirectoryError):
            _root(tmp_path).caller_file(tmp_path)

    def test_resolves_the_path_and_its_parent_and_checks_kind_once(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = tmp_path / "file"
        path.touch()
        root = _root(tmp_path)
        resolve = mocker.spy(artifacts, "_resolve_existing")
        inspect_kind = mocker.spy(artifacts, "_require_resolved_kind")

        root.caller_file("file")

        assert [call.args[0] for call in resolve.call_args_list] == [path, tmp_path]
        inspect_kind.assert_called_once()


class TestDatasetRootCallerDirectory:
    def test_accepts_internal_and_external_directories(self, tmp_path: Path) -> None:
        root_path = tmp_path / "root"
        root_path.mkdir()
        internal = root_path / "internal"
        internal.mkdir()
        external = tmp_path / "external"
        external.mkdir()
        root = _root(root_path)

        assert root.caller_directory("internal") == (root, internal.resolve())
        assert root.caller_directory(external) == (_root(external), external.resolve())

    def test_independent_roots_respect_origin(self, external_directory_link: Path) -> None:
        link = external_directory_link
        root = _root(link.parent)
        with pytest.raises(ReaderFormatError, match="resolving outside"):
            root.caller_root(link.name)
        with pytest.raises(ReaderFormatError, match="lexically outside"):
            root.subroot(link.resolve())
        assert root.caller_root(link) == _root(link.resolve())
        relaxed = _root(link.parent, "relaxed")
        assert relaxed.caller_root(link.name) == _root(link.resolve(), "relaxed")
        assert relaxed.subroot(link) == _root(link.resolve(), "relaxed")

    def test_home_override_and_literal_metadata(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        (tmp_path / "project/~/store").mkdir(parents=True)
        (tmp_path / "store").mkdir()
        root = _root(tmp_path / "project")
        home = _root(tmp_path / "store")
        assert root.caller_directory("~/store") == (home, home.path)
        assert root.caller_root("~/store") == home
        assert root.subroot("~/store") == _root(root.path / "~/store")

    def test_rejects_file_and_relative_escape(self, tmp_path: Path) -> None:
        root_path = tmp_path / "root"
        root_path.mkdir()
        external = tmp_path / "external"
        external.mkdir()
        file_path = root_path / "file"
        file_path.touch()
        root = _root(root_path)

        with pytest.raises(NotADirectoryError):
            root.caller_directory("file")
        with pytest.raises(ReaderFormatError):
            root.caller_directory(Path("..") / "external")


class TestDatasetRootFile:
    def test_accepts_relative_and_absolute_internal_files(self, tmp_path: Path) -> None:
        path = tmp_path / "artifact"
        path.touch()
        root = _root(tmp_path)

        assert root.file("artifact") == path.resolve()
        assert root.file(path) == path.resolve()

    def test_rejects_external_and_symlink_escape(self, tmp_path: Path) -> None:
        root_path = tmp_path / "root"
        root_path.mkdir()
        external = tmp_path / "external"
        external.touch()
        (root_path / "alias").symlink_to(external)
        root = _root(root_path)

        with pytest.raises(ReaderFormatError):
            root.file(external)
        with pytest.raises(ReaderFormatError):
            root.file("alias")

    def test_rejects_missing_external_path_before_resolution(self, tmp_path: Path, mocker: MockerFixture) -> None:
        root_path = tmp_path / "root"
        root_path.mkdir()
        root = _root(root_path)
        resolve = mocker.spy(artifacts, "_resolve_existing")

        with pytest.raises(ReaderFormatError, match="lexically outside the dataset root"):
            root.file(tmp_path / "missing")

        resolve.assert_not_called()

    def test_strict_root_rejects_a_symlink_to_an_external_target(self, tmp_path: Path) -> None:
        root_path, _ = _annexed(tmp_path)

        with pytest.raises(ReaderFormatError, match="resolving outside the dataset root") as raised:
            _root(root_path).file("artifact.csv")

        assert "pass path_policy='relaxed'" in str(raised.value)
        assert any(str(root_path.resolve() / "artifact.csv") in note for note in raised.value.__notes__)

    def test_relaxed_root_accepts_a_symlink_and_keeps_its_name(self, tmp_path: Path) -> None:
        root_path, _ = _annexed(tmp_path)
        root = _root(root_path, "relaxed")

        result = root.file("artifact.csv")

        assert result == root_path.resolve() / "artifact.csv"
        assert result.suffix == ".csv"
        assert result.read_text() == "content"

    def test_relaxed_root_returns_internal_files_canonically(self, tmp_path: Path) -> None:
        nested = tmp_path / "nested"
        nested.mkdir()
        (nested / "artifact").touch()
        (tmp_path / "alias").symlink_to(nested, target_is_directory=True)

        result = _root(tmp_path, "relaxed").file("alias/artifact")

        assert result == nested.resolve() / "artifact"

    @pytest.mark.parametrize("path_policy", ["strict", "relaxed"])
    def test_rejects_lexical_escapes_under_both_policies(
        self, tmp_path: Path, mocker: MockerFixture, path_policy: PathPolicy
    ) -> None:
        root_path, target = _annexed(tmp_path)
        root = _root(root_path, path_policy)
        resolve = mocker.spy(artifacts, "_resolve_existing")

        for escape in (Path("..") / "annex" / "objects" / target.name, target, Path("nested/../../outside")):
            with pytest.raises(ReaderFormatError, match="lexically outside the dataset root"):
                root.file(escape)

        resolve.assert_not_called()

    def test_relaxed_root_still_checks_the_target(self, tmp_path: Path) -> None:
        root_path = tmp_path / "root"
        root_path.mkdir()
        external = tmp_path / "external"
        external.mkdir()
        (root_path / "directory_link").symlink_to(external, target_is_directory=True)
        (root_path / "dangling").symlink_to(tmp_path / "missing")
        root = _root(root_path, "relaxed")

        with pytest.raises(IsADirectoryError):
            root.file("directory_link")
        with pytest.raises(FileNotFoundError):
            root.file("dangling")

    def test_treats_tilde_literally(self, tmp_path: Path, mocker: MockerFixture) -> None:
        tilde_directory = tmp_path / "~vendor"
        tilde_directory.mkdir()
        artifact = tilde_directory / "artifact"
        artifact.touch()
        root = _root(tmp_path)
        expanduser = mocker.patch.object(Path, "expanduser", autospec=True)

        assert root.file("~vendor/artifact") == artifact.resolve()
        expanduser.assert_not_called()

    def test_rejects_directory(self, tmp_path: Path) -> None:
        with pytest.raises(IsADirectoryError):
            _root(tmp_path).file(tmp_path)


class TestDatasetRootDirectory:
    def test_accepts_internal_directory(self, tmp_path: Path) -> None:
        directory = tmp_path / "store.zarr"
        directory.mkdir()

        assert _root(tmp_path).directory("store.zarr") == directory.resolve()

    def test_policy_decides_symlinked_directories_and_their_members(self, tmp_path: Path) -> None:
        root_path = tmp_path / "root"
        root_path.mkdir()
        external = tmp_path / "external"
        external.mkdir()
        (external / "nested").mkdir()
        (external / "nested" / "member.csv").write_text("member")
        (root_path / "outputs").symlink_to(external, target_is_directory=True)

        with pytest.raises(ReaderFormatError, match="pass path_policy='relaxed'"):
            _root(root_path).directory("outputs")

        root = _root(root_path, "relaxed")
        directory = root.directory("outputs")
        nested = root.directory(directory / "nested")
        member = root.file(nested / "member.csv")

        assert directory == root_path.resolve() / "outputs"
        assert nested == directory / "nested"
        assert member == nested / "member.csv"
        assert member.read_text() == "member"

    def test_rejects_external_directory_and_file(self, tmp_path: Path) -> None:
        root_path = tmp_path / "root"
        root_path.mkdir()
        external = tmp_path / "external"
        external.mkdir()
        file_path = root_path / "file"
        file_path.touch()
        root = _root(root_path)

        with pytest.raises(ReaderFormatError):
            root.directory(external)
        with pytest.raises(NotADirectoryError):
            root.directory("file")


class TestDatasetRootOptionalFile:
    def test_returns_none_only_for_absent_leaf_with_valid_parent(self, tmp_path: Path) -> None:
        assert _root(tmp_path).optional_file("missing") is None

    def test_returns_canonical_existing_file(self, tmp_path: Path) -> None:
        target = tmp_path / "target"
        target.touch()
        (tmp_path / "alias").symlink_to(target)

        assert _root(tmp_path).optional_file("alias") == target.resolve()

    def test_follows_the_root_path_policy(self, tmp_path: Path) -> None:
        root_path, _ = _annexed(tmp_path)

        with pytest.raises(ReaderFormatError, match="pass path_policy='relaxed'"):
            _root(root_path).optional_file("artifact.csv")
        assert _root(root_path, "relaxed").optional_file("artifact.csv") == root_path.resolve() / "artifact.csv"

    @pytest.mark.parametrize("path_policy", ["strict", "relaxed"])
    def test_rejects_lexical_escape_even_when_absent(self, tmp_path: Path, path_policy: PathPolicy) -> None:
        root_path = tmp_path / "root"
        root_path.mkdir()

        with pytest.raises(ReaderFormatError, match="lexically outside the dataset root"):
            _root(root_path, path_policy).optional_file(Path("..") / "missing")

    @pytest.mark.parametrize("parent_state", ["missing", "dangling"])
    def test_rejects_missing_or_dangling_parent(self, tmp_path: Path, parent_state: str) -> None:
        parent = tmp_path / "parent"
        if parent_state == "dangling":
            parent.symlink_to(tmp_path / "missing", target_is_directory=True)

        with pytest.raises(FileNotFoundError) as raised:
            _root(tmp_path).optional_file("parent/artifact")
        assert raised.value.filename == str(parent)

    def test_checks_parent_containment_when_leaf_is_absent(self, external_directory_link: Path) -> None:
        root = external_directory_link.parent
        leaf = external_directory_link / "absent"
        with pytest.raises(ReaderFormatError, match="resolving outside the dataset root") as error:
            _root(root).optional_file(leaf)
        assert any(str(external_directory_link) in note for note in error.value.__notes__)
        assert _root(root, "relaxed").optional_file(leaf) is None

    def test_rejects_dangling_leaf_and_wrong_kind(self, tmp_path: Path) -> None:
        (tmp_path / "dangling").symlink_to(tmp_path / "missing")
        (tmp_path / "directory").mkdir()
        root = _root(tmp_path)

        with pytest.raises(FileNotFoundError):
            root.optional_file("dangling")
        with pytest.raises(IsADirectoryError):
            root.optional_file("directory")

    def test_preserves_lstat_error(self, tmp_path: Path, mocker: MockerFixture) -> None:
        root = _root(tmp_path)
        error = PermissionError("denied")
        mocker.patch.object(Path, "lstat", side_effect=error)

        with pytest.raises(PermissionError) as raised:
            root.optional_file("file")

        assert raised.value is error


class TestDatasetRootOptionalDirectory:
    def test_returns_none_for_absent_leaf(self, tmp_path: Path) -> None:
        assert _root(tmp_path).optional_directory("missing") is None

    def test_returns_canonical_existing_directory(self, tmp_path: Path) -> None:
        target = tmp_path / "target"
        target.mkdir()
        (tmp_path / "alias").symlink_to(target, target_is_directory=True)

        assert _root(tmp_path).optional_directory("alias") == target.resolve()

    def test_checks_parent_containment_when_leaf_is_absent(self, external_directory_link: Path) -> None:
        root = external_directory_link.parent
        leaf = external_directory_link / "absent"
        with pytest.raises(ReaderFormatError, match="resolving outside the dataset root") as error:
            _root(root).optional_directory(leaf)
        assert any(str(external_directory_link) in note for note in error.value.__notes__)
        assert _root(root, "relaxed").optional_directory(leaf) is None

    def test_rejects_missing_parent_file_and_dangling_leaf(self, tmp_path: Path) -> None:
        (tmp_path / "file").touch()
        (tmp_path / "dangling").symlink_to(tmp_path / "missing", target_is_directory=True)
        root = _root(tmp_path)

        with pytest.raises(FileNotFoundError) as raised:
            root.optional_directory("missing/directory")
        assert raised.value.filename == str(tmp_path / "missing")
        with pytest.raises(NotADirectoryError):
            root.optional_directory("file")
        with pytest.raises(FileNotFoundError):
            root.optional_directory("dangling")
