"""Tests for deterministic reader filesystem primitives."""

from __future__ import annotations

import errno
import os
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.discovery import list_directory, optional_unique_path, require_unique_path

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from pytest_mock import MockerFixture


class _OneShotPaths:
    def __init__(self, values: tuple[Path, ...], *, error: OSError | None = None) -> None:
        self._values = values
        self._error = error
        self.iterations = 0

    def __iter__(self) -> Iterator[Path]:
        self.iterations += 1
        if self.iterations > 1:
            message = "Iterable was consumed more than once."
            raise RuntimeError(message)
        yield from self._values
        if self._error is not None:
            raise self._error


_UNREADABLE_SKIP = pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0, reason="directory permissions do not restrict root"
)


@pytest.fixture
def unreadable(tmp_path: Path) -> Iterator[Path]:
    """Yield a directory that cannot be listed, restoring its permissions afterwards."""
    directory = tmp_path / "unreadable"
    directory.mkdir()
    (directory / "file").touch()
    directory.chmod(0o000)
    try:
        yield directory
    finally:
        directory.chmod(0o755)


class TestListDirectory:
    def test_lists_files_and_directories_in_lexical_order(self, tmp_path: Path) -> None:
        for name in ("b.csv", "a-b", ".hidden", "B.csv", "a.csv"):
            (tmp_path / name).touch()
        (tmp_path / "a").mkdir()

        result = list_directory(tmp_path)

        assert result == tuple(tmp_path / name for name in (".hidden", "B.csv", "a", "a-b", "a.csv", "b.csv"))

    def test_skips_apple_double_companions_only(self, tmp_path: Path) -> None:
        for name in ("._Roi1_CellxGene.csv", "Roi1_CellxGene.csv", ".DS_Store", "._", "_._x", "x._y", "._.__"):
            (tmp_path / name).touch()
        (tmp_path / "._directory").mkdir()

        result = list_directory(tmp_path)

        assert [path.name for path in result] == [".DS_Store", "Roi1_CellxGene.csv", "_._x", "x._y"]

    def test_lists_an_empty_directory(self, tmp_path: Path) -> None:
        assert list_directory(tmp_path) == ()

    def test_does_not_resolve_symlinks(self, tmp_path: Path) -> None:
        (tmp_path / "target").mkdir()
        (tmp_path / "link").symlink_to(tmp_path / "target", target_is_directory=True)
        (tmp_path / "dangling").symlink_to(tmp_path / "missing")

        result = list_directory(tmp_path)

        assert result == (tmp_path / "dangling", tmp_path / "link", tmp_path / "target")

    def test_recursive_lists_every_entry_except_apple_double(self, tmp_path: Path) -> None:
        (tmp_path / "pca" / "graph").mkdir(parents=True)
        (tmp_path / "pca" / "graph" / "projection.csv").touch()
        (tmp_path / "pca" / "graph" / "._projection.csv").touch()
        (tmp_path / "._skipped").mkdir()
        (tmp_path / "._skipped" / "inner.csv").touch()
        (tmp_path / "top.csv").touch()

        result = list_directory(tmp_path, recursive=True)

        assert result == (
            tmp_path / "pca",
            tmp_path / "pca" / "graph",
            tmp_path / "pca" / "graph" / "projection.csv",
            tmp_path / "top.csv",
        )

    def test_recursive_does_not_enter_symlinked_directories(self, tmp_path: Path) -> None:
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "inner.csv").touch()
        root = tmp_path / "root"
        root.mkdir()
        (root / "link").symlink_to(outside, target_is_directory=True)

        assert list_directory(root, recursive=True) == (root / "link",)

    @pytest.mark.parametrize("kind", ["missing", "file"])
    def test_listing_error_preserves_filename(self, tmp_path: Path, kind: str) -> None:
        directory = tmp_path / kind
        if kind == "file":
            directory.touch()

        with pytest.raises(FileNotFoundError if kind == "missing" else NotADirectoryError) as raised:
            list_directory(directory)

        assert raised.value.filename == str(directory)

    @_UNREADABLE_SKIP
    @pytest.mark.parametrize("recursive", [False, True])
    def test_unreadable_directory_preserves_native_error(self, unreadable: Path, *, recursive: bool) -> None:
        with pytest.raises(PermissionError) as raised:
            list_directory(unreadable, recursive=recursive)

        assert raised.value.errno == errno.EACCES
        assert raised.value.filename == str(unreadable)

    @_UNREADABLE_SKIP
    @pytest.mark.parametrize("enter_hidden", [False, True])
    def test_recursive_listing_propagates_unreadable_subdirectory(
        self, unreadable: Path, *, enter_hidden: bool
    ) -> None:
        root = unreadable.parent

        with pytest.raises(PermissionError) as raised:
            list_directory(root, recursive=True, enter_hidden_directories=enter_hidden)

        assert raised.value.filename == str(unreadable)

    def test_hidden_directories_are_listed_but_not_entered_on_request(self, tmp_path: Path) -> None:
        (tmp_path / ".cache" / "nested").mkdir(parents=True)
        (tmp_path / ".cache" / "inner.csv").touch()
        (tmp_path / "run" / ".git").mkdir(parents=True)
        (tmp_path / "run" / ".git" / "HEAD").touch()
        (tmp_path / "run" / ".hidden.csv").touch()
        (tmp_path / "run" / "._companion.csv").touch()

        result = list_directory(tmp_path, recursive=True, enter_hidden_directories=False)

        assert result == (
            tmp_path / ".cache",
            tmp_path / "run",
            tmp_path / "run" / ".git",
            tmp_path / "run" / ".hidden.csv",
        )

    def test_hidden_root_is_always_listed(self, tmp_path: Path) -> None:
        (tmp_path / ".root").mkdir()
        (tmp_path / ".root" / "a.csv").touch()

        result = list_directory(tmp_path / ".root", recursive=True, enter_hidden_directories=False)

        assert result == (tmp_path / ".root" / "a.csv",)

    def test_not_entering_hidden_directories_requires_recursion(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match=r"enter_hidden_directories=False requires recursive=True\."):
            list_directory(tmp_path, enter_hidden_directories=False)

    @_UNREADABLE_SKIP
    def test_unreadable_hidden_subdirectory_fails_only_when_entered(self, tmp_path: Path) -> None:
        hidden = tmp_path / ".cache"
        hidden.mkdir()
        (tmp_path / "a.csv").touch()
        hidden.chmod(0o000)
        try:
            with pytest.raises(PermissionError) as raised:
                list_directory(tmp_path, recursive=True)
            result = list_directory(tmp_path, recursive=True, enter_hidden_directories=False)
        finally:
            hidden.chmod(0o755)

        assert raised.value.filename == str(hidden)
        assert result == (hidden, tmp_path / "a.csv")


class TestRequireUniquePath:
    def test_rejects_zero_candidates_with_search_path(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError) as raised:
            require_unique_path((), search_path=tmp_path)

        assert raised.value.filename == str(tmp_path)
        assert "exactly one candidate" in str(raised.value)

    def test_returns_sole_candidate_without_sorting(self, tmp_path: Path, mocker: MockerFixture) -> None:
        candidate = Path("missing.csv")
        ordered = mocker.patch("builtins.sorted")

        assert require_unique_path((candidate,), search_path=tmp_path) is candidate
        ordered.assert_not_called()


class TestOptionalUniquePath:
    def test_returns_none_or_sole_candidate(self, tmp_path: Path) -> None:
        assert optional_unique_path((), search_path=tmp_path) is None
        candidate = Path("candidate")
        assert optional_unique_path((candidate,), search_path=tmp_path) is candidate


@pytest.mark.parametrize("select", [require_unique_path, optional_unique_path])
class TestUniqueCandidates:
    def test_reports_all_conflicts_in_order_and_keeps_aliases(
        self, tmp_path: Path, select: Callable[..., Path | None]
    ) -> None:
        target = tmp_path / "target"
        target.touch()
        first = tmp_path / "z"
        second = tmp_path / "a"
        first.symlink_to(target)
        second.symlink_to(target)

        with pytest.raises(ReaderFormatError) as raised:
            select((first, second), search_path=tmp_path)

        assert any(str(tmp_path) in note for note in raised.value.__notes__)
        assert str(raised.value).index(str(second)) < str(raised.value).index(str(first))
        assert "2 candidates" in str(raised.value)

    def test_consumes_iterable_once_and_propagates_iteration_errors(
        self, tmp_path: Path, select: Callable[..., Path | None]
    ) -> None:
        values = _OneShotPaths((Path("only"),))
        assert select(values, search_path=tmp_path) == Path("only")
        assert values.iterations == 1

        error = PermissionError("scan denied")
        with pytest.raises(PermissionError) as raised:
            select(_OneShotPaths((), error=error), search_path=tmp_path)
        assert raised.value is error
