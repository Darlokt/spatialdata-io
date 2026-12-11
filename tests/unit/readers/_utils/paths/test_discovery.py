"""Tests for deterministic reader filesystem primitives."""

from __future__ import annotations

import errno
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths.discovery import list_directory, optional_unique_path, require_unique_path

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pytest_mock import MockerFixture

_CONTEXT = ReaderErrorContext(reader="test_reader", artifact="test_artifact", detected_version="2")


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

        result = list_directory(tmp_path, context=_CONTEXT)

        assert result == tuple(tmp_path / name for name in (".hidden", "B.csv", "a", "a-b", "a.csv", "b.csv"))

    def test_skips_apple_double_companions_only(self, tmp_path: Path) -> None:
        for name in ("._Roi1_CellxGene.csv", "Roi1_CellxGene.csv", ".DS_Store", "._", "_._x", "x._y", "._.__"):
            (tmp_path / name).touch()
        (tmp_path / "._directory").mkdir()

        result = list_directory(tmp_path, context=_CONTEXT)

        assert [path.name for path in result] == [".DS_Store", "Roi1_CellxGene.csv", "_._x", "x._y"]

    def test_lists_an_empty_directory(self, tmp_path: Path) -> None:
        assert list_directory(tmp_path, context=_CONTEXT) == ()

    def test_does_not_resolve_symlinks(self, tmp_path: Path) -> None:
        (tmp_path / "target").mkdir()
        (tmp_path / "link").symlink_to(tmp_path / "target", target_is_directory=True)
        (tmp_path / "dangling").symlink_to(tmp_path / "missing")

        result = list_directory(tmp_path, context=_CONTEXT)

        assert result == (tmp_path / "dangling", tmp_path / "link", tmp_path / "target")

    def test_recursive_lists_every_entry_except_apple_double(self, tmp_path: Path) -> None:
        (tmp_path / "pca" / "graph").mkdir(parents=True)
        (tmp_path / "pca" / "graph" / "projection.csv").touch()
        (tmp_path / "pca" / "graph" / "._projection.csv").touch()
        (tmp_path / "._skipped").mkdir()
        (tmp_path / "._skipped" / "inner.csv").touch()
        (tmp_path / "top.csv").touch()

        result = list_directory(tmp_path, context=_CONTEXT, recursive=True)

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

        assert list_directory(root, context=_CONTEXT, recursive=True) == (root / "link",)

    @pytest.mark.parametrize("kind", ["missing", "file"])
    def test_contextualizes_listing_error(self, tmp_path: Path, kind: str) -> None:
        directory = tmp_path / kind
        if kind == "file":
            directory.touch()

        with pytest.raises(OSError, match=re.escape(str(directory))) as raised:
            list_directory(directory, context=_CONTEXT)

        assert isinstance(raised.value, FileNotFoundError if kind == "missing" else NotADirectoryError)
        assert raised.value.__notes__ == [f"While handling {_CONTEXT.describe(path=directory)}."]

    @_UNREADABLE_SKIP
    @pytest.mark.parametrize("recursive", [False, True])
    def test_unreadable_directory_raises_with_context(self, unreadable: Path, *, recursive: bool) -> None:
        with pytest.raises(PermissionError) as raised:
            list_directory(unreadable, context=_CONTEXT, recursive=recursive)

        assert raised.value.errno == errno.EACCES
        assert raised.value.filename == str(unreadable)
        assert len(raised.value.__notes__) == 1
        assert "test_reader" in raised.value.__notes__[0]
        assert str(unreadable) in raised.value.__notes__[0]

    @_UNREADABLE_SKIP
    def test_recursive_listing_does_not_skip_an_unreadable_subdirectory(self, unreadable: Path) -> None:
        root = unreadable.parent

        with pytest.raises(PermissionError) as raised:
            list_directory(root, context=_CONTEXT, recursive=True)

        assert raised.value.filename == str(unreadable)
        assert str(root) in raised.value.__notes__[0]

    def test_hidden_directories_are_listed_but_not_entered_on_request(self, tmp_path: Path) -> None:
        (tmp_path / ".cache" / "nested").mkdir(parents=True)
        (tmp_path / ".cache" / "inner.csv").touch()
        (tmp_path / "run" / ".git").mkdir(parents=True)
        (tmp_path / "run" / ".git" / "HEAD").touch()
        (tmp_path / "run" / ".hidden.csv").touch()
        (tmp_path / "run" / "._companion.csv").touch()

        result = list_directory(tmp_path, context=_CONTEXT, recursive=True, enter_hidden_directories=False)

        assert result == (
            tmp_path / ".cache",
            tmp_path / "run",
            tmp_path / "run" / ".git",
            tmp_path / "run" / ".hidden.csv",
        )

    def test_hidden_root_is_always_listed(self, tmp_path: Path) -> None:
        (tmp_path / ".root").mkdir()
        (tmp_path / ".root" / "a.csv").touch()

        result = list_directory(tmp_path / ".root", context=_CONTEXT, recursive=True, enter_hidden_directories=False)

        assert result == (tmp_path / ".root" / "a.csv",)

    def test_not_entering_hidden_directories_requires_recursion(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match=r"enter_hidden_directories=False requires recursive=True\."):
            list_directory(tmp_path, context=_CONTEXT, enter_hidden_directories=False)

    @_UNREADABLE_SKIP
    def test_unreadable_hidden_subdirectory_fails_only_when_entered(self, tmp_path: Path) -> None:
        hidden = tmp_path / ".cache"
        hidden.mkdir()
        (tmp_path / "a.csv").touch()
        hidden.chmod(0o000)
        try:
            with pytest.raises(PermissionError) as raised:
                list_directory(tmp_path, context=_CONTEXT, recursive=True)
            result = list_directory(tmp_path, context=_CONTEXT, recursive=True, enter_hidden_directories=False)
        finally:
            hidden.chmod(0o755)

        assert raised.value.filename == str(hidden)
        assert result == (hidden, tmp_path / "a.csv")

    @_UNREADABLE_SKIP
    def test_unreadable_visible_subdirectory_still_raises_without_hidden_entry(self, unreadable: Path) -> None:
        root = unreadable.parent

        with pytest.raises(PermissionError) as raised:
            list_directory(root, context=_CONTEXT, recursive=True, enter_hidden_directories=False)

        assert raised.value.filename == str(unreadable)
        assert raised.value.__notes__ == [f"While handling {_CONTEXT.describe(path=root)}."]


class TestRequireUniquePath:
    def test_rejects_zero_candidates_with_search_path(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError) as raised:
            require_unique_path((), context=_CONTEXT, search_path=tmp_path)

        assert raised.value.filename == str(tmp_path)
        assert "exactly one candidate" in str(raised.value)

    def test_returns_sole_candidate_without_sorting(self, tmp_path: Path, mocker: MockerFixture) -> None:
        candidate = Path("missing.csv")
        ordered = mocker.patch("builtins.sorted")

        assert require_unique_path((candidate,), context=_CONTEXT, search_path=tmp_path) is candidate
        ordered.assert_not_called()

    def test_reports_all_conflicts_in_order_and_keeps_aliases(self, tmp_path: Path) -> None:
        target = tmp_path / "target"
        target.touch()
        first = tmp_path / "z"
        second = tmp_path / "a"
        first.symlink_to(target)
        second.symlink_to(target)

        with pytest.raises(ReaderFormatError) as raised:
            require_unique_path((first, second), context=_CONTEXT, search_path=tmp_path)

        assert raised.value.path == tmp_path
        assert str(raised.value).index(str(second)) < str(raised.value).index(str(first))
        assert raised.value.found.startswith("2 candidates")

    def test_consumes_iterable_once_and_contextualizes_errors(self, tmp_path: Path) -> None:
        values = _OneShotPaths((Path("only"),))
        assert require_unique_path(values, context=_CONTEXT, search_path=tmp_path) == Path("only")
        assert values.iterations == 1

        error = PermissionError("scan denied")
        with pytest.raises(PermissionError) as raised:
            require_unique_path(_OneShotPaths((), error=error), context=_CONTEXT, search_path=tmp_path)
        assert raised.value is error
        assert raised.value.__notes__


class TestOptionalUniquePath:
    def test_returns_none_or_sole_candidate(self, tmp_path: Path) -> None:
        assert optional_unique_path((), context=_CONTEXT, search_path=tmp_path) is None
        candidate = Path("candidate")
        assert optional_unique_path((candidate,), context=_CONTEXT, search_path=tmp_path) is candidate

    def test_reports_ordered_conflicts_and_iteration_error(self, tmp_path: Path) -> None:
        with pytest.raises(ReaderFormatError) as raised:
            optional_unique_path((Path("z"), Path("a")), context=_CONTEXT, search_path=tmp_path)
        assert raised.value.expected == "zero or one candidate"
        assert str(raised.value).index("'a'") < str(raised.value).index("'z'")

        error = PermissionError("scan denied")
        with pytest.raises(PermissionError) as iteration:
            optional_unique_path(_OneShotPaths((), error=error), context=_CONTEXT, search_path=tmp_path)
        assert iteration.value.__notes__
