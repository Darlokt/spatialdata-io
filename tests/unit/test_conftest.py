"""Check the markers assigned before pytest applies a user's selection."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests import conftest

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


class _CollectedItem(pytest.Item):
    fixturenames: tuple[str, ...] = ()

    def runtest(self) -> None:
        """Provide a collected item for testing the collection hook."""


@pytest.mark.parametrize(
    ("relative", "expected"),
    [
        ("integration/readers/visium/test_reader.py", {"integration", "visium"}),
        ("integration/experimental/pyxa/test_cli.py", {"integration", "cli", "pyxa"}),
        ("unit/experimental/iss/test_layout.py", {"unit", "iss"}),
        ("unit/cli/commands/test_visium_hd.py", {"unit", "cli", "visium_hd"}),
        ("unit/cli/test_package.py", {"unit", "cli"}),
        ("unit/readers/_utils/test_names.py", {"unit"}),
    ],
)
def test_markers_are_relative_to_the_test_root(
    request: pytest.FixtureRequest, tmp_path: Path, mocker: MockerFixture, relative: str, expected: set[str]
) -> None:
    root = tmp_path / "unit" / "cli" / "codex" / "tests"
    mocker.patch.object(conftest, "_TEST_ROOT", root)
    item = _CollectedItem.from_parent(request.session, name="test_reader", path=root / relative)
    conftest.pytest_collection_modifyitems([item])
    assert {mark.name for mark in item.iter_markers()} == expected


def test_mixed_workflows_keep_explicit_marks_and_fixture_dependencies(request: pytest.FixtureRequest) -> None:
    path = conftest._TEST_ROOT / "integration/readers/xenium/test_reader.py"
    item = _CollectedItem.from_parent(request.session, name="test_convert", path=path)
    item.add_marker(pytest.mark.cli)
    item.add_marker(pytest.mark.xenium)
    item.fixturenames = ("sample", "require_test_dataset", "test_data_dir")
    conftest.pytest_collection_modifyitems([item])
    assert sorted(mark.name for mark in item.iter_markers()) == ["cli", "data", "integration", "xenium"]


def test_collection_requires_offline_docstring_runner(request: pytest.FixtureRequest, mocker: MockerFixture) -> None:
    mocker.patch("spatialdata_io.__all__", ["curio"])
    mocker.patch("spatialdata_io.experimental.__all__", list[str]())
    mocker.patch("spatialdata_io.converters.legacy_anndata.__all__", list[str]())
    path = conftest._TEST_ROOT / "integration/readers/curio/test_reader.py"
    item = _CollectedItem.from_parent(request.session, name="test_docstring_curio", path=path)
    conftest.pytest_collection_modifyitems([item])
    with pytest.raises(pytest.UsageError, match="curio"):
        conftest._check_docstring_collection([item])
    item.fixturenames = ("run_docstring",)
    conftest._check_docstring_collection([item])
    item.add_marker(pytest.mark.skip)
    with pytest.raises(pytest.UsageError, match="curio"):
        conftest._check_docstring_collection([item])
