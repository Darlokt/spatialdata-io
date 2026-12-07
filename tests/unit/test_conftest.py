"""Verify marker assignment independently of the checkout path."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests import conftest

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


class _CollectedItem(pytest.Item):
    def runtest(self) -> None:
        """Provide a collected item for testing the collection hook."""


class TestPytestCollectionModifyitems:
    def test_ignores_checkout_parent_names(
        self, request: pytest.FixtureRequest, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        test_root = tmp_path / "unit" / "cli" / "codex" / "tests"
        mocker.patch.object(conftest, "_TEST_ROOT", test_root)
        item = _CollectedItem.from_parent(
            request.session, name="test_reader", path=test_root / "integration/readers/visium/test_reader.py"
        )

        conftest.pytest_collection_modifyitems([item])

        assert {mark.name for mark in item.iter_markers()} == {"integration", "visium"}
