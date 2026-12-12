"""Fixtures for the ISS integration workflows."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests.integration.experimental.iss._fixtures import write_iss_dataset

if TYPE_CHECKING:
    from pathlib import Path

    from tests.integration.experimental.iss._fixtures import IssDataset


@pytest.fixture
def iss_dataset(tmp_path: Path) -> IssDataset:
    """Return a fresh on-disk input with nontrivial identifiers and features."""
    return write_iss_dataset(tmp_path / "field")
