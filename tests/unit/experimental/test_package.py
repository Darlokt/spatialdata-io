"""Experimental entry points stay under their own public namespace."""

from __future__ import annotations

from pathlib import Path

import pytest

from spatialdata_io import experimental
from tests._readers import EXPERIMENTAL

pytestmark = [pytest.mark.iss, pytest.mark.pyxa]


def test_experimental_exports() -> None:
    assert tuple(experimental.__all__) == EXPERIMENTAL
    assert not hasattr(experimental, "from_legacy_anndata")
    assert not hasattr(experimental, "to_legacy_anndata")


def test_api_documentation_lists_experimental_exports() -> None:
    api_page = Path(__file__).parents[3] / "docs" / "api.md"
    contents = api_page.read_text(encoding="utf-8")
    for reader in EXPERIMENTAL:
        assert f"\n    experimental.{reader}\n" in contents
        assert f"\n    {reader}\n" not in contents
