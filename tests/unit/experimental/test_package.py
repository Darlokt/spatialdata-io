"""Experimental entry points stay under their own public namespace."""

from __future__ import annotations

import pytest

from spatialdata_io import experimental
from tests._readers import EXPERIMENTAL

pytestmark = [pytest.mark.iss, pytest.mark.pyxa]


def test_experimental_exports() -> None:
    assert tuple(experimental.__all__) == EXPERIMENTAL
    assert not hasattr(experimental, "from_legacy_anndata")
    assert not hasattr(experimental, "to_legacy_anndata")
