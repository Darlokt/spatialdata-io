"""Compare classic Visium output with published 10x Space Ranger bundles."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from scipy import sparse

from spatialdata_io import visium

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from pytest_mock import MockerFixture


class TestVisiumDownloadedWorkflow:
    """Smoke-test exact versioned vendor artifacts managed by the repository."""

    @pytest.mark.parametrize(
        ("dataset_key", "identity", "expected"),
        [
            ("visium_v1_human_lymph_node", ("V1_Human_Lymph_Node", "1.1.0"), (4035, 8346, 6982)),
            ("visium_v2_1_mouse_brain", ("V1_Adult_Mouse_Brain", "2.1.0"), (2702, 8229, 7239)),
        ],
    )
    def test_official_10x_dataset(
        self,
        require_test_dataset: Callable[[str], Path],
        dataset_key: str,
        identity: tuple[str, str],
        mocker: MockerFixture,
        expected: tuple[int, int, int],
    ) -> None:
        dataset_id, software_version = identity
        n_spots, x, y = expected
        mocker.patch.object(sparse.csr_array, "toarray", side_effect=AssertionError("Counts must remain sparse."))
        result = visium(require_test_dataset(dataset_key))

        assert set(result.shapes) == {"spot_circles"}
        assert result.tables["table"].n_obs == len(result.shapes["spot_circles"]) == n_spots
        np.testing.assert_array_equal(result.tables["table"].obsm["spatial_pixels"][0], (x, y))
        assert isinstance(result.tables["table"].X, sparse.sparray)
        assert result.tables["table"].var_names.is_unique
        assert "spatialdata_io_format_version" not in result.attrs
        assert result.attrs["visium"] == {
            "dataset_id": dataset_id,
            "spaceranger_version": software_version,
            "count_matrix_format_version": 2,
        }
