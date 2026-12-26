"""Compare classic Visium output with published 10x Space Ranger bundles."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from scipy import sparse
from spatialdata.models import get_table_keys
from spatialdata.transformations import Scale, get_transformation

from spatialdata_io import visium
from tests._assertions import json_object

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
        assert "format_version" not in json_object(result.attrs, "spatialdata_io")
        assert json_object(result.attrs, "spatialdata_io", "dataset") == {
            "dataset_id": dataset_id,
            "source": {"spaceranger_version": software_version, "count_matrix": {"format_version": 2}},
        }

    def test_cytassist_gene_and_antibody_counts_by_spot(self, require_test_dataset: Callable[[str], Path]) -> None:
        root = require_test_dataset("visium_v2_1_cytassist_human_breast_cancer")
        result = visium(root)
        table = result.tables["table"]
        circles = result.shapes["spot_circles"]
        assert set(result.images) == {"hires_image", "lowres_image"}
        assert set(table.obsm) == {"spatial_pixels"}
        assert json_object(result.attrs, "spatialdata_io", "dataset") == {
            "dataset_id": "CytAssist_FFPE_Protein_Expression_Human_Breast_Cancer",
            "source": {"spaceranger_version": "2.1.0", "count_matrix": {"format_version": 2}},
        }
        assert table.shape == (4169, 18120)
        assert isinstance(table.X, sparse.csr_array)
        assert table.X.dtype == np.float32
        assert table.X.nnz == 22_044_492
        assert table.var["feature_types"].tolist() == ["Gene Expression"] * 18085 + ["Antibody Capture"] * 35

        # The HDF5 matrix uses PTPRC for a gene and two distinct CD45 antibodies.
        columns = [1531, 18092, 18096]
        assert table.var_names[columns].tolist() == ["PTPRC", "PTPRC-1", "PTPRC-2"]
        features = table.var.iloc[columns]
        assert features["gene_ids"].tolist() == ["ENSG00000081237", "PTPRC_1", "PTPRC_2"]
        assert features["secondary_name"].tolist() == ["", "CD45RA", "CD45RO"]
        assert features["normalized"].tolist() == ["FALSE", "TRUE", "TRUE"]
        assert table.obs_names[0] == "AACACTTGGCAAGGAA-1"
        assert [table.X[0, column] for column in columns] == [1, 25230, 14153]

        assert get_table_keys(table) == ("spot_circles", "region", "spot_id")
        assert table.obs["spot_id"].tolist() == table.obs_names.tolist() == circles.index.tolist()
        assert table.obs["in_tissue"].eq(1).all()
        # The positions CSV includes in-tissue spots beyond the left edge of the image.
        assert table.obs_names[28] == "AACCTACCTACCGGTT-1"
        np.testing.assert_array_equal(table.obsm["spatial_pixels"][[0, 28]], [[10571, 8966], [-14, 18947]])
        np.testing.assert_array_equal(circles.get_coordinates().to_numpy(), table.obsm["spatial_pixels"])
        np.testing.assert_allclose(circles["radius"], 215.82796322111085 / 2)

    def test_cytassist_preview_registration(self, require_test_dataset: Callable[[str], Path]) -> None:
        root = require_test_dataset("visium_v2_1_cytassist_human_breast_cancer")
        result = visium(root, elements=("hires_image", "lowres_image"))
        assert set(result.coordinate_systems) == {"pixels", "hires_pixels", "lowres_pixels"}
        # Native PNG samples nearest the first matrix spot at full-resolution XY (10571, 8966).
        for key, shape, scale, rgb in (
            ("hires_image", (3, 1957, 2000), 0.08647901, [11, 4, 73]),
            ("lowres_image", (3, 587, 600), 0.025943702, [10, 6, 43]),
        ):
            image = result.images[key]
            assert image.dims == ("c", "y", "x")
            assert image.shape == shape
            assert image.dtype == np.uint8
            assert image.coords["c"].values.tolist() == ["r", "g", "b"]
            assert get_transformation(image, to_coordinate_system="pixels") == Scale([1 / scale] * 2, axes=("x", "y"))
            x, y = round(10571 * scale), round(8966 * scale)
            np.testing.assert_array_equal(image.data[:, y, x].compute(), rgb)
