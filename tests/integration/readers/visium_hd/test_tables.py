"""Visium HD bin table composition from count, position and calibration artifacts."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from scipy.sparse import csr_array

from spatialdata_io import visium_hd
from spatialdata_io.readers._utils.errors import ReaderFormatError
from tests.integration.readers.visium_hd._fixtures import write_bundle, write_counts

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


class TestBinTables:
    """Calibrated sparse bin matrices without densification."""

    @pytest.mark.parametrize(("kind", "unique"), [("raw", True), ("filtered", False)])
    def test_sparse_values_and_feature_order(
        self, tmp_path: Path, kind: Literal["raw", "filtered"], *, unique: bool
    ) -> None:
        bundle = write_bundle(tmp_path, sizes=(2,), segmented=False)
        table = visium_hd(tmp_path, bin_counts=kind, make_var_names_unique=unique).tables["square_002um_table"]
        expected = bundle.raw[2] if kind == "raw" else bundle.raw[2][bundle.filtered_rows[2]]
        assert isinstance(table.X, csr_array)
        assert_array_equal(table.X.toarray(), expected)
        assert table.var_names.tolist() == (["Gene", "Gene-1", "Other"] if unique else ["Gene", "Gene", "Other"])

    def test_expression_stays_sparse(self, tmp_path: Path, mocker: MockerFixture) -> None:
        write_bundle(tmp_path, sizes=(2,), segmented=False)
        mocker.patch.object(csr_array, "toarray", side_effect=AssertionError("expression densification"))
        table = visium_hd(tmp_path, bin_counts="raw").tables["square_002um_table"]
        assert isinstance(table.X, csr_array)
        assert table.X.nnz == 6

    def test_empty_matrix_rejected(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, sizes=(2,), segmented=False)
        directory = tmp_path / "binned_outputs/square_002um"
        count_path = directory / "filtered_feature_bc_matrix.h5"
        write_counts(count_path, np.zeros((0, 3), dtype=np.int32), [], "4.1.0")
        with pytest.raises(ReaderFormatError, match="positive observation and feature dimensions"):
            visium_hd(tmp_path)
