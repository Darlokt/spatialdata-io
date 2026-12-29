"""Shared count ingestion, HD population validation and independent linkage."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_array

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.visium_hd import _counts as matrices

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


class TestReadCounts:
    """HD requires populated axes and a unique barcode per observation."""

    @pytest.mark.parametrize("barcodes", [["007", "NA"], ["NA", "007"]])
    def test_keeps_literal_order_and_owned_buffers(
        self, tmp_path: Path, mocker: MockerFixture, barcodes: list[str]
    ) -> None:
        counts = csr_array([[1], [3]], dtype=np.float32)
        obs = pd.DataFrame(index=pd.Index(barcodes))
        var = pd.DataFrame({"gene_ids": ["id"], "feature_types": ["Gene Expression"]}, index=["Gene"])
        mocker.patch.object(matrices, "read_10x_h5", return_value=(counts, obs, var, 2))

        result = matrices.read_counts(ArtifactFile(tmp_path / "counts.h5"), version="4.1.0")

        assert result.X is counts
        assert result.obs is obs
        assert result.var is var
        assert result.obs.index.tolist() == barcodes

    @pytest.mark.parametrize(
        ("names", "features", "reason"),
        [
            (["same", "same"], ["Gene"], "duplicate barcodes"),
            ([], ["Gene"], "positive observation and feature dimensions"),
            (["spot"], [], "positive observation and feature dimensions"),
        ],
    )
    def test_rejects_invalid_population(
        self, tmp_path: Path, mocker: MockerFixture, names: list[str], features: list[str], reason: str
    ) -> None:
        path = ArtifactFile(tmp_path / "counts.h5")
        components = csr_array((len(names), len(features))), pd.DataFrame(index=names), pd.DataFrame(index=features)
        mocker.patch.object(matrices, "read_10x_h5", return_value=(*components, 2))
        with pytest.raises(ReaderFormatError, match=reason) as error:
            matrices.read_counts(path, version="4.1.0")
        assert any(str(path) in note for note in error.value.__notes__)
