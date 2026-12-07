"""Build a DBiT layout with source names and tissue order known independently."""

from __future__ import annotations

from typing import TYPE_CHECKING

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

if TYPE_CHECKING:
    from pathlib import Path


SOURCE_NAMES = ["CCCCAAAATTGGCCAA", "GGGGTTTTAACCGGTT"]
ORDERED_NAMES = SOURCE_NAMES[::-1]


def write_layout(path: Path, *, sparse_source: bool = True) -> None:
    """Write the expression and barcode files for a minimal DBiT sample."""
    expression = np.asarray([[3, 4], [1, 2]], dtype=np.int32)
    table = ad.AnnData(
        X=sparse.csr_matrix(expression) if sparse_source else expression,
        obs=pd.DataFrame(
            {"quality": np.asarray([0.2, 0.7], dtype=np.float32), "annotation": ["second", "first"]},
            index=SOURCE_NAMES,
        ),
        var=pd.DataFrame({"feature_id": ["id-b", "id-a"]}, index=["gene-b", "gene-a"]),
        uns={"experiment": {"assay": "DBiT", "replicate": 4}},
        layers={"counts": sparse.csr_matrix(expression * 2), "quality": expression / 10},
    )
    table.obsm["embedding"] = np.asarray([[20, 21], [10, 11]], dtype=np.float64)
    table.varm["weights"] = np.asarray([[0.5], [0.25]], dtype=np.float32)
    table.write_h5ad(path / "sample.h5ad")

    (path / "barcode_list.txt").write_text(
        "A2\tTTGGCCAA\nB2\tCCCCAAAA\nA1\tAACCGGTT\nB1\tGGGGTTTT\n",
        encoding="utf-8",
    )
