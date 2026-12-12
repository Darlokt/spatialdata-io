"""Prepared DBiT inputs with off-diagonal positions and distinct expression rows."""

from __future__ import annotations

from typing import TYPE_CHECKING

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

if TYPE_CHECKING:
    from pathlib import Path

IDS = ["GGGGTTTTTTGGCCAA-1", "ccccAAAaaaccggtt-b"]


def write_layout(root: Path) -> None:
    """Write B1/A2 followed by B2/A1, in descending A order."""
    (root / "barcode_list.txt").write_text("A2\tTTGGCCAA\nB2\tCCCCAAAA\nA1\tAACCGGTT\nB1\tggggtttt\n", encoding="utf-8")
    obs = pd.DataFrame(
        {
            "sample": ["original", "original"],
            "pixel_id": np.array([43, 12], dtype=np.uint16),
            "cell_type": pd.Categorical(["B", "T"], categories=["T", "unused", "B"], ordered=True),
            "score": pd.array([2**53 + 1, None], dtype="Int64"),
        },
        index=IDS,
    )
    var = pd.DataFrame(
        {"class": pd.Categorical(["x", "z"], categories=["x", "y", "z"], ordered=True)},
        index=["007", "gene-a"],
    )
    expression = np.array([[3, 0], [1, 2]], dtype=np.int32)
    table = ad.AnnData(
        sparse.csr_array(expression),
        obs=obs,
        var=var,
        uns={
            "cell_type_colors": np.array(["red", "grey", "blue"]),
            "class_colors": np.array(["orange", "green", "purple"]),
            "experiment": {"nested key": 4},
        },
        layers={"counts": sparse.csc_array(expression * 2), "quality": expression / 10},
    )
    table.obsm["spatial"] = np.array([[101, 42, 3], [27, 38, 4]], dtype=np.int16)
    table.obsp["distances"] = sparse.csr_array([[0, 3], [4, 0]])
    table.varm["weights"] = np.array([[0.5], [0.25]], dtype=np.float32)
    table.varp["links"] = np.eye(2)
    table.raw = ad.AnnData(sparse.csr_array([[1, 2, 7], [3, 4, 8]]), obs=obs, var=pd.DataFrame(index=["a", "b", "c"]))
    table.write_h5ad(root / "sample.h5ad")
