"""Deterministic raw-image, labels, and h5ad ISS input."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import anndata as ad
import numpy as np
import pandas as pd
import tifffile
from scipy.sparse import csr_array

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class IssDataset:
    """Three-artifact ISS input and independent expected raster values."""

    root: Path
    raw: NDArray[np.uint16]
    labels: NDArray[np.uint16]


def write_iss_dataset(path: Path) -> IssDataset:
    """Write an anisotropic field with three mask objects and two annotated cells."""
    path.mkdir()
    raw = np.arange(3 * 32 * 40, dtype=np.uint16).reshape(3, 32, 40)
    labels = np.zeros((32, 40), dtype=np.uint16)
    labels[:, 1:4] = 7
    labels[:, 24:28] = 2
    labels[3:9, 10:14] = 11
    tifffile.imwrite(
        path / "raw.ome.tif",
        raw,
        photometric="minisblack",
        metadata={"axes": "CYX", "Channel": {"Name": ["DAPI", "CD3", "CD4"]}},
    )
    tifffile.imwrite(
        path / "label.ome.tif",
        labels,
        compression="deflate",
        rowsperstrip=4,
        metadata={
            "axes": "YX",
            "PhysicalSizeX": 300,
            "PhysicalSizeXUnit": "nm",
            "PhysicalSizeY": 0.0007,
            "PhysicalSizeYUnit": "mm",
        },
    )
    expression = csr_array(np.array([[0, 3, 1], [5, 0, 2]], dtype=np.float32))
    table = ad.AnnData(
        X=expression,
        obs=pd.DataFrame({"cell_type": ["B", "A"]}, index=["7", "2"]),
        var=pd.DataFrame({"feature_id": ["f2", "f1", "f3"]}, index=["GeneB", "GeneA", "GeneC"]),
    )
    table.obsm["spatial"] = np.array([[200, 400], [260, 900]], dtype=np.int32)
    table.layers["counts"] = expression.copy()
    table.write_h5ad(path / "iss.h5ad")
    return IssDataset(path, raw, labels)
