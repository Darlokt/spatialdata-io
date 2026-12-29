"""Write a primary Seeker H5AD and optional synthetic analysis reports for one run."""

from __future__ import annotations

from typing import TYPE_CHECKING

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

if TYPE_CHECKING:
    from pathlib import Path


def write_curio(path: Path, *, analysis: bool = False) -> None:
    """Distinguish source order, feature IDs, symbols and two independent clusterings."""
    table = ad.AnnData(
        X=sparse.csr_array(np.array([[1, 0, 2, 0], [0, 3, 0, 0], [4, 0, 0, 5]], dtype=np.int32)),
        obs=pd.DataFrame(
            {"seurat_clusters": pd.Categorical(["2", "0007", "2"]), "quality": [3, 2, 1]},
            index=pd.Index(["002", "NA", "001"], name="bead_id"),
        ),
        var=pd.DataFrame({"name": ["a", "c", "d", "b"]}, index=["b", "a", "c", "d"]),
        layers={"other": np.arange(12, dtype=np.float32).reshape(3, 4)},
        uns={"QC": {"note": "from H5AD"}},
    )
    table.obsm["X_spatial"] = np.array([[-9253.7, 14319.3], [-10400.0, 1860.0], [20.0, -2.0]])
    table.obsm["X_pca"] = np.arange(6, dtype=np.float32).reshape(3, 2)
    table.raw = ad.AnnData(
        sparse.csr_array(np.arange(15, dtype=np.int32).reshape(3, 5)),
        obs=pd.DataFrame(index=table.obs_names),
        var=pd.DataFrame(index=["r5", "r4", "r3", "r2", "r1"]),
    )
    table.write_h5ad(path / "sample_anndata.h5ad")
    if analysis:
        (path / "sample_cluster_assignment.txt").write_text("001\t0007\nNA\t2\n002\t10\n", encoding="utf-8")
        (path / "sample_Metrics.csv").write_text(
            'Category,Description,Value,Metric\nQC,ignored,007,median reads/UMI\nRun Metrics,other,,"Reads, total"\n',
            encoding="utf-8",
        )
        (path / "sample_variable_features_clusters.txt").write_text(
            "gene\tcluster\tnote\nother\t9\tNA\nother\t9\tNA\nother\t10\t\n", encoding="utf-8"
        )
        (path / "sample_variable_features_spatial_moransi.txt").write_text(
            "\tMoransI_observed\tMoransI_p.value\nc\t0.8\t0.01\nb\t0.4\t0.05\n", encoding="utf-8"
        )


def write_r_reports(path: Path) -> None:
    """Model the pipeline's write.csv metrics and write.table Seurat reports."""
    write_curio(path)
    (path / "sample_cluster_assignment.txt").write_text("001\t1\nNA\t0\n002\t1\n", encoding="utf-8")
    (path / "sample_Metrics.csv").write_text(
        ",Values,Category\nTotal_raw_fastq_readpairs,007,read_quality\n", encoding="utf-8"
    )
    (path / "sample_variable_features_clusters.txt").write_text(
        "p_val\tavg_log2FC\tpct.1\tpct.2\tp_val_adj\tcluster\tgene\n"
        "b\t0.001\t2\t0.5\t0.1\t0.01\t0\tb\n"
        "b.1\t0.002\t1\t0.4\t0.2\t0.02\t1\tb\n",
        encoding="utf-8",
    )
    (path / "sample_variable_features_spatial_moransi.txt").write_text(
        "MoransI_observed\tMoransI_p.value\tmoransi.spatially.variable\tmoransi.spatially.variable.rank\n"
        "c\t0.8\t0.01\tTRUE\t1\nb\t0.4\t0.05\tFALSE\t2\n",
        encoding="utf-8",
    )
