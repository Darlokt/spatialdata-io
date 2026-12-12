"""Write a small Steinbock export with independently measured, interleaved objects."""

from __future__ import annotations

from typing import TYPE_CHECKING

import anndata as ad
import numpy as np
import pandas as pd
import tifffile

if TYPE_CHECKING:
    from pathlib import Path


def write_project(root: Path, names: tuple[str, ...] = ("a", "b"), *, staged: bool = False) -> Path:
    """Write filtered scientific planes and a reordered panel, with optional shifted masks."""
    root.mkdir(exist_ok=True)
    metadata = ["image,width_px,height_px,num_channels,acquisition_width_um,acquisition_height_um"]
    for number, name in enumerate(names):
        metadata.append(f"{name}.tiff,12,8,3,{6 + number * 6},{20 + number * 4}")
        if not staged:
            (root / "ome").mkdir(exist_ok=True)
            tifffile.imwrite(
                root / "ome" / f"{name}.ome.tiff",
                np.arange(192, dtype=np.uint16).reshape(2, 8, 12) + number * 200,
                photometric="minisblack",
                metadata={"axes": "CYX", "Channel": {"Name": ["Y89_CD_3", "Nd_CD4"]}},
            )
    (root / "images.csv").write_text("\n".join(metadata) + "\n", encoding="utf-8")
    for shift in range(2 if staged else 1):
        masks = root / ("masks_deepcell" if shift else "masks")
        masks.mkdir()
        rows = []
        expression = []
        for name in names:
            mask = np.zeros((8, 12), dtype=np.uint16)
            mask[1:3, 2 + shift] = 7
            mask[4, 6 + shift : 8 + shift] = 1
            tifffile.imwrite(masks / f"{name}.tiff", mask)
        for label, x, y in [(7, 2, 1.5), (1, 6.5, 4)]:
            for number, name in reversed(list(enumerate(names))):
                rows.append(
                    (
                        f"Object {label} in {name}.tiff",
                        f"{name}.tiff",
                        y,
                        x + shift,
                        12,
                        8,
                        3,
                        6 + 6 * number,
                        20 + 4 * number,
                    )
                )
                value = number * 200 + y * 12 + x + shift
                expression.append([value + 96, value])
        obs = pd.DataFrame(
            rows,
            columns=[
                "object",
                "Image",
                "centroid-0",
                "centroid-1",
                "image_width_px",
                "image_height_px",
                "image_num_channels",
                "image_acquisition_width_um",
                "image_acquisition_height_um",
            ],
        ).set_index("object")
        obs["image"] = pd.Categorical(obs["Image"])
        var = pd.DataFrame({"channel": ["Nd", "Y89"], "name": ["CD4", "CD_3"]}, index=["CD4", "CD_3"])
        ad.AnnData(np.array(expression, dtype=np.float32), obs=obs, var=var).write_h5ad(
            root / ("default.h5ad" if staged and not shift else "cells.h5ad")
        )
    return root
