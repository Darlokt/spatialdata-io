"""Write small anisotropic ROIs with consistent counts, masks, events and physical measurements."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import tifffile

if TYPE_CHECKING:
    from pathlib import Path


def write_dataset(root: Path, rois: tuple[str, ...] = ("Roi1",), *, ids: tuple[int, int] = (9, 2)) -> Path:
    """Each ROI has one shared local ID. Pixels, count values and the other ID vary."""
    root.mkdir(exist_ok=True)
    for n, roi in enumerate(rois):
        first, second = ids[0], ids[1] + n
        (root / f"{roi}_CellxGene.csv").write_text(f",GeneB,GeneA,Zero\n{first},{3 + n},0,0\n{second},0,5,0\n")
        (root / f"{roi}_CellCoordinates.csv").write_text(
            f"label,area,center_x,center_y\n{second},1.125,4.5,1.25\n{first},1.125,1.5,0.5\n"
        )
        # x=0.9 µm lies in column 2 under the integer-centred vendor convention.
        (root / f"{roi}_TranscriptList.csv").write_text(
            "name,x,y,z,cell\n"
            + f"GeneB,0.9,0.5,1,{first}\n" * (3 + n)
            + f"GeneA,4.5,1.25,2,{second}\n" * 5
            + "GeneA,0,0,0,0\n"
        )
        pixels = np.arange(96, dtype=np.uint16).reshape(8, 12) + n
        tifffile.imwrite(
            root / f"{roi}_DAPI.tiff",
            pixels,
            ome=True,
            metadata={
                "axes": "YX",
                "PhysicalSizeX": 500.0,
                "PhysicalSizeXUnit": "nm",
                "PhysicalSizeY": 0.25,
                "Channel": {"Name": ["DAPI"]},
            },
            compression="deflate",
            rowsperstrip=2,
        )
        mask = np.zeros_like(pixels, dtype=np.uint64 if max(first, second) > 65535 else np.uint16)
        mask[1:4, 2:5] = first
        mask[4:7, 8:11] = second
        tifffile.imwrite(root / f"{roi}_Segmentation.tiff", mask, rowsperstrip=2)
        features = []
        for identifier, x, y in [(second, 8, 4), (first, 2, 1)]:
            ring = [[x, y], [x + 2, y], [x + 2, y + 2], [x, y + 2], [x, y]]
            features.append(
                {
                    "id": str(identifier),
                    "type": "Feature",
                    "properties": {
                        "id": x,
                        "large": 2**64 - 1 if x == 8 else None,
                        "signed": -y,
                        "active": x == 8,
                        "empty": None,
                        "score": 0.25,
                        "type": "cell",
                    },
                    "geometry": {"type": "Polygon", "coordinates": [ring]},
                }
            )
        (root / f"{roi}_Boundaries.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    return root


def invalidate_first_cell(root: Path, *, identifier: int = 9) -> None:
    """Give the first count row a self-crossing polygon and a zero-area annotation."""
    path = root / "Roi1_Boundaries.geojson"
    doc = json.loads(path.read_text())
    feature = doc["features"][1]
    feature["id"] = identifier
    feature["geometry"]["coordinates"] = [[[2, 1], [4, 3], [2, 3], [4, 1], [2, 1]]]
    path.write_text(json.dumps(doc))
    path = root / "Roi1_CellCoordinates.csv"
    path.write_text(path.read_text().replace("9,1.125", "9,0"))
