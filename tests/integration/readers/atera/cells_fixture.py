"""Write a small native Atera 6.3 cells archive with known spatial landmarks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import zarr
from zarr.storage import ZipStore

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from numpy.typing import NDArray
    from zarr.core.common import JSON

CELL_IDS = (4_294_967_301, 9_007_199_254_740_993, 8_589_934_600)
CELL_PAIRS = ((5, 1), (1, 2_097_152), (8, 2))
PIXEL_SIZE = 0.25
MASK_SHAPE = (8, 10)
MASK_CHUNKS = (3, 4)
METHODS = ("Boundary stain", "Interior stain", "DAPI")

_CELL_RINGS = (
    ((0.1875, 0.4375), (0.8125, 0.4375), (0.8125, 0.8125), (0.1875, 0.8125), (0.1875, 0.4375)),
    ((1.1875, 0.9375), (1.8125, 0.9375), (1.8125, 1.5625), (1.1875, 1.5625), (1.1875, 0.9375)),
    ((1.4375, 0.1875), (2.0625, 0.1875), (2.0625, 0.8125), (1.4375, 0.8125), (1.4375, 0.1875)),
)
_INVALID_CELL_RING = ((1.4375, 0.1875), (2.0625, 0.8125), (1.4375, 0.8125), (2.0625, 0.1875), (1.4375, 0.1875))
_NUCLEUS_RINGS = (
    ((0.1875, 0.1875), (0.3125, 0.1875), (0.3125, 0.5625), (0.1875, 0.5625), (0.1875, 0.1875)),
    ((0.4375, 0.6875), (0.8125, 0.6875), (0.8125, 0.8125), (0.4375, 0.8125), (0.4375, 0.6875)),
    (),
    ((1.1875, 1.1875), (1.5625, 1.1875), (1.5625, 1.3125), (1.1875, 1.3125), (1.1875, 1.1875)),
)


def _vertices(rings: Sequence[tuple[tuple[float, float], ...]]) -> NDArray[np.float32]:
    # Native rows reserve two scalars per vertex and pad with the first XY pair.
    vertices = np.zeros((len(rings), 6, 2), dtype=np.float32)
    for row, ring in enumerate(rings):
        if ring:
            vertices[row, : len(ring)] = ring
            vertices[row, len(ring) :] = ring[0]
    return vertices.reshape(len(rings), -1)


def write_cells(
    path: Path,
    *,
    invalid_cell: bool = False,
    attrs: Mapping[str, JSON] | None = None,
    overrides: Mapping[str, NDArray[np.generic] | None] | None = None,
) -> None:
    """Write a cells ZIP, optionally replacing or omitting individual arrays."""
    cell_mask = np.zeros(MASK_SHAPE, dtype=np.uint32)
    cell_mask[1:4, 1:4] = 1
    cell_mask[4:7, 5:8] = 2
    cell_mask[1:4, 6:9] = 3
    nucleus_mask = np.zeros(MASK_SHAPE, dtype=np.uint32)
    nucleus_mask[1:3, 1] = 1
    nucleus_mask[3, 2:4] = 2
    nucleus_mask[5, 5:7] = 4
    cell_rings = (*_CELL_RINGS[:2], _INVALID_CELL_RING) if invalid_cell else _CELL_RINGS
    arrays: dict[str, NDArray[np.generic] | None] = {
        "cell_id": np.array(CELL_PAIRS, dtype=np.uint32),
        "bboxes": np.array(
            [0.1875, 0.1875, 0.8125, 0.8125, 1.1875, 0.9375, 1.8125, 1.5625, 1.4375, 0.1875, 2.0625, 0.8125],
            dtype=np.float32,
        ),
        "masks/0": nucleus_mask,
        "masks/1": cell_mask,
        "masks/homogeneous_transform": np.diag(np.array([4.0, 4.0, 1.0, 1.0], dtype=np.float32)),
        "polygon_sets/0/cell_index": np.array([0, 0, 1, 1], dtype=np.uint32),
        "polygon_sets/0/method": np.array([2, 2, 2, 2], dtype=np.uint32),
        "polygon_sets/0/num_vertices": np.array([5, 5, 0, 5], dtype=np.int32),
        "polygon_sets/0/vertices": _vertices(_NUCLEUS_RINGS),
        "polygon_sets/1/cell_index": np.array([0, 1, 2], dtype=np.uint32),
        "polygon_sets/1/method": np.array([0, 1, 0], dtype=np.uint32),
        "polygon_sets/1/num_vertices": np.array([5, 5, 5], dtype=np.int32),
        "polygon_sets/1/vertices": _vertices(cell_rings),
    }
    if overrides is not None:
        arrays.update(overrides)
    metadata: dict[str, JSON] = {
        "name": "CellSegmentationDataset",
        "major_version": 6,
        "minor_version": 3,
        "number_cells": len(CELL_IDS),
        "spatial_units": "microns",
        "polygon_set_names": ["nucleus", "cell"],
        "segmentation_methods": list(METHODS),
    }
    if attrs is not None:
        metadata.update(attrs)
    with ZipStore(path, mode="w") as store:
        group = zarr.open_group(store, mode="w", zarr_format=2, attributes=metadata)
        for key, values in arrays.items():
            if values is not None:
                if key in ("masks/0", "masks/1") and values.ndim == 2:
                    chunks: tuple[int, int] | Literal["auto"] = MASK_CHUNKS
                elif key.endswith("/vertices") and values.ndim == 2:
                    chunks = (2, max(1, min(values.shape[1], 6)))
                else:
                    chunks = "auto"
                group.create_array(key, data=values, chunks=chunks)
