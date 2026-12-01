"""Write a synthetic Atera 6.0 transcript archive with independent expected rows."""

from __future__ import annotations

from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from zipfile import ZipFile

import numpy as np
import zarr
from zarr.storage import LocalStore

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

FEATURE_NAMES = ("G1", "G2", "NegativeControl", "EMPTY")
EXPECTED_TRANSCRIPTS = (
    # Ordinal, XYZ in micrometres, QV, codeword, feature index, symbol, assigned cell ID, overlaps nucleus.
    (0, 0.125, 1.25, 0.0, 19.5, 1, 0, "G1", 8_589_934_600, True),
    (1, 0.25, 1.5, 0.75, 20.0, 3, 0, "G1", 4_294_967_301, False),
    (2, 0.5, 1.75, 1.5, 20.5, 0, 1, "G2", None, False),
    (3, 0.75, 2.0, 2.25, 40.0, 2, 2, "NegativeControl", 17_179_869_183, False),
    (4, -2.0, 0.5, -0.75, 18.0, 0, 1, "G2", 9_007_199_254_740_993, False),
    (5, -1.5, 0.75, 0.0, 20.0, 0, 1, "G2", -9_223_372_036_854_775_799, True),
    (6, -1.0, 1.0, 0.75, 33.25, 2, 2, "NegativeControl", 8_589_934_600, False),
)


def _write_tile(  # noqa: PLR0913, RUF100 - One explicit argument per source array.
    grid: zarr.Group,
    key: str,
    *,
    locations: tuple[tuple[float, float, float], ...],
    cells: tuple[tuple[int, int], ...],
    codewords: tuple[int, ...],
    qualities: tuple[float, ...],
    overlaps: tuple[int, ...],
    ranges: tuple[tuple[int, int], ...],
) -> None:
    tile = grid.create_group(key)
    tile.create_array("location", data=np.array(locations, dtype=np.float32).reshape(-1, 3), chunks=(2, 3))
    tile.create_array("cell_id", data=np.array(cells, dtype=np.uint32).reshape(-1, 2), chunks=(2, 2))
    tile.create_array("codeword_identity", data=np.array(codewords, dtype=np.uint32).reshape(-1, 1), chunks=(2, 1))
    tile.create_array("quality_score", data=np.array(qualities, dtype=np.float16).reshape(-1, 1), chunks=(2, 1))
    tile.create_array("overlaps_nucleus", data=np.array(overlaps, dtype=np.uint8).reshape(-1, 1), chunks=(2, 1))
    tile.create_array("gene_offset", data=np.array(ranges, dtype=np.uint32), chunks=(4, 2))


def write_transcripts(path: Path, *, configure: Callable[[zarr.Group], None] | None = None) -> Path:
    """Write one Zarr v2 ZIP in the requested location and return its path.

    An optional test callback edits the directory store before it is archived,
    so an invalid fixture needs no duplicate ZIP members to represent corruption.
    """
    with TemporaryDirectory() as directory:
        store = LocalStore(directory)
        with store:
            root = zarr.open_group(
                store=store,
                mode="w",
                zarr_format=2,
                attributes={
                    "name": "RnaDataset",
                    "major_version": 6,
                    "minor_version": 0,
                    "data_format": 0,
                    "spatial_units": "micron",
                    "coordinate_space": "refined-final_global_micron",
                    "number_rnas": 7,
                    "number_genes": 4,
                    "gene_names": list(FEATURE_NAMES),
                    "codeword_count": 4,
                    "codeword_gene_mapping": [1, 0, 2, 0],
                    "codeword_gene_names": ["G2", "G1", "NegativeControl", "G1"],
                },
            )
            grid = root.create_group(
                "grid",
                attributes={
                    "grid_keys": ["0,0", "2,-1", "-1,0"],
                    "grid_key_names": ["grid_x_loc", "grid_y_loc"],
                    "grid_number_objects": [4, 0, 3],
                    "grid_size": 2.0,
                },
            )
            _write_tile(
                grid,
                "0,0",
                locations=((0.125, 1.25, 0.0), (0.25, 1.5, 0.75), (0.5, 1.75, 1.5), (0.75, 2.0, 2.25)),
                cells=((8, 2), (5, 1), (4_294_967_295, 4_294_967_295), (4_294_967_295, 3)),
                codewords=(1, 3, 0, 2),
                qualities=(19.5, 20.0, 20.5, 40.0),
                overlaps=(1, 0, 0, 0),
                ranges=((0, 2), (2, 3), (3, 4), (4, 4)),
            )
            _write_tile(
                grid, "2,-1", locations=(), cells=(), codewords=(), qualities=(), overlaps=(), ranges=((0, 0),) * 4
            )
            _write_tile(
                grid,
                "-1,0",
                locations=((-2.0, 0.5, -0.75), (-1.5, 0.75, 0.0), (-1.0, 1.0, 0.75)),
                cells=((1, 2_097_152), (9, 2_147_483_648), (8, 2)),
                codewords=(0, 0, 2),
                qualities=(18.0, 20.0, 33.25),
                overlaps=(0, 1, 0),
                ranges=((0, 0), (0, 2), (2, 3), (3, 3)),
            )
            if configure is not None:
                configure(root)

        with ZipFile(path, "w") as archive:
            for entry in sorted(store.root.rglob("*")):
                if entry.is_file():
                    archive.write(entry, entry.relative_to(store.root).as_posix())
    return path
