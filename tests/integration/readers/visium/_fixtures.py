"""Deterministic Space Ranger spot, count and registered image inputs."""

from __future__ import annotations

import csv
import gzip
import json
import shutil
from typing import TYPE_CHECKING, Literal

import h5py
import imagecodecs
import numpy as np
from scipy import sparse
from scipy.io import mmwrite

if TYPE_CHECKING:
    from pathlib import Path


_MEX_MEMBERS = ("matrix.mtx", "barcodes.tsv", "features.tsv")
_BARCODES = ("barcode-a", "barcode-b", "barcode-c")


def _write_h5(path: Path, *, library_id: bytes | None = b"sample", barcodes: tuple[str, str, str] = _BARCODES) -> None:
    """Write a 10x count matrix with caller-supplied barcode spellings and order."""
    with h5py.File(path, "w") as source:
        if library_id is not None:
            source.attrs["library_ids"] = np.asarray([library_id])
        source.attrs["filetype"] = "matrix"
        source.attrs["version"] = 2
        source.attrs["chemistry_description"] = b"Synthetic chemistry"
        source.attrs["software_version"] = b"spaceranger-9.9.9"

        matrix = source.create_group("matrix")
        matrix.create_dataset("barcodes", data=np.asarray([barcode.encode() for barcode in barcodes]))
        matrix.create_dataset("data", data=np.asarray([1, 5, 2, 3, 4, 6], dtype=np.int32))
        matrix.create_dataset("indices", data=np.asarray([0, 2, 1, 0, 1, 2], dtype=np.int32))
        matrix.create_dataset("indptr", data=np.asarray([0, 2, 3, 6], dtype=np.int32))
        matrix.create_dataset("shape", data=np.asarray([3, 3], dtype=np.int64))

        features = matrix.create_group("features")
        features.create_dataset("id", data=np.asarray([b"gene-id-a", b"gene-id-b", b"antibody-id"]))
        features.create_dataset("name", data=np.asarray([b"gene-a", b"gene-b", b"protein-a"]))
        features.create_dataset(
            "feature_type",
            data=np.asarray([b"Gene Expression", b"Gene Expression", b"Antibody Capture"]),
        )


def _gzip(source: Path) -> None:
    with source.open("rb") as input_stream, gzip.open(f"{source}.gz", "wb") as output_stream:
        shutil.copyfileobj(input_stream, output_stream)
    source.unlink()


def _write_mex(path: Path, *, compressed: bool, barcodes: tuple[str, str, str] = _BARCODES) -> None:
    """Write the equivalent Matrix Market count directory, optionally gzip-compressed."""
    path.mkdir()
    mmwrite(
        path / "matrix.mtx",
        sparse.coo_array(np.asarray([[1, 0, 3], [0, 2, 4], [5, 0, 6]], dtype=np.int32)),
    )
    (path / "barcodes.tsv").write_text("\n".join(barcodes) + "\n", encoding="utf-8")
    (path / "features.tsv").write_text(
        (
            "gene-id-a\tgene-a\tGene Expression\n"
            "gene-id-b\tgene-b\tGene Expression\n"
            "antibody-id\tprotein-a\tAntibody Capture\n"
        ),
        encoding="utf-8",
    )

    if compressed:
        for artifact in path.iterdir():
            _gzip(artifact)


def _write_spatial(
    root: Path,
    *,
    version: Literal["v1", "v1_headered", "v2"],
    in_tissue: tuple[int, int, int, int] = (1, 1, 1, 0),
    barcodes: tuple[str, str, str] = _BARCODES,
) -> Path:
    spatial = root / "spatial"
    spatial.mkdir()
    positions = spatial / ("tissue_positions.csv" if version == "v2" else "tissue_positions_list.csv")
    with positions.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        if version != "v1":
            writer.writerow(
                ("barcode", "in_tissue", "array_row", "array_col", "pxl_row_in_fullres", "pxl_col_in_fullres")
            )
        writer.writerows(
            (
                (barcodes[0], in_tissue[0], 0, 2, 10, 20),
                (barcodes[1], in_tissue[1], 1, 1, 30, 40),
                (barcodes[2], in_tissue[2], 2, 0, 50, 60),
                ("unused-grid-spot", in_tissue[3], 3, 3, 70, 80),
            )
        )

    (spatial / "scalefactors_json.json").write_text(
        json.dumps(
            {
                "tissue_hires_scalef": 0.5,
                "tissue_lowres_scalef": 0.25,
                "spot_diameter_fullres": 6.0,
                "fiducial_diameter_fullres": 8.0,
            }
        ),
        encoding="utf-8",
    )

    hires = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    lowres = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    (spatial / "tissue_hires_image.png").write_bytes(imagecodecs.png_encode(hires))
    (spatial / "tissue_lowres_image.png").write_bytes(imagecodecs.png_encode(lowres))
    return positions


def write_spots(
    root: Path,
    *,
    version: Literal["v1", "v1_headered", "v2"] = "v2",
    barcodes: tuple[str, str, str] = _BARCODES,
) -> Path:
    """Write matching filtered HDF5 counts and spot positions, returning the positions file."""
    _write_h5(root / "filtered_feature_bc_matrix.h5", barcodes=barcodes)
    return _write_spatial(root, version=version, barcodes=barcodes)


def _write_calibrated_grid(root: Path, source_pixels: np.ndarray) -> None:
    write_spots(root)
    for name, step in (("hires", 2), ("lowres", 4)):
        (root / "spatial" / f"tissue_{name}_image.png").write_bytes(
            imagecodecs.png_encode(np.ascontiguousarray(source_pixels[::step, ::step]))
        )
