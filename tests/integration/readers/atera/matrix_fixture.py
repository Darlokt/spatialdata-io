"""Independent, deterministic AnnData-encoded Atera V1 matrix archives."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import pandas as pd
import zarr
from anndata.io import write_elem
from numcodecs import Blosc, VLenUTF8
from zarr.storage import MemoryStore

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from numpy.typing import NDArray
    from zarr.core.buffer import Buffer
    from zarr.core.common import JSON

CELL_IDS = (8_589_934_600, 4_294_967_301, 9_007_199_254_740_993)
BARCODES = ("cell-03", "007", "cell-01")
FEATURE_IDS = ("ENSG_A", "CONTROL_A", "ENSG_B", "UNASSIGNED_A")
FEATURE_NAMES = ("Duplicate symbol", "Control", "Duplicate symbol", "Unassigned")
FEATURE_TYPES = ("Gene Expression", "Negative Control Probe", "Gene Expression", "Unassigned Codeword")
TYPE_CATEGORIES = ("Unassigned Codeword", "Gene Expression", "Negative Control Probe")
CENTROIDS = ((2.5, 5.5), (0.5, 7.5), (9.5, 3.5))
COUNTS = ((11, 3, 0, 1), (0, 5, 13, 0), (17, 0, 19, 7))
DESCRIPTORS: dict[str, JSON] = {
    "clusterings": [
        {"clustering_method": "Leiden", "cluster_prefixes": ["c0", "c1"], "diffexp": {"method": "Wilcoxon"}}
    ],
    "cell_annotations": [{"annotation_method": "Azimuth", "cell_annotation_levels": [{"level_name": "broad"}]}],
}


def _frame(root: zarr.Group, name: str, data: pd.DataFrame, index_name: str) -> zarr.Group:
    # Set the native named index after writing. The identifier column is also stored
    # verbatim as an ordinary annotation in the public archives.
    write_elem(root, name, data.set_index(index_name, drop=False).rename_axis(None))
    group = root[name]
    assert isinstance(group, zarr.Group)
    group.attrs["_index"] = index_name
    del group["_index"]
    # AnnData's pandas 3 StringDtype writer uses a nullable wrapper. Native
    # Atera barcodes, feature IDs and symbols are plain VLenUTF8 arrays.
    for column, series in data.items():
        if isinstance(series.dtype, pd.StringDtype):
            key = str(column)
            del group[key]
            values = np.asarray(series.tolist(), dtype=np.dtypes.StringDType())
            node = group.create_array(key, data=values, chunks=(len(values),))
            node.attrs.update({"encoding-type": "string-array", "encoding-version": "0.2.0"})
    return group


def _write_archive(  # noqa: PLR0913 - explicit independent fixture attributes
    path: Path,
    *,
    major_axis: str,
    obs: pd.DataFrame,
    var: pd.DataFrame,
    matrix: Mapping[str, NDArray[np.generic]],
    version: tuple[int, int],
) -> None:
    entries: dict[str, Buffer] = {}
    root = zarr.open_group(store=MemoryStore(entries), mode="w", zarr_format=2)
    root.attrs.update(
        {
            "encoding-type": "anndata",
            "encoding-version": "0.1.0",
            "version": {"major": version[0], "minor": version[1]},
            "matrix_properties": {
                "major_axis": major_axis,
                "num_cells": len(obs),
                "num_features": len(var),
                "feature_types": list(TYPE_CATEGORIES),
            },
        }
    )
    obs_group = _frame(root, "obs", obs, "barcode")
    _frame(root, "var", var, "feature_id")
    group = root.create_group("X")
    group.attrs.update(
        {
            "encoding-type": "csr_matrix" if major_axis == "cell" else "csc_matrix",
            "encoding-version": "0.1.0",
            "shape": [len(obs), len(var)],
        }
    )
    for key, values in matrix.items():
        entry = group.create_array(key, data=values, chunks=(3,))
        entry.attrs.update({"encoding-type": "array", "encoding-version": "0.2.0"})
    if major_axis == "cell" and "azimuth_broad" in obs:
        root.attrs.update(DESCRIPTORS)
        category = obs_group["azimuth_broad"]
        assert isinstance(category, zarr.Group)
        # Atera stores RGBA as a packed signed 32-bit value. Include opaque
        # colours and one transparent value to separate byte order from alpha.
        category.create_array("color", data=np.asarray([0x125678FF, 0xFE762100], np.uint32).view(np.int32))
        write_elem(root, "obsm", {"X_pca": np.asarray([[1, 2], [3, 4], [5, 6]], dtype=np.float32)})
        write_elem(root, "varm", {"loadings": np.asarray([[1], [2], [3], [4]], dtype=np.float32)})
    with ZipFile(path, "w", compression=ZIP_STORED) as archive:
        for key, buffer in entries.items():
            archive.writestr(key, buffer.to_bytes())


def write_matrices(  # noqa: PLR0913 - independent controls and malformed source variants
    directory: Path,
    *,
    include_csc: bool = True,
    csc_row_order: tuple[int, ...] = (0, 1, 2),
    csc_feature_order: tuple[int, ...] = (0, 1, 2, 3),
    csr_overrides: Mapping[str, NDArray[np.generic]] | None = None,
    csc_overrides: Mapping[str, NDArray[np.generic]] | None = None,
    major_minor: tuple[int, int] = (0, 1),
    include_optional_annotations: bool = True,
) -> tuple[Path, Path | None]:
    """Write a full CSR archive and, optionally, a reduced CSC archive."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "cell_feature_matrix.zarr.zip"
    obs = pd.DataFrame(
        {
            "barcode": BARCODES,
            "cell_id": np.asarray(CELL_IDS, dtype=np.int64),
            "centroid_column": np.asarray(CENTROIDS, dtype=np.float32)[:, 0],
            "centroid_row": np.asarray(CENTROIDS, dtype=np.float32)[:, 1],
        }
    )
    var = pd.DataFrame({"feature_id": FEATURE_IDS, "feature_name": FEATURE_NAMES})
    var["feature_type"] = pd.Categorical(FEATURE_TYPES, categories=TYPE_CATEGORIES, ordered=True)
    if include_optional_annotations:
        obs["azimuth_broad"] = pd.Categorical(["type A", None, "type B"], categories=["type B", "type A"], ordered=True)
        obs["filtered"] = [False, True, False]
        var["de_azimuth_type A_logfc"] = np.asarray([1.5, -0.5, 2.5, 0.0], dtype=np.float32)
    dense = np.asarray(COUNTS, dtype=np.int32)
    # The independent CSR buffers are literal values. The test corpus has
    # interleaved gene/control features, stored zero-free, and wide exact IDs.
    csr: dict[str, NDArray[np.generic]] = {
        "data": np.asarray([11, 3, 1, 5, 13, 17, 19, 7], dtype=np.int32),
        "indices": np.asarray([0, 1, 3, 1, 2, 0, 2, 3], dtype=np.int64),
        "indptr": np.asarray([0, 3, 5, 8], dtype=np.int64),
    }
    csr.update(csr_overrides or {})
    _write_archive(path, major_axis="cell", obs=obs, var=var, matrix=csr, version=major_minor)
    if not include_csc:
        return path, None

    dense = dense[np.ix_(csc_row_order, csc_feature_order)]
    columns, rows = dense.T.nonzero()
    csc: dict[str, NDArray[np.generic]] = {
        "data": dense[rows, columns],
        "indices": rows.astype(np.int64),
        "indptr": np.concatenate((np.zeros(1, np.int64), np.bincount(columns, minlength=len(var)).cumsum())),
    }
    csc.update(csc_overrides or {})
    csc_path = directory / "csc_cell_feature_matrix.zarr.zip"
    _write_archive(
        csc_path,
        major_axis="feature",
        obs=obs.iloc[list(csc_row_order)][["barcode", "cell_id"]],
        var=var.iloc[list(csc_feature_order)][["feature_id", "feature_name"]],
        matrix=csc,
        version=major_minor,
    )
    return path, csc_path


def rewrite_barcode_chunk(path: Path, *, short_chunk: int, values: tuple[str, ...], chunk_size: int = 2) -> None:
    """Write direct UTF-8 bytes for a ragged edge, or a corrupt interior chunk."""
    base = "obs/barcode/"
    codec = Blosc()
    replacement = path.with_suffix(".rewrite.zip")
    with ZipFile(path) as source, ZipFile(replacement, "w", compression=ZIP_STORED) as target:
        metadata = json.loads(source.read(f"{base}.zarray"))
        metadata.update({"chunks": [chunk_size], "compressor": codec.get_config()})
        for key in source.namelist():
            if key not in {f"{base}.zarray", f"{base}0"}:
                target.writestr(key, source.read(key))
        target.writestr(f"{base}.zarray", json.dumps(metadata))
        for chunk_index, start in enumerate(range(0, len(BARCODES), chunk_size)):
            original = BARCODES[start : start + chunk_size]
            chunk = values if short_chunk == chunk_index else original
            data = codec.encode(VLenUTF8().encode(np.asarray(chunk, dtype=object)))
            target.writestr(f"{base}{chunk_index}", bytes(data))
    replacement.replace(path)


def rewrite_member(path: Path, name: str, replacement: str | bytes | None) -> None:
    """Replace or omit one member in an otherwise unchanged fixture."""
    temporary = path.with_suffix(".rewrite.zip")
    with ZipFile(path) as source, ZipFile(temporary, "w", compression=ZIP_STORED) as target:
        for key in source.namelist():
            if key != name:
                target.writestr(key, source.read(key))
        if replacement is not None:
            target.writestr(name, replacement)
    temporary.replace(path)
