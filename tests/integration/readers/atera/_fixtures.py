"""Write independent synthetic Atera artifacts in native ROI layout."""

from __future__ import annotations

import json
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal
from uuid import NAMESPACE_URL, uuid5
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import pandas as pd
import tifffile
import zarr
from anndata.io import write_elem
from numcodecs import Blosc, VLenUTF8
from zarr.storage import LocalStore, MemoryStore, ZipStore

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from numpy.typing import NDArray
    from zarr.core.buffer import Buffer
    from zarr.core.common import JSON

CHANNELS = ("DAPI", "ATP1A1/CD45/E-Cadherin", "18S", "alphaSMA/Vimentin")
IMAGE_ENTRY = "morphology_2d/ch0000_dapi.ome.tif"
VOLUME_ENTRY = "morphology_3d/ch0000_dapi_3d.ome.tif"


def write_manifest(root: Path, *, stained: bool = True) -> Path:
    manifest = {
        "major_version": 1,
        "minor_version": 2,
        "chemistry_version": "Atera v1",
        "analysis_sw_version": "atera-1.0.0.0",
        "segmentation_stain": "atera_cell_segmentation_stains_v1" if stained else "atera_dapi_18s_only_v1",
        "pixel_size": 0.25,
        "z_step_size": 3.0,
        "images": {"morphology_2d_filepath": IMAGE_ENTRY, "morphology_3d_filepath": VOLUME_ENTRY},
        "explorer_files": {
            "transcripts_zarr_filepath": "transcripts.zarr.zip",
            "cell_feature_zarr_filepath": "cell_feature_matrix.zarr.zip",
            "cell_feature_viz_zarr_filepath": "csc_cell_feature_matrix.zarr.zip",
            "cells_zarr_filepath": "cells.zarr.zip",
        },
    }
    path = root / "experiment.spatial"
    path.write_text(json.dumps(manifest))
    return path


def write_images(
    root: Path,
    *,
    stained: bool = True,
    channel_names: tuple[str, ...] | None = None,
    focus_levels: tuple[tuple[int, int], ...] | None = None,
    even_grid: bool = False,
) -> None:
    channels = channel_names or (CHANNELS if stained else ("DAPI", "18S"))
    height, width, depth = (32, 64, 4) if even_grid else (33, 35, 3)
    native_level = (height // 2, width // 2)
    if focus_levels is None:
        focus_levels = (native_level,)
    directory = (root / IMAGE_ENTRY).parent
    directory.mkdir()
    # FirstC in TiffData orders the planes even when the peer filenames sort in reverse.
    names = ("ch0000_dapi.ome.tif", *(f"ch{i:04d}.ome.tif" for i in reversed(range(1, len(channels)))))
    uuids = [f"urn:uuid:{uuid5(NAMESPACE_URL, name)}" for name in names]
    channel_xml = "".join(f'<Channel ID="Channel:{i}" Name="{c}" SamplesPerPixel="1"/>' for i, c in enumerate(channels))
    mapping = "".join(
        f'<TiffData FirstC="{i}" FirstZ="0" FirstT="0" IFD="0" PlaneCount="1">'
        f'<UUID FileName="{name}">{uuids[i]}</UUID></TiffData>'
        for i, name in enumerate(names)
    )
    for i, name in enumerate(names):
        xml = (
            f'<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06" UUID="{uuids[i]}">'
            f'<Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" '
            f'SizeX="{width}" SizeY="{height}" SizeZ="1" SizeC="{len(channels)}" SizeT="1" '
            f'PhysicalSizeX="0.25" PhysicalSizeY="0.25">{channel_xml}{mapping}</Pixels></Image></OME>'
        )
        with tifffile.TiffWriter(directory / name, ome=False) as tiff:
            tiff.write(
                np.full((height, width), i + 10, np.uint16),
                tile=(16, 16),
                metadata=None,
                description=xml,
                subifds=len(focus_levels),
            )
            for level, shape in enumerate(focus_levels, start=1):
                tiff.write(np.full(shape, i + 100 * level, np.uint16), tile=(16, 16), metadata=None, subfiletype=1)

    volume = root / VOLUME_ENTRY
    volume.parent.mkdir()
    with tifffile.TiffWriter(volume, ome=True) as tiff:
        planes = np.arange(depth, dtype=np.uint16) * (2 if even_grid else 1)
        base = np.broadcast_to(planes[:, None, None], (depth, height, width))
        tiff.write(
            base,
            photometric="minisblack",
            subifds=1,
            tile=(16, 16),
            metadata={
                "axes": "ZYX",
                "PhysicalSizeX": 0.25,
                "PhysicalSizeY": 0.25,
                "PhysicalSizeZ": 3.0,
                "Channel": {"Name": ["DAPI"]},
            },
        )
        reduced_height, reduced_width = native_level
        tiff.write(
            base[:, :reduced_height, :reduced_width] + 30, photometric="minisblack", tile=(16, 16), subfiletype=1
        )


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


def write_cells(  # noqa: PLR0913 - Each option controls one source declaration.
    path: Path,
    *,
    mask_shape: tuple[int, int] = MASK_SHAPE,
    grid_attrs: Mapping[str, JSON] | None = None,
    invalid_cell: bool = False,
    attrs: Mapping[str, JSON] | None = None,
    overrides: Mapping[str, NDArray[np.generic] | None] | None = None,
) -> None:
    """Write a cells ZIP, optionally replacing or omitting individual arrays."""
    cell_mask = np.zeros(mask_shape, dtype=np.uint32)
    cell_mask[1:4, 1:4] = 1
    cell_mask[4:7, 5:8] = 2
    cell_mask[1:4, 6:9] = 3
    nucleus_mask = np.zeros(mask_shape, dtype=np.uint32)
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
        if grid_attrs is not None:
            group.create_group("gridded_polygon_sets/1", attributes=dict(grid_attrs))
        for key, values in arrays.items():
            if values is not None:
                if key in ("masks/0", "masks/1") and values.ndim == 2:
                    chunks: tuple[int, int] | Literal["auto"] = MASK_CHUNKS
                elif key.endswith("/vertices") and values.ndim == 2:
                    chunks = (2, max(1, min(values.shape[1], 6)))
                else:
                    chunks = "auto"
                group.create_array(key, data=values, chunks=chunks)


MATRIX_CELL_IDS = (8_589_934_600, 4_294_967_301, 9_007_199_254_740_993)
BARCODES = ("cell-03", "007", "cell-01")
FEATURE_IDS = ("ENSG_A", "CONTROL_A", "ENSG_B", "UNASSIGNED_A")
FEATURE_NAMES = ("Duplicate symbol", "Control", "Duplicate symbol", "Unassigned")
FEATURE_TYPES = ("Gene Expression", "Negative Control Probe", "Gene Expression", "Unassigned Codeword")
TYPE_CATEGORIES = ("Unassigned Codeword", "Gene Expression", "Negative Control Probe")
CENTROIDS = ((1.75, 0.5), (0.5, 0.625), (1.5, 1.25))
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
        category.create_array(
            "color",
            attributes={"encoding-type": "array", "encoding-version": "0.2.0"},
            data=np.asarray([0x125678FF, 0xFE762100], np.uint32).view(np.int32),
        )
        write_elem(root, "obsm", {"X_pca": np.asarray([[1, 2], [3, 4], [5, 6]], dtype=np.float32)})
        write_elem(root, "varm", {"loadings": np.asarray([[1], [2], [3], [4]], dtype=np.float32)})
    with ZipFile(path, "w", compression=ZIP_STORED) as archive:
        for key, buffer in entries.items():
            archive.writestr(key, buffer.to_bytes())


def write_matrices(  # noqa: PLR0913 - independent controls and malformed source variants
    directory: Path,
    *,
    feature_ids: tuple[str, ...] = FEATURE_IDS,
    feature_names: tuple[str, ...] = FEATURE_NAMES,
    csc_cell_ids: tuple[int, ...] = MATRIX_CELL_IDS,
    include_csc: bool = True,
    csc_row_order: tuple[int, ...] = (0, 1, 2),
    csc_feature_order: tuple[int, ...] = (0, 1, 2, 3),
    csr_overrides: Mapping[str, NDArray[np.generic]] | None = None,
    csc_overrides: Mapping[str, NDArray[np.generic]] | None = None,
    major_minor: tuple[int, int] = (0, 1),
    include_optional_annotations: bool = True,
    statistic_name: str = "de_azimuth_type_A_logfc",
) -> tuple[Path, Path | None]:
    """Write a full CSR archive and, optionally, a reduced CSC archive."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "cell_feature_matrix.zarr.zip"
    obs = pd.DataFrame(
        {
            "barcode": BARCODES,
            "cell_id": np.asarray(MATRIX_CELL_IDS, dtype=np.int64),
            "centroid_column": np.asarray(CENTROIDS, dtype=np.float32)[:, 0],
            "centroid_row": np.asarray(CENTROIDS, dtype=np.float32)[:, 1],
        }
    )
    var = pd.DataFrame({"feature_id": feature_ids, "feature_name": feature_names})
    var["feature_type"] = pd.Categorical(FEATURE_TYPES, categories=TYPE_CATEGORIES, ordered=True)
    if include_optional_annotations:
        obs["azimuth_broad"] = pd.Categorical(["type A", None, "type B"], categories=["type B", "type A"], ordered=True)
        obs["filtered"] = [False, True, False]
        var[statistic_name] = np.asarray([1.5, -0.5, 2.5, 0.0], dtype=np.float32)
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
        obs=obs.assign(cell_id=csc_cell_ids).iloc[list(csc_row_order)][["barcode", "cell_id"]],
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


TRANSCRIPT_NAMES = ("G1", "G2", "NegativeControl", "EMPTY")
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


def write_transcripts(
    path: Path, *, joint: bool = False, configure: Callable[[zarr.Group], None] | None = None
) -> Path:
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
                    "gene_names": list(TRANSCRIPT_NAMES),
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
                    "gene_counts": [2, 3, 2, 0],
                    "codeword_counts": [3, 1, 2, 1],
                    "grid_size": 2.0,
                },
            )
            _write_tile(
                grid,
                "0,0",
                locations=((0.125, 1.25, 0.0), (0.25, 1.5, 0.75), (0.5, 1.75, 1.5), (0.75, 2.0, 2.25)),
                cells=((8, 2), (5, 1), (4_294_967_295, 4_294_967_295), (5, 1) if joint else (4_294_967_295, 3)),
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
                cells=((1, 2_097_152), (8, 2) if joint else (9, 2_147_483_648), (8, 2)),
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
