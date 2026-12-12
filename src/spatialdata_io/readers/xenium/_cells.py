"""Materialize ``cells.zarr.zip`` identities, label mappings and summary columns.

A single ``ZipStore`` supplies the calibration and mask descriptors, plus the
identity mapping for reads that also name cells. Only table reads need segmentation
methods and summary columns. Where a nucleus set and summary counts coexist,
the number of native nuclei per owner must agree with the summary. The store
closes before return. Mask tasks reopen it by path to read individual chunks.

Store layout by family (cells ``N``, polygons ``P_k`` in set ``k``)::

    cells.zarr.zip/
    ├── cell_id              # (N,) uint32 integer IDs (XOA 1.0-1.2) or (N, 2) uint32 pairs
    ├── seg_mask_value       # (N,) uint32 label of each cell (XOA 1.3-1.9 only)
    ├── cell_summary         # (N, 7|8) float64 with attrs column_names
    ├── polygon_sets/{k}/    # XOA 2.0+: cell_index (P_k,) owning cell row, method (P_k,)
    └── masks/               # 0: nucleus, 1: cell labels (uint32); homogeneous_transform

A label is the integer ID itself (integer family), ``seg_mask_value``
(hexadecimal family; a nucleus carries its cell's label), or the polygon index
plus one within its named polygon set (polygon-set family, where a cell may have
any number of nuclei).

References
----------
- `10x Genomics, Xenium Zarr arrays and label conventions
  <https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/advanced/xoa-output-zarr>`_
- `10x Genomics, Importing segmentations in Xenium Ranger
  <https://www.10xgenomics.com/support/software/xenium-ranger/latest/analysis/running-pipelines/XR-import-segmentation>`_
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal
from zipfile import BadZipFile

import numpy as np
import pandas as pd
import pyarrow as pa
import zarr
from zarr.errors import GroupNotFoundError
from zarr.storage import ZipStore

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.image.zarr import ZarrArraySource
from spatialdata_io.readers.xenium._cell_ids import decode_cell_ids
from spatialdata_io.readers.xenium._schemas import cast_column, summary_columns

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray
    from zarr.core.metadata import ArrayMetadata

    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.xenium._version import Family

type MaskRole = Literal["nucleus", "cell"]

_MASK_KEYS: dict[MaskRole, str] = {"nucleus": "masks/0", "cell": "masks/1"}
_SET_NAMES: tuple[MaskRole, ...] = ("nucleus", "cell")
_MATRIX_RANK = 2
_ID_WIDTH = 2
_TRANSFORM_SHAPE = (4, 4)
# masks/homogeneous_transform stores 1 / pixel_size in float32; observed builds
# round it to either neighbouring float32 value.
_TRANSFORM_RTOL = 4 * float(np.finfo(np.float32).eps)


@dataclass(frozen=True, slots=True)
class CellStore:
    """Cell identities in native order, plus table annotations only when requested.

    Only polygon sets have an independent nucleus-to-cell mapping. An empty
    mapping means a present but empty set. A missing set on a polygon-set
    import precludes both masks and nucleus boundaries.
    """

    cell_ids: pd.Index
    cell_labels: NDArray[np.uint32]
    nucleus_cells: NDArray[np.int64] | None
    cell_methods: NDArray[np.str_] | None
    nucleus_centroids: NDArray[np.float64] | None
    nucleus_counts: NDArray[np.uint64] | None


@dataclass(frozen=True, slots=True)
class MaskGrid:
    """Lazy YX mask sources sharing one calibrated XY spacing in micrometres."""

    sources: Mapping[MaskRole, ZarrArraySource]
    spacing_xy: tuple[float, float]


@dataclass(frozen=True, slots=True)
class Segmentation:
    """Lazy mask descriptors and any requested identity arrays from one closed store."""

    masks: MaskGrid | None
    cells: CellStore | None


@dataclass(frozen=True, slots=True)
class _Store:
    """Typed access to one open zarr group with contextual failures."""

    group: zarr.Group
    path: ArtifactFile
    context: ReaderErrorContext

    def error(self, *, found: str, expected: str) -> ReaderFormatError:
        """Construct an error tied to this native cell store."""
        return ReaderFormatError(context=self.context, path=self.path, found=found, expected=expected)

    def validate_family(self, family: Family) -> None:
        """Cross-check the native identity layout with experiment.xenium."""
        markers = ("seg_mask_value" in self.group, "polygon_sets" in self.group)
        if markers != (family == "hex_ids", family == "polygon_sets"):
            raise self.error(
                found=f"seg_mask_value/polygon_sets presence {markers}",
                expected=f"the {family} layout of experiment.xenium",
            )

    def array(self, key: str) -> zarr.Array[ArrayMetadata]:
        """Require a Zarr array at the given store key."""
        node = self.group.get(key)
        if not isinstance(node, zarr.Array):
            raise self.error(found=f"no array {key!r}", expected=f"a {key!r} array")
        return node

    def integers(self, key: str, *, length: int | None = None) -> np.ndarray:
        """Check the integer vector's declared size before reading its payload."""
        array = self.array(key)
        if array.ndim != 1 or np.dtype(array.dtype).kind not in "ui":
            raise self.error(
                found=f"{key!r} with shape {array.shape} and dtype {array.dtype}",
                expected=f"a 1-D {key!r} array of integers",
            )
        if length is not None and array.shape != (length,):
            raise self.error(found=f"{array.size} {key} entries", expected=f"{length} {key} entries")
        return np.asarray(array[:])


def _labels(store: _Store, values: np.ndarray, name: str) -> NDArray[np.uint32]:
    """Require unique positive uint32 mask labels."""
    if len(np.unique(values)) != len(values) or (values <= 0).any() or values.max(initial=0) > np.iinfo(np.uint32).max:
        raise store.error(found=f"duplicate, zero or out-of-range {name}", expected=f"unique positive uint32 {name}")
    return values.astype(np.uint32, copy=False)


def _hex_ids(store: _Store) -> pd.Index:
    """Decode the native unsigned prefix and suffix pairs into unique cell IDs."""
    pairs = store.array("cell_id")
    if pairs.ndim != _MATRIX_RANK or pairs.shape[1] != _ID_WIDTH or np.dtype(pairs.dtype) != np.uint32:
        raise store.error(
            found=f"cell_id of shape {pairs.shape} and dtype {pairs.dtype}",
            expected="(N, 2) uint32 prefix/suffix pairs",
        )
    ids = pd.Index(decode_cell_ids(np.asarray(pairs[:])), dtype="str")
    if not ids.is_unique:
        raise store.error(found="repeated decoded cell IDs", expected="unique cell IDs")
    return ids


def _polygon_set_roles(store: _Store) -> dict[MaskRole, int]:
    """Match cell and optional nucleus roles to stored set indices in declared name order."""
    names = store.group.attrs.get("polygon_set_names")
    sets = store.group.get("polygon_sets")
    stored = sorted(sets.group_keys()) if isinstance(sets, zarr.Group) else []
    if (
        not isinstance(names, list)
        or not all(isinstance(name, str) for name in names)
        or "cell" not in names
        or len(set(names)) != len(names)
        or not set(names) <= set(_SET_NAMES)
    ):
        raise store.error(
            found=f"polygon_set_names {names!r}", expected="distinct names from ('nucleus', 'cell') including 'cell'"
        )
    if stored != [str(i) for i in range(len(names))]:
        raise store.error(found=f"polygon sets {stored} named {names!r}", expected="one stored polygon set per name")
    return {role: names.index(role) for role in _SET_NAMES if role in names}


def _methods(store: _Store, cell_set: str, cell_index: NDArray[np.int64]) -> NDArray[np.str_]:
    """Align the named methods to cell order for table annotations."""
    n_cells = len(cell_index)
    methods = store.group.attrs.get("segmentation_methods")
    method_index = store.integers(f"{cell_set}/method", length=n_cells)
    if (
        not isinstance(methods, list)
        or any(not isinstance(method, str) or not method for method in methods)
        or (method_index < 0).any()
        or (method_index >= len(methods)).any()
    ):
        raise store.error(
            found="cell methods outside segmentation_methods",
            expected="indexes into the segmentation_methods attribute",
        )

    cell_methods = np.empty(n_cells, dtype=object)
    cell_methods[cell_index] = np.asarray(methods, dtype=object)[method_index.astype(np.int64)]

    return cell_methods.astype(np.str_)


def _polygon_sets(
    store: _Store, roles: dict[MaskRole, int], n_cells: int, *, table: bool
) -> tuple[NDArray[np.uint32], NDArray[np.int64] | None, NDArray[np.str_] | None]:
    """Return one-based cell labels, optional nucleus owners and any requested cell methods.

    Labels and methods follow cell order. Each nucleus owner is a zero-based
    cell row in nucleus polygon order, so the same cell may occur repeatedly.
    """
    cell_set = f"polygon_sets/{roles['cell']}"
    cell_index = store.integers(f"{cell_set}/cell_index", length=n_cells)
    if not np.array_equal(np.sort(cell_index), np.arange(n_cells)):
        raise store.error(found="cell polygons not one per cell", expected="one cell polygon per cell")

    cell_index = cell_index.astype(np.int64)
    # Label p + 1 belongs to cell cell_index[p].
    cell_labels = np.empty(n_cells, dtype=np.uint32)
    cell_labels[cell_index] = np.arange(1, n_cells + 1, dtype=np.uint32)

    nucleus_cells = None
    if "nucleus" in roles:
        owners = store.integers(f"polygon_sets/{roles['nucleus']}/cell_index")
        if (owners < 0).any() or (owners >= n_cells).any():
            raise store.error(found="nuclei owned by unknown cells", expected="nucleus cell_index values below N")
        nucleus_cells = owners.astype(np.int64)

    return cell_labels, nucleus_cells, _methods(store, cell_set, cell_index) if table else None


def _summary(store: _Store, n_cells: int) -> tuple[NDArray[np.float64], NDArray[np.uint64] | None]:
    """Return nucleus centroids (NaN without a nucleus) and, when stored, nucleus counts."""
    summary = store.array("cell_summary")
    columns = summary_columns(
        summary.shape,
        np.dtype(summary.dtype),
        summary.attrs.get("column_names"),
        n_cells,
        path=store.path,
        context=store.context,
    )

    def column(name: str) -> NDArray[np.float64]:
        """Select one summary field by name, independent of stored column order."""
        return np.asarray(summary[:, columns.index(name)], dtype=np.float64)

    centroids = np.column_stack([column("nucleus_centroid_x"), column("nucleus_centroid_y")])
    if np.isinf(centroids).any():
        raise store.error(found="infinite nucleus centroids", expected="finite nucleus centroids or NaN")
    if "nucleus_count" not in columns:
        return centroids, None

    counts = column("nucleus_count")
    # The checked cast rejects nonfinite, fractional, negative and overflowing counts.
    counts_column = cast_column(
        pa.chunked_array([counts]), pa.uint64(), "nucleus_count", path=store.path, context=store.context
    )
    return centroids, counts_column.to_numpy()


def _masks(store: _Store, pixel_size: float) -> MaskGrid | None:
    """Check mask grids and the micrometre-to-pixel transform without decoding labels.

    The stored transform maps physical XY to pixel indices. All
    available masks must agree on their YX shape. Return paths and chunk
    metadata so tasks can reopen the ZIP after discovery.
    """
    masks: dict[MaskRole, ZarrArraySource] = {}
    for role, key in _MASK_KEYS.items():
        node = store.group.get(key)
        if node is None:
            continue
        # Every XOA version writes uint32 masks; this also keeps label pyramids exact.
        if not isinstance(node, zarr.Array) or node.ndim != _MATRIX_RANK or np.dtype(node.dtype) != np.uint32:
            raise store.error(found=f"{key} {node!r}", expected="a 2-D uint32 label mask")
        masks[role] = ZarrArraySource(
            store=store.path,
            key=node.path,
            zarr_format=2,
            shape=node.shape,
            chunks=node.chunks,
            dtype=np.dtype(node.dtype),
        )

    if not masks:
        return None
    if len({mask.shape for mask in masks.values()}) != 1:
        raise store.error(
            found=f"mask shapes {[m.shape for m in masks.values()]}", expected="equal nucleus and cell masks"
        )

    matrix = store.array("masks/homogeneous_transform")
    if matrix.shape != _TRANSFORM_SHAPE or np.dtype(matrix.dtype).kind != "f":
        raise store.error(found=f"transform {matrix!r}", expected="a floating 4x4 masks/homogeneous_transform")
    transform = np.asarray(matrix[:], dtype=np.float64)
    expected = np.diag([1 / pixel_size, 1 / pixel_size, 1.0, 1.0])
    if not np.isfinite(transform).all() or not np.allclose(transform, expected, rtol=_TRANSFORM_RTOL, atol=0):
        raise store.error(
            found=f"masks/homogeneous_transform {transform.tolist()}",
            expected=f"diag(1/pixel_size, 1/pixel_size, 1, 1) for pixel_size {pixel_size}",
        )
    # A nominal reciprocal can move an event across a label edge. Invert the
    # stored coefficients in float64 to preserve the producer's lookup grid.
    spacing_xy = (1 / float(transform[0, 0]), 1 / float(transform[1, 1]))
    if not np.isfinite(spacing_xy).all():
        raise store.error(found=f"mask spacing {spacing_xy}", expected="finite inverse mask scales in micrometres")
    return MaskGrid(masks, spacing_xy)


def _identities(store: _Store, family: Family, roles: dict[MaskRole, int], *, table: bool) -> CellStore:
    """Resolve labels in cell order without assuming labels equal row numbers.

    Integer IDs double as labels. Hexadecimal IDs need the stored mask
    values or a polygon-set permutation. If table annotations are needed,
    compare any reported nucleus counts with the full set of owners.
    """
    methods = owners = centroids = counts = None
    if family == "integer_ids":
        labels = _labels(store, store.integers("cell_id"), "integer cell IDs")
        ids = pd.Index(labels)
    else:
        ids = _hex_ids(store)
        if family == "hex_ids":
            labels = _labels(store, store.integers("seg_mask_value", length=len(ids)), "seg_mask_value labels")
        else:
            labels, owners, methods = _polygon_sets(store, roles, len(ids), table=table)

    if table:
        centroids, counts = _summary(store, len(ids))
        if (
            owners is not None
            and counts is not None
            and not np.array_equal(np.bincount(owners, minlength=len(ids)).astype(np.uint64), counts)
        ):
            raise store.error(
                found="nucleus_count differing from nucleus owners",
                expected="one count per cell matching the native nucleus set",
            )
    return CellStore(ids, labels, owners, methods, centroids, counts)


def read_cells_store(
    path: ArtifactFile,
    family: Family,
    *,
    pixel_size: float,
    context: ReaderErrorContext,
    mode: Literal["masks", "identities", "table"] = "table",
) -> Segmentation:
    """Read the requested cell metadata and return lazy mask descriptors after closing the store.

    Mask-only reads never load cell arrays. Mixed reads without a table need
    the label mapping but no summary or method columns. Single-set transcript assignment
    imports have no usable masks even if placeholder arrays are present.
    """
    try:
        with ZipStore(path, read_only=True) as zip_store:
            store = _Store(zarr.open_group(store=zip_store, mode="r", zarr_format=2), path, context)
            store.validate_family(family)
            roles = _polygon_set_roles(store) if family == "polygon_sets" else {}
            masks = _masks(store, pixel_size)
            if roles and "nucleus" not in roles:
                masks = None

            cells = None if mode == "masks" else _identities(store, family, roles, table=mode == "table")
            return Segmentation(masks, cells)
    except (BadZipFile, GroupNotFoundError) as error:
        raise ReaderFormatError(
            context=context, path=path, found=str(error), expected="a readable cells.zarr.zip group"
        ) from error
