"""Read native AnnData annotations and link the finished Atera expression table.

In ``cell_feature_matrix.zarr.zip``, ``obs/barcode`` indexes observations,
``obs/cell_id`` stores packed signed IDs and ``var/feature_id`` indexes
features. ``var/feature_name`` is a display annotation and may repeat.
Embeddings and category colours come from the primary archive. The optional
CSC supplies projected counts only after its barcode and feature-ID axes
match the primary axes in order. A cell selection resolves packed IDs to
primary row positions and reads the corresponding CSR spans. The selected
embeddings use these same positions. Producer clustering and annotation
descriptors are stored as JSON strings in ``uns["atera"]``.

When present, ``obs/centroid_column`` and ``obs/centroid_row`` give X and Y
in global micrometres for ``obsm["spatial"]``. Linkage aligns ``obs/cell_id``
to the independent segmentation population. A projected mask table uses the
original one-based cell ordinals. The shape target uses packed IDs and models
only cells with retained outlines, including after zero-vertex omissions.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import zarr
from anndata import AnnData
from zarr.core.metadata.v2 import ArrayV2Metadata
from zarr.core.sync import sync

from spatialdata_io._positions import POSITIONS_KEY
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError, add_reader_context
from spatialdata_io.readers._utils.names import colliding_element_names, contains_element_name, sanitize_column_names
from spatialdata_io.readers._utils.table.annotations import prepare_anndata_dataframe
from spatialdata_io.readers._utils.table.linkage import parse_linked_table
from spatialdata_io.readers._utils.table.membership import TableLinkage
from spatialdata_io.readers.atera._matrix import matrix_error, read_expression, read_matrix_source
from spatialdata_io.readers.atera._schemas import (
    ANNDATA_ENCODING,
    ARRAY_ENCODING,
    CATEGORICAL_ENCODING,
    DATAFRAME_ENCODING,
    MAPPING_ENCODING,
    STRING_ARRAY_ENCODING,
    TABLE_CENTROIDS,
    TABLE_OBS_REQUIRED,
    TABLE_OBS_RESERVED,
    TABLE_VAR_REQUIRED,
    anndata_encoding,
    array,
    group_at,
    open_group,
    validate_codecs,
)
from spatialdata_io.readers.atera._version import native_version

if TYPE_CHECKING:
    from collections.abc import Generator
    from typing import Literal

    from numpy.typing import NDArray
    from scipy.sparse import csr_array
    from zarr.abc.numcodec import Numcodec
    from zarr.core.metadata import ArrayMetadata

    from spatialdata_io._positions import PositionsMetadata
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_GENE = "Gene Expression"
_CONTEXT = ReaderErrorContext("atera", "cell feature matrix")
_EMBEDDING_DIMENSIONS = 2


@dataclass(frozen=True, slots=True)
class _FrameSource:
    artifact: ArtifactFile
    group: zarr.Group
    identifier: str
    columns: tuple[str, ...]


def _read_version(root: zarr.Group, artifact: ArtifactFile) -> str:
    """Validate the native version mapping of one count archive."""
    version = root.attrs.get("version")
    if not isinstance(version, dict):
        raise matrix_error(
            artifact,
            found=f"matrix version {version!r}",
            expected="matrix version mapping with major and minor",
        )
    return native_version(version.get("major"), version.get("minor"), artifact=artifact)


@contextmanager
def _open_matrix(artifact: ArtifactFile) -> Generator[zarr.Group]:
    """Own the matrix ZIP while checking AnnData encoding and adding artifact context."""
    with open_group(artifact) as root:
        version = _read_version(root, artifact)
        context = ReaderErrorContext("atera", artifact.name, version)
        encoding = anndata_encoding(root)
        if encoding != ANNDATA_ENCODING:
            raise ReaderFormatError(
                context=context,
                path=artifact,
                found=f"matrix encoding {encoding!r}",
                expected=f"AnnData encoding {ANNDATA_ENCODING!r}",
            )
        try:
            yield root
        except (ValueError, KeyError, OSError) as error:
            add_reader_context(error, context=context, path=artifact)
            raise


def _frame_source(root: zarr.Group, artifact: ArtifactFile, name: str, required: tuple[str, ...]) -> _FrameSource:
    """Validate the annotation frame header and retain its declared column order."""
    group = group_at(root, name)
    header = group.attrs.get("column-order")
    encoding = anndata_encoding(group)
    if encoding != DATAFRAME_ENCODING or group.attrs.get("_index") != required[0]:
        raise matrix_error(
            artifact,
            found=f"{name} encoding {encoding!r}, index {group.attrs.get('_index')!r}",
            expected=f"AnnData encoding {DATAFRAME_ENCODING!r} and index {required[0]!r}",
        )
    if not isinstance(header, list) or not all(isinstance(item, str) and item for item in header):
        raise matrix_error(artifact, found=f"invalid {name} column-order", expected="a list of nonempty column names")

    columns = tuple(item for item in header if isinstance(item, str))
    if not set(required).issubset(columns) or len(set(columns)) != len(columns):
        raise matrix_error(
            artifact, found=f"missing or repeated {name} columns", expected=f"distinct columns including {required!r}"
        )
    return _FrameSource(artifact, group, required[0], columns)


def _read_utf8(node: zarr.Array[ArrayMetadata], metadata: ArrayV2Metadata, utf8: Numcodec) -> NDArray[np.generic]:
    """Read variable-length text, including the shortened final chunk written by early exports."""
    size, chunk = node.shape[0], node.chunks[0]
    edge = size % chunk
    if not edge:
        return np.asarray(node[:])

    # Older Atera stores write only the actual items in the last vlen-UTF8
    # chunk. Zarr reshapes the decoded chunk to its nominal size. Handle the
    # one physical edge directly, without patching the codec or reopening ZIP.
    tail_index = size // chunk
    chunk_path = node.store_path / metadata.encode_chunk_key((tail_index,))
    encoded = sync(chunk_path.get())
    if encoded is None:
        return np.asarray(node[:])

    raw = encoded.to_bytes()
    codec = metadata.compressor
    data = np.asarray(utf8.decode(codec.decode(raw) if codec is not None else raw))
    if data.shape not in {(edge,), (chunk,)}:
        message = f"{node.path} trailing chunk has {data.shape} items; expected {(edge,)} or {(chunk,)}."
        raise ValueError(message)

    tail = data[:edge]
    if tail_index == 0:
        return tail
    return np.concatenate((np.asarray(node[: tail_index * chunk]).astype(object), tail))


def _array_values(node: zarr.Array[ArrayMetadata], artifact: ArtifactFile) -> NDArray[np.generic]:
    """Decode a native annotation array with contextual errors and vlen-UTF8 edge support."""
    try:
        metadata = node.metadata
        if isinstance(metadata, ArrayV2Metadata) and node.ndim == 1:
            filters = metadata.filters or ()
            if len(filters) == 1 and filters[0].codec_id == "vlen-utf8":
                return _read_utf8(node, metadata, filters[0])
        return np.asarray(node[:])
    except (RuntimeError, ValueError) as error:
        raise matrix_error(
            artifact, found=f"{node.path}: {error}", expected="decodable native annotation chunks"
        ) from error


def _category(node: zarr.Group, artifact: ArtifactFile) -> pd.Categorical:
    """Decode native category values and checked integer codes in source order."""
    codes = array(node, "codes")
    categories = array(node, "categories")
    order = node.attrs.get("ordered")
    if codes.ndim != 1 or codes.dtype.kind not in "iu" or categories.ndim != 1 or type(order) is not bool:
        raise matrix_error(
            artifact,
            found=f"invalid categorical encoding in {node.path}",
            expected="integer codes, categories and order",
        )

    # The validated Zarr metadata establishes the integer scalar family.
    raw_codes = cast("NDArray[np.integer]", _array_values(codes, artifact))
    values = _array_values(categories, artifact)
    try:
        return pd.Categorical.from_codes(raw_codes, categories=pd.Index(values), ordered=order)
    except ValueError as error:
        raise matrix_error(
            artifact, found=f"{node.path}: {error}", expected="valid categorical codes and unique categories"
        ) from error


def _column(source: _FrameSource, name: str) -> NDArray[np.generic] | pd.Categorical:
    """Read a supported one-dimensional AnnData annotation or categorical."""
    node = source.group.get(name)
    if (
        isinstance(node, zarr.Array)
        and node.ndim == 1
        and anndata_encoding(node) in (ARRAY_ENCODING, STRING_ARRAY_ENCODING)
    ):
        validate_codecs(node)
        return _array_values(node, source.artifact)
    if isinstance(node, zarr.Group) and anndata_encoding(node) == CATEGORICAL_ENCODING:
        return _category(node, source.artifact)
    raise matrix_error(
        source.artifact,
        found=f"missing or unsupported annotation {source.group.path}/{name}",
        expected="a native one-dimensional AnnData annotation array or categorical",
    )


def _strings(values: pd.Index, artifact: ArtifactFile, name: str, *, unique: bool = True) -> None:
    """Require nonempty literal strings, optionally with unique values."""
    if not all(isinstance(value, str) and value for value in values) or (unique and values.has_duplicates):
        raise matrix_error(
            artifact, found=f"invalid {name} values", expected=f"{'unique ' if unique else ''}nonempty literal strings"
        )


def _index(source: _FrameSource) -> pd.Index:
    """Build the frame index from its declared annotation and require unique identifiers."""
    values = _column(source, source.identifier)
    index = pd.Index(values)
    _strings(index, source.artifact, source.identifier)
    return index


def _frame(source: _FrameSource) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Assemble aligned annotations with safe output names and their category colors."""
    index = _index(source)
    data = {name: index.array if name == source.identifier else _column(source, name) for name in source.columns}
    if any(len(values) != len(index) for values in data.values()):
        raise matrix_error(
            source.artifact, found=f"unequal lengths in {source.group.path}", expected=f"{len(index)} rows per column"
        )

    if source.identifier == "barcode":
        conflicts = [name for name in TABLE_OBS_RESERVED if contains_element_name(source.columns, name)]
        if conflicts:
            raise matrix_error(
                source.artifact, found=f"reserved obs columns {conflicts!r}", expected="no reader-owned linkage columns"
            )

    reserved = (*TABLE_OBS_REQUIRED, *TABLE_CENTROIDS) if source.identifier == "barcode" else TABLE_VAR_REQUIRED
    names = sanitize_column_names(source.columns, source=f"atera: {source.group.path} annotations", reserved=reserved)
    columns = dict(zip(names, data.values(), strict=True))
    colors = _colors(source, data, names)
    return pd.DataFrame(columns, index=index), colors


def _colors(
    source: _FrameSource,
    data: dict[str, NDArray[np.generic] | pd.Categorical | pd.api.extensions.ExtensionArray],
    names: list[str],
) -> dict[str, list[str]]:
    """Decode packed RGBA palettes for categorical annotations that declare colors."""
    colors: dict[str, list[str]] = {}
    for original, name in zip(source.columns, names, strict=True):
        values = data[original]
        if not isinstance(values, pd.Categorical):
            continue
        group = group_at(source.group, original)
        if "color" in group:
            color = array(group, "color")
            if color.dtype.newbyteorder("=") not in {np.dtype(np.int32), np.dtype(np.uint32)} or color.shape != (
                len(values.categories),
            ):
                raise matrix_error(
                    source.artifact,
                    found=f"invalid color array for {group.path}",
                    expected="one packed 32-bit RGBA value per category",
                )
            packed = np.asarray(color[:], dtype=np.uint32)
            colors[f"{name}_colors"] = [f"#{value:08x}" for value in packed]
    return colors


def _embeddings(
    root: zarr.Group, artifact: ArtifactFile, name: str, axis_size: int, selected: NDArray[np.intp] | None = None
) -> dict[str, NDArray[np.generic]]:
    """Read optional numeric embedding matrices, projecting to the selected axis positions."""
    if name not in root:
        return {}
    group = group_at(root, name)
    encoding = anndata_encoding(group)
    if encoding != MAPPING_ENCODING:
        raise matrix_error(
            artifact, found=f"{name} encoding {encoding!r}", expected=f"AnnData encoding {MAPPING_ENCODING!r}"
        )
    keys = sorted(group.keys())
    if name == "obsm" and contains_element_name(keys, "spatial"):
        raise matrix_error(artifact, found="reserved obsm key spatial", expected="no reader-owned centroid slot")

    names = sanitize_column_names(keys, source=f"atera: {name} embedding keys", kind="uns")
    result: dict[str, NDArray[np.generic]] = {}
    for source, output in zip(keys, names, strict=True):
        node = array(group, source)
        if (
            anndata_encoding(node) != ARRAY_ENCODING
            or node.ndim != _EMBEDDING_DIMENSIONS
            or node.shape[0] != axis_size
            or node.dtype.kind not in "iuf"
        ):
            raise matrix_error(
                artifact, found=f"invalid embedding {node.path}", expected=f"a numeric 2D array with {axis_size} rows"
            )
        result[output] = np.asarray(
            node[:] if selected is None or len(selected) == axis_size else node.oindex[selected, :]
        )
    return result


def _select_features(
    var: pd.DataFrame, *, feature_types: tuple[str, ...] | Literal["all"] | None, feature_ids: tuple[str, ...] | None
) -> NDArray[np.intp]:
    """Resolve the feature selection to positions in the original matrix order."""
    if feature_types == "all":
        return np.arange(len(var), dtype=np.intp)
    values, requested, option = (
        (var.index, feature_ids, "feature_ids")
        if feature_ids is not None
        else (var["feature_type"], (_GENE,) if feature_types is None else feature_types, "feature_types")
    )
    present = set(values)
    missing = tuple(value for value in requested if value not in present)
    if missing:
        message = f"Unknown Atera {option}: {missing!r}."
        raise ValueError(message)
    return np.flatnonzero(values.isin(requested))


def _validate_cells(obs: pd.DataFrame, artifact: ArtifactFile) -> None:
    """Check packed matrix cell identifiers for dtype, uniqueness and the reserved sentinel."""
    ids = pd.Index(obs["cell_id"])
    if ids.dtype != np.dtype(np.int64) or ids.has_duplicates or -1 in ids:
        raise matrix_error(
            artifact, found="invalid obs cell_id", expected="unique packed int64 cell IDs without sentinel"
        )


def _centroids(obs: pd.DataFrame, artifact: ArtifactFile) -> NDArray[np.float64] | None:
    """Read optional native centroids, requiring both columns and finite XY values."""
    if not any(name in obs for name in TABLE_CENTROIDS):
        return None
    if not all(name in obs and obs[name].dtype.kind in "iuf" for name in TABLE_CENTROIDS):
        raise matrix_error(artifact, found="invalid obs centroids", expected=f"numeric columns {TABLE_CENTROIDS!r}")

    coords = obs[list(TABLE_CENTROIDS)].to_numpy(dtype=np.float64)
    if not np.isfinite(coords).all():
        raise matrix_error(artifact, found="nonfinite obs centroids", expected="finite physical XY coordinates")
    return coords


def _add_centroids(table: AnnData, coords: NDArray[np.float64]) -> None:
    """Attach physical XY coordinates and their units to the owned table."""
    positions: PositionsMetadata = {
        "schema_version": 1,
        "coordinates": {
            "spatial": {
                "axes": ["x", "y"],
                "units": "micrometer",
                "frame": "global",
                "position": "vendor cell centroid",
            }
        },
    }
    table.obsm["spatial"] = coords
    table.uns[POSITIONS_KEY] = positions


def _read_csc(
    artifact: ArtifactFile,
    obs: pd.DataFrame,
    var: pd.DataFrame,
    selected: NDArray[np.intp],
    *,
    dtype: np.dtype[np.integer],
) -> csr_array:
    """Verify the secondary archive against the primary axes and dtype before column projection."""
    with _open_matrix(artifact) as root:
        obs_source = _frame_source(root, artifact, "obs", ("barcode",))
        var_source = _frame_source(root, artifact, "var", ("feature_id",))
        for source, expected in ((obs_source, obs.index), (var_source, var.index)):
            if not _index(source).equals(expected):
                raise matrix_error(
                    artifact, found=f"CSC {source.identifier} axis differs from CSR", expected="identical IDs and order"
                )

        source = read_matrix_source(root, artifact, (len(obs), len(var)), axis="feature")
        if source.dtype != dtype:
            raise matrix_error(
                artifact, found=f"CSC count dtype {source.dtype}", expected=f"the CSR count dtype {dtype}"
            )
        return read_expression(source, selected)


def _analysis_descriptors(root: zarr.Group, artifact: ArtifactFile) -> dict[str, str]:
    """Serialize supported analysis descriptors as portable JSON strings."""
    descriptors: dict[str, str] = {}
    for key in ("clusterings", "cell_annotations"):
        value = root.attrs.get(key)
        if value is None:
            continue
        if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
            raise matrix_error(artifact, found=f"invalid {key} metadata", expected="a list of descriptor objects")
        try:
            descriptors[key] = json.dumps(value, ensure_ascii=False, allow_nan=False)
        except ValueError as error:
            raise matrix_error(
                artifact, found=f"nonfinite {key} metadata", expected="finite JSON descriptors"
            ) from error
    return descriptors


def _select_rows(obs: pd.DataFrame, selected_cells: pd.Index | None) -> NDArray[np.intp] | None:
    """Resolve requested cells to native row order and report unknown IDs."""
    if selected_cells is None:
        return None
    positions = pd.Index(obs["cell_id"]).get_indexer(selected_cells)
    if (positions < 0).any():
        missing = selected_cells[positions < 0][:5].tolist()
        message = f"Atera cell IDs absent from the count matrix: {missing!r}."
        raise ValueError(message)
    return np.sort(positions)


def read_table(
    csr: ArtifactFile,
    csc: ArtifactFile | None,
    *,
    feature_types: tuple[str, ...] | Literal["all"] | None,
    feature_ids: tuple[str, ...] | None,
    selected_cells: pd.Index | None = None,
) -> AnnData:
    """Return an owned Atera table with count projection and authoritative annotations."""
    with _open_matrix(csr) as root:
        obs, obs_colors = _frame(_frame_source(root, csr, "obs", TABLE_OBS_REQUIRED))
        var, var_colors = _frame(_frame_source(root, csr, "var", TABLE_VAR_REQUIRED))

        _validate_cells(obs, csr)
        _strings(pd.Index(var["feature_name"]), csr, "feature_name", unique=False)
        _strings(pd.Index(var["feature_type"]), csr, "feature_type", unique=False)
        if colliding_element_names((*obs_colors, *var_colors)):
            raise matrix_error(csr, found="conflicting obs and var color keys", expected="unique table color keys")

        selected = _select_features(var, feature_types=feature_types, feature_ids=feature_ids)
        rows = _select_rows(obs, selected_cells)

        source = read_matrix_source(root, csr, (len(obs), len(var)), axis="cell")
        obsm = _embeddings(root, csr, "obsm", len(obs), rows)
        varm = _embeddings(root, csr, "varm", len(var), selected)
        descriptors = _analysis_descriptors(root, csr)

        # A feature-only query can use the secondary index without reading CSR values.
        x = (
            _read_csc(csc, obs, var, selected, dtype=source.dtype)
            if csc is not None and rows is None and len(selected) < len(var)
            else read_expression(source, selected, rows=rows)
        )

    if rows is not None:
        obs = obs.iloc[rows]
    coords = _centroids(obs, csr)

    result = AnnData(X=x, obs=obs, var=var.iloc[selected], uns={**obs_colors, **var_colors})
    if descriptors:
        result.uns["atera"] = descriptors
    result.obsm.update(obsm)
    result.varm.update(varm)
    if coords is not None:
        _add_centroids(result, coords)
    return result


def finalize_table(
    table: AnnData,
    *,
    target: Literal["cell_labels", "cell_boundaries"] | None,
    cell_ids: pd.Index | None,
    boundary_ids: pd.Index | None,
    selected_cells: pd.Index | None = None,
) -> AnnData:
    """Filter an owned table against its final target and validate linkage once."""
    if target is None:
        _prepare_table_frames(table)
        return table

    table_ids = pd.Index(table.obs["cell_id"])
    expected_cells = "the same unique cells-store and matrix cell IDs"
    # read_cells owns validation of individual IDs. This boundary joins the
    # independently validated populations without changing matrix row order.
    if cell_ids is None or (selected_cells is None and len(cell_ids) != len(table_ids)):
        raise ReaderFormatError(context=_CONTEXT, found="different cell_id populations", expected=expected_cells)
    positions = cell_ids.get_indexer(table_ids)
    if (positions < 0).any():
        raise ReaderFormatError(context=_CONTEXT, found="different cell_id populations", expected=expected_cells)
    if table.n_obs == 0:
        raise ReaderFormatError(context=_CONTEXT, found=f"empty linked {target}", expected="at least one linked cell")

    if target == "cell_labels":
        if len(cell_ids) > np.iinfo(np.uint32).max:
            raise ReaderFormatError(
                context=_CONTEXT, found="too many cell labels", expected="one positive uint32 ordinal per cell"
            )
        table.obs["label_id"] = (positions + 1).astype(np.uint32)
        expected = (
            pd.RangeIndex(1, len(cell_ids) + 1)
            if selected_cells is None
            else pd.Index(cell_ids.get_indexer(selected_cells) + 1)
        )
        instance = "label_id"
    else:
        if boundary_ids is None or boundary_ids.empty:
            raise ReaderFormatError(
                context=_CONTEXT,
                found="empty cell_boundaries target",
                expected="a nonempty set of retained cell IDs",
            )
        expected = boundary_ids if selected_cells is None else boundary_ids[boundary_ids.isin(selected_cells)]
        retained = table_ids.isin(expected)
        if not retained.all():
            table = table[retained].copy()
        if not table.n_obs:
            raise ReaderFormatError(
                context=_CONTEXT, found="empty selected cell_boundaries target", expected="at least one linked cell"
            )
        instance = "cell_id"

    table.obs["region"] = pd.Categorical.from_codes(
        np.zeros(table.n_obs, dtype=np.int8), categories=pd.Index([str(target)])
    )
    _prepare_table_frames(table)
    return parse_linked_table(
        table, TableLinkage((target,), "region", instance), context=_CONTEXT, expected_instance_ids={target: expected}
    )


def _prepare_table_frames(table: AnnData) -> None:
    """Prepare the owned observation and feature annotations for AnnData serialization."""
    # The table is freshly created by read_table from Pandas dataframes.
    prepare_anndata_dataframe(cast("pd.DataFrame", table.obs), context=_CONTEXT)
    prepare_anndata_dataframe(cast("pd.DataFrame", table.var), context=_CONTEXT)
