"""Read native AnnData annotations and link the finished Atera expression table.

In ``cell_feature_matrix.zarr.zip``, ``obs/barcode`` indexes observations,
``obs/cell_id`` stores packed signed IDs and ``var/feature_id`` indexes
features. ``var/feature_name`` is a display annotation and may repeat.
Embeddings and category colours come from the primary archive. The optional
CSC supplies counts after the count reader verifies both ordered axes. A cell
selection resolves packed IDs to primary row positions and reads the
corresponding CSR spans. The selected embeddings use these same positions.
Selected clustering and annotation descriptors are stored as JSON strings in
``uns["atera"]``.

When present, ``obs/centroid_column`` and ``obs/centroid_row`` give X and Y in
global micrometres for ``obsm["spatial"]``. Linkage aligns ``obs/cell_id`` to
the independent segmentation population. A projected mask table uses the
original one-based cell ordinals. The shape target uses packed IDs and models
only cells with retained outlines, including after zero-vertex omissions.

Intersect boundary targets with the requested rows before gathering
annotations, embeddings and sparse expression. Construct one AnnData and
validate its linkage against the independent target index.

References
----------
- `10x Genomics, Cell-feature matrix Zarr output
  <https://www.10xgenomics.com/support/jp/software/atera-onboard-analysis/latest/analysis/output-zarr-cfmatrix>`_
- `10x Genomics, Cell segmentation Zarr output
  <https://www.10xgenomics.com/support/jp/software/atera-onboard-analysis/latest/analysis/output-zarr-cell>`_
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from anndata import AnnData

from spatialdata_io._positions import FixedFrame, set_position_metadata
from spatialdata_io.readers._utils.errors import ReaderFormatError, add_source_note, reading
from spatialdata_io.readers._utils.names import colliding_element_names, contains_element_name, sanitize_column_names
from spatialdata_io.readers._utils.table.annotations import constant_categorical, prepare_anndata_dataframe
from spatialdata_io.readers._utils.table.linkage import parse_linked_table
from spatialdata_io.readers._utils.table.membership import TableLinkage
from spatialdata_io.readers.atera._archive import array, group_at, reading_arrays
from spatialdata_io.readers.atera._counts import project_counts, read_column
from spatialdata_io.readers.atera._metadata import analysis_descriptors
from spatialdata_io.readers.atera._schemas import (
    ARRAY_ENCODING,
    MAPPING_ENCODING,
    TABLE_CENTROIDS,
    TABLE_OBS_REQUIRED,
    TABLE_OBS_RESERVED,
    TABLE_VAR_REQUIRED,
    anndata_encoding,
)

if TYPE_CHECKING:
    import zarr
    from numpy.typing import NDArray

    from spatialdata_io.readers._utils.metadata.json import JsonValue
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.atera._cells import Cells
    from spatialdata_io.readers.atera._counts import Axis, Counts

_EMBEDDING_DIMENSIONS = 2


def match_cells(counts: Counts, cell_ids: pd.Index, path: ArtifactFile) -> NDArray[np.intp]:
    """Match all matrix cells to zero-based archive positions before any row or geometry filtering."""
    positions = cell_ids.get_indexer(counts.cells)
    if len(positions) != len(cell_ids) or (positions < 0).any():
        missing = counts.cells[positions < 0][:5].tolist()
        extra = cell_ids.difference(counts.cells, sort=False)[:5].tolist()
        message = (
            f"Expected same complete cell_id population as {path}. "
            f"Found missing in segmentation {missing!r}, extra {extra!r}."
        )
        failure = ReaderFormatError(message)
        add_source_note(failure, counts.context, counts.source.csr)
        raise failure
    return positions


def _frame(axis: Axis, selected: NDArray[np.intp] | None) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Gather final rows and preserve all native categories, including unused ones."""
    source = axis.source
    full = axis.required
    chosen = full if selected is None else full.iloc[selected]
    if source.identifier == "barcode":
        conflicts = [name for name in TABLE_OBS_RESERVED if contains_element_name(source.columns, name)]
        if conflicts:
            message = f"Expected no reader-owned linkage columns. Found reserved obs columns {conflicts!r}."
            raise ReaderFormatError(message)

    reserved = (*TABLE_OBS_REQUIRED, *TABLE_CENTROIDS) if source.identifier == "barcode" else TABLE_VAR_REQUIRED
    names = sanitize_column_names(source.columns, source=f"atera: {source.group.path} annotations", reserved=reserved)
    columns = {}
    colors: dict[str, list[str]] = {}
    for original, name in zip(source.columns, names, strict=True):
        values = (
            chosen[original].array
            if original in full
            else read_column(source, original, size=len(full), selected=selected)
        )
        columns[name] = values
        if isinstance(values, pd.Categorical):
            palette = _palette(group_at(source.group, original), len(values.categories))
            if palette is not None:
                colors[f"{name}_colors"] = palette

    return pd.DataFrame(columns, index=chosen.index), colors


def _palette(group: zarr.Group, size: int) -> list[str] | None:
    """Decode one packed RGBA value for every category, including unused ones."""
    if "color" not in group:
        return None
    color = array(group, "color")
    if (
        anndata_encoding(color) != ARRAY_ENCODING
        or color.dtype.newbyteorder("=") not in {np.dtype(np.int32), np.dtype(np.uint32)}
        or color.shape != (size,)
    ):
        message = f"Expected one packed 32-bit RGBA value per category. Found invalid color array for {group.path}."
        raise ReaderFormatError(message)
    return [f"#{value:08x}" for value in np.asarray(color[:], dtype=np.uint32)]


def _embeddings(
    root: zarr.Group, name: str, axis_size: int, selected: NDArray[np.intp] | None = None
) -> dict[str, NDArray[np.generic]]:
    """Read optional numeric embedding matrices, projecting to the selected axis positions."""
    if name not in root:
        return {}
    group = group_at(root, name)
    encoding = anndata_encoding(group)
    if encoding != MAPPING_ENCODING:
        message = f"Expected AnnData encoding {MAPPING_ENCODING!r}. Found {name} encoding {encoding!r}."
        raise ReaderFormatError(message)
    keys = sorted(group.keys())
    if name == "obsm" and contains_element_name(keys, "spatial"):
        message = "Expected no reader-owned centroid slot. Found reserved obsm key spatial."
        raise ReaderFormatError(message)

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
            message = f"Expected a numeric 2D array with {axis_size} rows. Found invalid embedding {node.path}."
            raise ReaderFormatError(message)
        result[output] = np.asarray(node[:] if selected is None else node.oindex[selected, :])
    return result


def _centroids(obs: pd.DataFrame) -> NDArray[np.float64] | None:
    """Read optional native centroids, requiring both columns and finite XY values."""
    if not any(name in obs for name in TABLE_CENTROIDS):
        return None
    if not all(name in obs and obs[name].dtype.kind in "iuf" for name in TABLE_CENTROIDS):
        message = f"Expected numeric columns {TABLE_CENTROIDS!r}. Found invalid obs centroids."
        raise ReaderFormatError(message)

    coords = obs[list(TABLE_CENTROIDS)].to_numpy(dtype=np.float64)
    if not np.isfinite(coords).all():
        message = "Expected finite physical XY coordinates. Found nonfinite obs centroids."
        raise ReaderFormatError(message)
    return coords


def _add_centroids(table: AnnData, coords: NDArray[np.float64]) -> None:
    """Attach physical XY coordinates and their units to the owned table."""
    description: FixedFrame = {
        "axes": ["x", "y"],
        "units": "micrometer",
        "frame": "global",
        "position": "vendor cell centroid",
        "calibration": {"global": "Atera cell_feature_matrix obs/centroid_column and obs/centroid_row in micrometres"},
    }
    table.obsm["spatial"] = coords
    set_position_metadata(table, {"spatial": description})


def _table_rows(counts: Counts, cells: Cells) -> tuple[NDArray[np.intp] | None, pd.Index | None]:
    """Resolve the final matrix rows and independent target membership.

    Check every requested ID before intersecting with surviving shapes.
    Sort the retained positions once to restore barcode order. Mask
    membership always uses the original segmentation ordinals.
    """
    query = counts.source.query
    requested = pd.Index(query.cell_ids, dtype="int64") if query.cell_ids is not None else cells.selected_ids
    expected = cells.shapes[query.target].index if query.target == "cell_boundaries" else None
    if requested is None:
        rows = counts.cells.get_indexer(expected) if expected is not None else None
    else:
        rows = counts.cells.get_indexer(requested)
        if (rows < 0).any():
            missing = requested[rows < 0][:5].tolist()
            message = f"Atera cell IDs absent from the count matrix: {missing!r}."
            raise ValueError(message)

        if expected is not None:
            # Both indexers still follow request order. Keep the same entries
            # from the independent shape index and the matrix row positions.
            owners = expected.get_indexer(requested)
            retained = owners >= 0
            expected = expected.take(owners[retained])
            rows = rows[retained]

    if query.target == "cell_labels":
        if cells.cell_ids is None:
            msg = "Linked Atera table requires the segmentation cell index."
            raise RuntimeError(msg)
        expected = (
            pd.RangeIndex(1, len(cells.cell_ids) + 1)
            if requested is None
            else pd.Index(cells.cell_ids.get_indexer(requested) + 1)
        )

    if expected is not None and expected.empty:
        message = f"Expected at least one linked cell. Found empty linked {query.target}."
        failure = ReaderFormatError(message)
        add_source_note(failure, counts.context, counts.source.csr)
        raise failure
    if rows is not None:
        rows = None if len(rows) == len(counts.cells) else np.sort(rows)
    return rows, expected


def read_table(counts: Counts, cells: Cells) -> tuple[AnnData, dict[str, JsonValue]]:
    """Return the projected table in matrix order and the declarations for its matrix sources.

    Apply the same row and feature selections to counts, annotations
    and embeddings. Cell boundaries use packed cell IDs as instance keys.
    Mask labels use one-based positions in the full segmentation archive.
    """
    target = counts.source.query.target
    rows, expected = _table_rows(counts, cells)
    root, csr = counts.root, counts.source.csr
    with reading_arrays(counts.context, csr):
        obs, obs_colors = _frame(counts.obs, rows)
        var, var_colors = _frame(counts.var, counts.columns)
        if colliding_element_names((*obs_colors, *var_colors)):
            message = "Expected unique table color keys. Found conflicting obs and var color keys."
            raise ReaderFormatError(message)

        coords = _centroids(obs)
        obsm = _embeddings(root, "obsm", len(counts.cells), rows)
        varm = _embeddings(root, "varm", counts.csr.shape[1], counts.columns)
        descriptors = analysis_descriptors(root)

        instance = "cell_id"
        if target == "cell_labels":
            if cells.positions is None:
                msg = "Label linkage requires reconciled cell populations."
                raise RuntimeError(msg)
            positions = cells.positions if rows is None else cells.positions[rows]
            obs["label_id"] = (positions + 1).astype(np.uint32)
            instance = "label_id"
        if target is not None:
            obs["region"] = constant_categorical(target, len(obs))

        prepare_anndata_dataframe(obs)
        prepare_anndata_dataframe(var)

    expression, csc_version = project_counts(counts, rows)
    with reading(counts.context, csr):
        table = AnnData(X=expression, obs=obs, var=var, uns={**obs_colors, **var_colors})
        table.obsm.update(obsm)
        table.varm.update(varm)
        if descriptors:
            table.uns["atera"] = descriptors
        if coords is not None:
            _add_centroids(table, coords)

        if target is not None and expected is not None:
            table = parse_linked_table(
                table,
                TableLinkage((target,), "region", instance),
                expected_instance_ids={target: expected},
            )
    sources: dict[str, JsonValue] = {"count_matrix": {"format_version": counts.version}}
    if csc_version is not None:
        sources["csc_count_matrix"] = {"format_version": csc_version}
    return table, sources
