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

from spatialdata_io._positions import POSITIONS_KEY
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.names import colliding_element_names, contains_element_name, sanitize_column_names
from spatialdata_io.readers._utils.table.annotations import prepare_anndata_dataframe
from spatialdata_io.readers._utils.table.linkage import parse_linked_table
from spatialdata_io.readers._utils.table.membership import TableLinkage
from spatialdata_io.readers.atera._archive import array, group_at, matrix_error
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

    from spatialdata_io._positions import PositionsMetadata
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.atera._cells import Cells
    from spatialdata_io.readers.atera._counts import Axis, Counts
    from spatialdata_io.readers.atera._schemas import FrameSource

_EMBEDDING_DIMENSIONS = 2


def match_cells(counts: Counts, cell_ids: pd.Index, path: ArtifactFile) -> NDArray[np.intp]:
    """Match all matrix cells to zero-based archive positions before any row or geometry filtering."""
    positions = cell_ids.get_indexer(counts.cells)
    if len(positions) != len(cell_ids) or (positions < 0).any():
        missing = counts.cells[positions < 0][:5].tolist()
        extra = cell_ids.difference(counts.cells, sort=False)[:5].tolist()
        raise ReaderFormatError(
            context=counts.context,
            path=counts.csr.artifact,
            expected=f"same complete cell_id population as {path}",
            found=f"missing in segmentation {missing!r}, extra {extra!r}",
        )
    return positions


def _frame(axis: Axis, selected: NDArray[np.intp] | None) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Gather final rows and preserve all native categories, including unused ones."""
    source = axis.source
    full = axis.required
    chosen = full if selected is None else full.iloc[selected]
    data = {
        name: chosen[name].array if name in full else read_column(source, name, size=len(full), selected=selected)
        for name in source.columns
    }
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
    return pd.DataFrame(columns, index=chosen.index), colors


def _colors(
    source: FrameSource,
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
            if (
                anndata_encoding(color) != ARRAY_ENCODING
                or color.dtype.newbyteorder("=") not in {np.dtype(np.int32), np.dtype(np.uint32)}
                or color.shape != (len(values.categories),)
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
        result[output] = np.asarray(node[:] if selected is None else node.oindex[selected, :])
    return result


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
                "calibration": {
                    "global": "Atera cell_feature_matrix obs/centroid_column and obs/centroid_row in micrometres"
                },
            }
        },
    }
    table.obsm["spatial"] = coords
    table.uns[POSITIONS_KEY] = positions


def _select_rows(ids: pd.Index, selected_cells: pd.Index | None) -> NDArray[np.intp] | None:
    """Resolve requested cells to native row order and report unknown IDs."""
    if selected_cells is None:
        return None
    positions = ids.get_indexer(selected_cells)
    if (positions < 0).any():
        missing = selected_cells[positions < 0][:5].tolist()
        message = f"Atera cell IDs absent from the count matrix: {missing!r}."
        raise ValueError(message)
    return None if len(positions) == len(ids) else np.sort(positions)


def _table_rows(counts: Counts, cells: Cells | None) -> tuple[NDArray[np.intp] | None, pd.Index | None]:
    """Return matrix row positions and independent expected target IDs.

    Boundary links intersect the requested cells with surviving shapes.
    Label links keep the original mask ordinals, even if a projection
    skips cells or the matrix order differs from segmentation order.
    """
    target = counts.query.target
    if counts.query.cell_ids is not None:
        requested = pd.Index(counts.query.cell_ids, dtype="int64")
    else:
        requested = cells.selected_ids if cells is not None else None

    # Check every requested ID before intersecting with surviving boundaries.
    rows = _select_rows(counts.cells, requested)
    if target is None:
        return rows, None
    if cells is None or cells.cell_ids is None or cells.positions is None:
        msg = "Linked Atera table requires reconciled cell populations."
        raise RuntimeError(msg)

    if target == "cell_boundaries":
        index = cells.shapes[target].index
        expected = index if requested is None else index[index.isin(requested)]
        rows = _select_rows(counts.cells, expected)
    elif requested is None:
        expected = pd.RangeIndex(1, len(cells.cell_ids) + 1)
    else:
        expected = pd.Index(cells.cell_ids.get_indexer(requested) + 1)

    if expected.empty:
        raise ReaderFormatError(
            context=counts.context,
            path=counts.csr.artifact,
            found=f"empty linked {target}",
            expected="at least one linked cell",
        )
    return rows, expected


def read_table(counts: Counts, cells: Cells | None) -> AnnData:
    """Build the projected table in matrix order and link it only when a target is selected.

    Apply the same row and feature selections to counts, annotations
    and embeddings. Cell boundaries use packed cell IDs as instance keys.
    Mask labels use one-based positions in the full segmentation archive.
    """
    target = counts.query.target
    rows, expected = _table_rows(counts, cells)
    root, csr = counts.root, counts.csr.artifact
    obs, obs_colors = _frame(counts.obs, rows)
    var, var_colors = _frame(counts.var, counts.columns)
    if colliding_element_names((*obs_colors, *var_colors)):
        raise matrix_error(csr, found="conflicting obs and var color keys", expected="unique table color keys")

    coords = _centroids(obs, csr)
    obsm = _embeddings(root, csr, "obsm", len(counts.cells), rows)
    varm = _embeddings(root, csr, "varm", counts.csr.shape[1], counts.columns)
    descriptors = analysis_descriptors(root, csr, counts.context)

    instance = "cell_id"
    if target is not None:
        if target == "cell_labels" and cells is not None and cells.positions is not None:
            positions = cells.positions if rows is None else cells.positions[rows]
            obs["label_id"] = (positions + 1).astype(np.uint32)
            instance = "label_id"
        obs["region"] = pd.Categorical.from_codes(np.zeros(len(obs), dtype=np.int8), categories=pd.Index([str(target)]))

    prepare_anndata_dataframe(obs, context=counts.context)
    prepare_anndata_dataframe(var, context=counts.context)
    table = AnnData(X=project_counts(counts, rows), obs=obs, var=var, uns={**obs_colors, **var_colors})
    table.obsm.update(obsm)
    table.varm.update(varm)
    if descriptors:
        table.uns["atera"] = descriptors
    if coords is not None:
        _add_centroids(table, coords)

    if target is None or expected is None:
        return table
    return parse_linked_table(
        table,
        TableLinkage((target,), "region", instance),
        context=counts.context,
        path=csr,
        expected_instance_ids={target: expected},
    )
