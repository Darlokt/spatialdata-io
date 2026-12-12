"""Reconcile CosMx metadata with matrix identities and finalize table annotations.

Positive matrix keys ``(fov, cell_ID)`` must match the metadata population.
The table follows metadata order and receives a region only when masks
are selected. It retains the reported cell centres independently of the
translations used for overlay. Coordinates::

    obsm["spatial_pixels"]          local cell centres, pixels, frame per FOV
    obsm["spatial_global_pixels"]   global cell centres, pixels, frame global_pixels
    obsm["spatial"]                 global cell centres, micrometres, frame global
                                    (only with pixel_size_um)

References
----------
https://www.brukerspatialbiology.com/wp-content/uploads/2023/09/SMI-ReadMe-BETA_humanBrainRelease.html
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import anndata as ad
import numpy as np
import pandas as pd
import pyarrow.csv as pacsv

from spatialdata_io._positions import POSITIONS_KEY, PositionsMetadata
from spatialdata_io.readers._utils.csv.header import csv_errors
from spatialdata_io.readers._utils.csv.streams import open_csv_stream
from spatialdata_io.readers._utils.errors import ReaderErrorContext
from spatialdata_io.readers._utils.table.annotations import prepare_anndata_dataframe
from spatialdata_io.readers._utils.table.linkage import parse_linked_table
from spatialdata_io.readers._utils.table.membership import TableLinkage
from spatialdata_io.readers.cosmx._schemas import (
    CELL,
    CELL_ID,
    CENTERS,
    FOV,
    FRAME_KEY,
    METADATA,
    REGION_KEY,
    normalize_cell_metadata,
    placement_values,
    schema_error,
)
from spatialdata_io.readers.cosmx._transforms import (
    GLOBAL,
    GLOBAL_PIXELS,
    AxisSamples,
    fov_frame,
    group_fov_rows,
)

if TYPE_CHECKING:
    import numpy.typing as npt
    from scipy import sparse

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.cosmx._counts import Counts
    from spatialdata_io.readers.cosmx._layout import ProjectedCsv

_TABLE_CONTEXT = ReaderErrorContext("cosmx", "cell table")


@dataclass(frozen=True, slots=True)
class CellMetadata:
    """Own typed cell annotations, exact keys, and coordinates with their rounding bounds.

    The row codes index FOVs in numeric order. Each group in ``fov_rows``
    contains original metadata positions, so grouping for registration
    never changes table order. Axis samples share the local and global
    coordinate arrays.
    """

    path: ArtifactFile
    obs: pd.DataFrame
    codes: npt.NDArray[np.intp]
    keys: pd.MultiIndex
    fov_rows: dict[int, npt.NDArray[np.intp]]
    local: npt.NDArray[np.float64]
    global_: npt.NDArray[np.float64]
    samples: tuple[AxisSamples, AxisSamples]


def read_metadata(source: ProjectedCsv) -> CellMetadata:
    """Read typed annotations and exact keys, retaining printed coordinate uncertainty."""
    path = source.path
    context = ReaderErrorContext("cosmx", METADATA)
    types = source.types
    with (
        open_csv_stream(path, context=context, compressed=source.compressed) as stream,
        csv_errors(context=context, path=path),
    ):
        records = pacsv.read_csv(
            stream,
            parse_options=pacsv.ParseOptions(newlines_in_values=True),
            convert_options=pacsv.ConvertOptions(
                column_types=types, include_columns=types.names, null_values=["", "NA"], strings_can_be_null=False
            ),
        )

    obs, keys = normalize_cell_metadata(records, path)

    if not len(keys):
        raise schema_error(path, METADATA, found="empty metadata", expected="at least one positive cell")

    local = np.empty((records.num_rows, 2), dtype=np.float64)
    global_ = np.empty_like(local)

    def axis_samples(axis: int, local_name: str, global_name: str) -> AxisSamples:
        """Pair local and global centres with the error bounds from their printed precision."""
        local[:, axis], local_half = placement_values(records[local_name], path, METADATA, local_name)
        global_[:, axis], global_half = placement_values(records[global_name], path, METADATA, global_name)
        return AxisSamples(local[:, axis], global_[:, axis], local_half, global_half)

    samples = (axis_samples(0, CENTERS[0], CENTERS[2]), axis_samples(1, CENTERS[1], CENTERS[3]))
    codes, groups = group_fov_rows(pd.Index(obs[FOV].array))
    return CellMetadata(path, obs, codes, keys, groups, local, global_, samples)


def _positions(
    metadata: CellMetadata, pixel_size_um: float | None
) -> tuple[dict[str, npt.NDArray[np.float64]], PositionsMetadata]:
    """Return the observation coordinates and their declaration, scaling global pixels when calibrated."""
    arrays = {"spatial_pixels": metadata.local, "spatial_global_pixels": metadata.global_}
    descriptions: PositionsMetadata = {
        "schema_version": 1,
        "coordinates": {
            "spatial_pixels": {"axes": ["x", "y"], "units": "pixel", "position": "cell center", "frame_key": FRAME_KEY},
            "spatial_global_pixels": {
                "axes": ["x", "y"],
                "units": "pixel",
                "position": "cell center",
                "frame": GLOBAL_PIXELS,
            },
        },
    }
    if pixel_size_um is None:
        return arrays, descriptions

    with np.errstate(over="ignore"):
        physical = metadata.global_ * pixel_size_um
    if not np.isfinite(physical).all():
        msg = "pixel_size_um produces nonfinite physical cell coordinates."
        raise ValueError(msg)
    arrays["spatial"] = physical
    descriptions["coordinates"]["spatial"] = {
        "axes": ["x", "y"],
        "units": "micrometer",
        "position": "cell center",
        "frame": GLOBAL,
        "calibration": {
            GLOBAL: f"Caller-declared {pixel_size_um} micrometres per validated global pixel; no stage registration."
        },
    }
    return arrays, descriptions


def align_counts(counts: Counts, metadata: CellMetadata) -> sparse.csr_array | None:
    """Match the full cell populations and place any expression rows in metadata order.

    A transcript-only selection still requires exact agreement of the two
    key sets. It returns ``None`` after that check. A matrix already in
    metadata order can be returned unchanged.
    """
    order = counts.keys.get_indexer(metadata.keys)
    if len(counts.keys) != len(order) or (order < 0).any():
        missing = metadata.keys[order < 0][:3].tolist()
        seen = np.zeros(len(counts.keys), dtype=bool)
        seen[order[order >= 0]] = True
        extra = counts.keys[np.logical_not(seen)][:3].tolist()
        raise schema_error(
            metadata.path,
            METADATA,
            found=f"count matrix {counts.path} missing {missing}, unexpected {extra}",
            expected="identical positive count and metadata populations",
        )

    if counts.expression is None or np.array_equal(order, np.arange(len(order))):
        return counts.expression
    return counts.expression[order]


def build_table(
    expression: sparse.csr_array,
    metadata: CellMetadata,
    features: tuple[str, ...],
    *,
    regions: tuple[str, ...],
    pixel_size_um: float | None = None,
) -> ad.AnnData:
    """Add frame and position metadata, linking cell IDs to their FOV masks when present."""
    arrays, descriptions = _positions(metadata, pixel_size_um)

    obs = metadata.obs
    obs.index = pd.Index(obs[CELL].array if CELL in obs else pd.RangeIndex(len(obs)).astype(str), name=None)
    if regions:
        obs.insert(
            0, REGION_KEY, pd.Series(pd.Categorical.from_codes(metadata.codes, pd.Index(regions)), index=obs.index)
        )
    obs[FRAME_KEY] = pd.Categorical.from_codes(metadata.codes, pd.Index([fov_frame(fov) for fov in metadata.fov_rows]))

    var = pd.DataFrame(index=pd.Index(features))
    table = ad.AnnData(
        X=expression,
        obs=prepare_anndata_dataframe(obs, context=_TABLE_CONTEXT, allow_float_nulls=True),
        var=prepare_anndata_dataframe(var, context=_TABLE_CONTEXT),
    )

    for key, array in arrays.items():
        table.obsm[key] = array
    table.uns[POSITIONS_KEY] = descriptions
    if regions:
        return parse_linked_table(table, TableLinkage(regions, REGION_KEY, CELL_ID), context=_TABLE_CONTEXT)
    return table
