"""Build and link sparse count tables and independent clustering results.

A GEF supplies the ordered feature annotations, counts and optional exon layer.
After contour filtering, the retained raw cells determine the common precision
of both sparse arrays. Native H5ADs keep their own rows and annotations.

For both sources, :func:`finalize_positions` moves the source positions to
``obsm["spatial_grid"]`` and stores float64 XY micrometres in ``obsm["spatial"]``.
The position declaration in ``uns["spatialdata_io_positions"]`` describes both
frames. :func:`link_table` sets the categorical target region and the matching
instance IDs after all row selection is complete.

References
----------
- `SAW 8.2 count outputs
  <https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/analysis/outputs/count-outputs>`_
- `STOmics gene expression format
  <https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/advanced/expression-matrix-format>`_
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import anndata as ad
import pandas as pd
import pyarrow as pa

from spatialdata_io._positions import POSITIONS_KEY, set_position_metadata
from spatialdata_io.readers._utils.errors import ReaderFormatError, reading
from spatialdata_io.readers._utils.table.annotations import constant_categorical, prepare_anndata_dataframe
from spatialdata_io.readers._utils.table.counts import finalize_count_arrays
from spatialdata_io.readers._utils.table.h5ad import validate_storage_key
from spatialdata_io.readers._utils.table.linkage import parse_linked_table
from spatialdata_io.readers._utils.table.membership import TableLinkage
from spatialdata_io.readers._utils.table.owned import normalize_owned_anndata
from spatialdata_io.readers.stereoseq._schemas import ANALYSIS_CONTEXT, EXPRESSION_LAYERS, decode_strings
from spatialdata_io.readers.stereoseq._transforms import physical_positions

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt
    from scipy.sparse import csr_array

    from spatialdata_io._positions import FixedFrame
    from spatialdata_io.readers._utils.table.h5ad import CategoricalPalettes
    from spatialdata_io.readers._utils.table.owned import SparseDuplicateSummary
    from spatialdata_io.readers.stereoseq._analysis import AnalysisResult
    from spatialdata_io.readers.stereoseq._layout import Population
    from spatialdata_io.readers.stereoseq._metadata import Grid
    from spatialdata_io.readers.stereoseq._schemas import FeatureSchema


def arrow_column(values: npt.NDArray[np.generic]) -> pd.api.extensions.ExtensionArray:
    """Create explicit Arrow-backed storage for owned primitive annotations."""
    # HDF5 may expose non-native endianness; Arrow requires native buffers.
    native = values.astype(values.dtype.newbyteorder("="), copy=False)
    return pd.arrays.ArrowExtensionArray(pa.array(native, type=pa.from_numpy_dtype(native.dtype)))


def feature_annotations(records: npt.NDArray[np.void], schema: FeatureSchema) -> pd.DataFrame:
    """Normalize feature identity while preserving source order and metadata."""
    identities = decode_strings(records[schema.identity], "feature identities")
    if any(not value for value in identities) or len(set(identities)) != len(identities):
        message = f"feature identities. Expected nonempty unique source identities. Found {identities[:5]!r}."
        raise ReaderFormatError(message)

    frame = pd.DataFrame(index=pd.Index(identities))
    frame[schema.identity] = pd.array(identities, dtype="string[pyarrow]")
    if schema.name is not None:
        frame[schema.name] = pd.array(decode_strings(records[schema.name], "geneName"), dtype="string[pyarrow]")
    for name in schema.columns:
        frame[name] = arrow_column(records[name])
    return frame


def finalize_counts(counts: csr_array, exons: csr_array | None) -> tuple[csr_array, csr_array | None]:
    """Choose one exact floating dtype for the GEF counts and their optional exon layer."""
    if exons is None:
        return finalize_count_arrays((counts,))[0], None
    counts, exons = finalize_count_arrays((counts, exons))
    return counts, exons


def count_table(
    obs: pd.DataFrame, var: pd.DataFrame, counts: csr_array, exons: csr_array | None, grid: Grid
) -> ad.AnnData:
    """Own canonical expression buffers and record source calibration once."""
    table = ad.AnnData(counts, obs=obs, var=var)
    if exons is not None:
        table.layers["exon"] = exons
    table.uns["stereoseq"] = {"origin": list(grid.origin), "resolution": grid.resolution}
    return table


def select_cells(table: ad.AnnData, retained: pd.Index) -> ad.AnnData:
    """Keep the rows of cells whose contours survived the geometry policy.

    Counts are re-finalized because dropping rows can make float32 exact again.
    """
    selected = retained.astype(str)
    if table.obs_names.equals(selected):
        return table
    keep = table.obs_names.isin(selected)
    if not table.obs_names[keep].equals(selected):
        message = "Expected selected targets in source order. Found inconsistent retained cells."
        raise ReaderFormatError(message)
    table = table[keep].copy()
    # GEF tables own canonical CSR arrays in both expression slots.
    counts, exons = finalize_counts(cast("csr_array", table.X), cast("csr_array | None", table.layers.get("exon")))
    table.X = counts
    if exons is not None:
        table.layers["exon"] = exons
    return table


def finalize_positions(
    table: ad.AnnData,
    pitch_nm: int,
    population: Population,
    *,
    calibration: str,
) -> None:
    """Preserve the native XY array and describe both grid and physical coordinates."""
    if "spatial_grid" in table.obsm or POSITIONS_KEY in table.uns:
        message = (
            "Expected available destinations for native coordinates and physical declarations. "
            "Found reserved obsm['spatial_grid'] or uns['spatialdata_io_positions']."
        )
        raise ReaderFormatError(message)

    # Producers validated exact 32-bit grid values and a pitch of at most 64
    # bits, so the float64 product is always finite.
    native = cast("npt.NDArray[np.integer | np.floating]", table.obsm["spatial"])
    physical = physical_positions(native, pitch_nm)

    position = "source_bin_reference_position" if isinstance(population, int) else "vendor_cell_center"
    physical_description: FixedFrame = {
        "axes": ["x", "y"],
        "units": "micrometer",
        "frame": "global",
        "position": position,
        "calibration": {"global": calibration},
    }
    native_description: FixedFrame = {
        "axes": ["x", "y"],
        "units": "grid",
        "frame": "source_grid",
        "position": position,
    }
    table.obsm["spatial_grid"] = table.obsm["spatial"]
    table.obsm["spatial"] = physical
    set_position_metadata(table, {"spatial": physical_description, "spatial_grid": native_description})


def link_table(
    table: ad.AnnData,
    target: str,
    index: pd.Index,
    *,
    palettes: CategoricalPalettes | None = None,
) -> ad.AnnData:
    """Add the linkage columns once, then validate exact target membership."""
    obs = cast("pd.DataFrame", table.obs)
    instances = pd.Series(index.to_numpy(), index=obs.index)

    # Imported analysis may already contain linkage columns. Preserve matching
    # values, but never replace a conflicting annotation with an invented link.
    for column, expected in (("region", target), ("instance_id", instances)):
        if column in obs and not obs[column].eq(expected).fillna(value=False).all():
            message = f"Expected absent or matching linkage metadata. Found conflicting reserved column {column!r}."
            raise ReaderFormatError(message)

    obs["region"] = constant_categorical(target, len(obs))
    obs["instance_id"] = instances
    if palettes is not None:
        palettes.validate(table)

    # Convert owned annotations only after their final mutation, immediately
    # before the shared AnnData/SpatialData compatibility and linkage boundary.
    var = cast("pd.DataFrame", table.var)
    for slot, frame in (("obs", obs), ("var", var)):
        prepare_anndata_dataframe(frame)
        validate_storage_key(frame, slot=slot)
    return parse_linked_table(
        table,
        TableLinkage((target,), "region", "instance_id"),
        expected_instance_ids={target: index},
    )


def analysis_table(
    analysis: AnalysisResult, target: str, *, duplicate_sums: list[SparseDuplicateSummary]
) -> ad.AnnData:
    """Calibrate and link an analysis, normalizing X and its recognized expression layers.

    The point index and row order belong to this H5AD even when a GEF
    supplies the pitch. Preserve other layers and report duplicate sums
    to the caller for one warning per analysis file.
    """
    with reading(ANALYSIS_CONTEXT, analysis.source.file):
        origin = f"Matching raw GEF {analysis.population} resolution" if analysis.matched_gef else "H5AD uns/resolution"
        finalize_positions(
            analysis.table,
            analysis.pitch_nm,
            analysis.population,
            calibration=f"{origin} = {analysis.pitch_nm} nm per grid unit",
        )

        normalize_owned_anndata(
            analysis.table,
            expression_layers=tuple(name for name in EXPRESSION_LAYERS if name in analysis.table.layers),
            duplicate_sums=duplicate_sums,
        )

        return link_table(
            analysis.table,
            target,
            analysis.table.obs_names,
            palettes=analysis.palettes,
        )
