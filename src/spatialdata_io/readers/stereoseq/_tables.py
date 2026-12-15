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

from spatialdata_io._positions import POSITIONS_KEY
from spatialdata_io.readers._utils.table.annotations import constant_categorical, prepare_anndata_dataframe
from spatialdata_io.readers._utils.table.counts import finalize_count_arrays
from spatialdata_io.readers._utils.table.linkage import parse_linked_table
from spatialdata_io.readers._utils.table.membership import TableLinkage
from spatialdata_io.readers._utils.table.owned import normalize_owned_anndata
from spatialdata_io.readers.stereoseq._schemas import ANALYSIS_CONTEXT, EXPRESSION_LAYERS, decode_strings, schema_error
from spatialdata_io.readers.stereoseq._transforms import physical_positions

if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np
    import numpy.typing as npt
    from scipy.sparse import csr_array

    from spatialdata_io._positions import FixedFrame, PositionsMetadata
    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers._utils.table.h5ad import CategoricalPalettes
    from spatialdata_io.readers._utils.table.owned import SparseDuplicateSummary
    from spatialdata_io.readers.stereoseq._analysis import AnalysisResult
    from spatialdata_io.readers.stereoseq._metadata import Grid
    from spatialdata_io.readers.stereoseq._schemas import FeatureSchema


def arrow_column(values: npt.NDArray[np.generic]) -> pd.api.extensions.ExtensionArray:
    """Create explicit Arrow-backed storage for owned primitive annotations."""
    # HDF5 may expose non-native endianness; Arrow requires native buffers.
    native = values.astype(values.dtype.newbyteorder("="), copy=False)
    return pd.arrays.ArrowExtensionArray(pa.array(native, type=pa.from_numpy_dtype(native.dtype)))


def feature_annotations(records: npt.NDArray[np.void], schema: FeatureSchema, path: ArtifactFile) -> pd.DataFrame:
    """Normalize feature identity while preserving source order and metadata."""
    identities = decode_strings(records[schema.identity], path, "feature identities")
    if any(not value for value in identities) or len(set(identities)) != len(identities):
        raise schema_error(
            path, "feature identities", found=repr(identities[:5]), expected="nonempty unique source identities"
        )

    frame = pd.DataFrame(index=pd.Index(identities))
    frame[schema.identity] = pd.array(identities, dtype="string[pyarrow]")
    if schema.name is not None:
        frame[schema.name] = pd.array(decode_strings(records[schema.name], path, "geneName"), dtype="string[pyarrow]")
    for name in schema.columns:
        frame[name] = arrow_column(records[name])
    return frame


def count_table(
    obs: pd.DataFrame, var: pd.DataFrame, counts: csr_array, exons: csr_array | None, grid: Grid
) -> ad.AnnData:
    """Own canonical expression buffers and record source calibration once."""
    table = ad.AnnData(counts, obs=obs, var=var)
    if exons is not None:
        table.layers["exon"] = exons
    table.uns["stereoseq"] = {"origin": list(grid.origin), "resolution": grid.resolution}
    return table


def select_cells(table: ad.AnnData, retained: pd.Index, *, context: ReaderErrorContext, path: Path) -> ad.AnnData:
    """Keep the rows of cells whose contours survived the geometry policy.

    Counts are re-finalized because dropping rows can make float32 exact again.
    """
    selected = retained.astype(str)
    if table.obs_names.equals(selected):
        return table
    keep = table.obs_names.isin(selected)
    if not table.obs_names[keep].equals(selected):
        raise context.error(path, found="inconsistent retained cells", expected="selected targets in source order")
    table = table[keep].copy()
    layers = ("exon",) if "exon" in table.layers else ()
    completed = finalize_count_arrays(
        (cast("csr_array", table.X), *(cast("csr_array", table.layers[name]) for name in layers)),
        context=context,
        path=path,
    )
    table.X = completed[0]
    table.layers.update(zip(layers, completed[1:], strict=True))
    return table


def finalize_positions(  # noqa: PLR0913 - position meaning and error context are separate inputs.
    table: ad.AnnData, pitch_nm: int, position: str, *, calibration: str, context: ReaderErrorContext, path: Path
) -> None:
    """Preserve the native XY array and describe both grid and physical coordinates."""
    if "spatial_grid" in table.obsm or POSITIONS_KEY in table.uns:
        raise context.error(
            path,
            found="reserved obsm['spatial_grid'] or uns['spatialdata_io_positions']",
            expected="available destinations for native coordinates and physical declarations",
        )

    # Producers validated exact 32-bit grid values and a pitch of at most 64
    # bits, so the float64 product is always finite.
    native = cast("npt.NDArray[np.integer | np.floating]", table.obsm["spatial"])
    physical = physical_positions(native, pitch_nm)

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
    metadata: PositionsMetadata = {
        "schema_version": 1,
        "coordinates": {"spatial": physical_description, "spatial_grid": native_description},
    }
    table.obsm["spatial_grid"] = table.obsm["spatial"]
    table.obsm["spatial"] = physical
    table.uns[POSITIONS_KEY] = metadata


def link_table(  # noqa: PLR0913 - Target, IDs and source context are shared, only H5ADs carry palettes.
    table: ad.AnnData,
    target: str,
    index: pd.Index,
    *,
    context: ReaderErrorContext,
    path: Path,
    palettes: CategoricalPalettes | None = None,
) -> ad.AnnData:
    """Add the linkage columns once, then validate exact target membership."""
    obs = cast("pd.DataFrame", table.obs)
    instances = pd.Series(index.to_numpy(), index=obs.index)

    # Imported analysis may already contain linkage columns. Preserve matching
    # values, but never replace a conflicting annotation with an invented link.
    for column, expected in (("region", target), ("instance_id", instances)):
        if column in obs and not obs[column].eq(expected).fillna(value=False).all():
            raise context.error(
                path, found=f"conflicting reserved column {column!r}", expected="absent or matching linkage metadata"
            )

    obs["region"] = constant_categorical(target, len(obs))
    obs["instance_id"] = instances
    if palettes is not None:
        palettes.validate(table, context=context, path=path)

    # Convert owned annotations only after their final mutation, immediately
    # before the shared AnnData/SpatialData compatibility and linkage boundary.
    prepare_anndata_dataframe(obs, context=context)
    prepare_anndata_dataframe(cast("pd.DataFrame", table.var), context=context)
    return parse_linked_table(
        table,
        TableLinkage((target,), "region", "instance_id"),
        context=context,
        path=path,
        expected_instance_ids={target: index},
    )


def analysis_table(
    analysis: AnalysisResult, target: str, *, from_gef: bool, duplicate_sums: list[SparseDuplicateSummary]
) -> ad.AnnData:
    """Calibrate and link an analysis, normalizing X and its recognized expression layers.

    The point index and row order belong to this H5AD even when a GEF
    supplies the pitch. Preserve other layers and report duplicate sums
    to the caller for one warning per analysis file.
    """
    source = analysis.source
    population = analysis.population
    finalize_positions(
        analysis.table,
        analysis.resolution,
        "vendor_cell_center" if population in ("cells", "adjusted_cells") else "source_bin_reference_position",
        calibration=(
            f"Matching raw GEF {population} resolution = {analysis.resolution} nm per grid unit"
            if from_gef
            else f"H5AD uns/resolution = {analysis.resolution} nm per grid unit"
        ),
        context=ANALYSIS_CONTEXT,
        path=source.file,
    )

    normalize_owned_anndata(
        analysis.table,
        expression_layers=tuple(name for name in EXPRESSION_LAYERS if name in analysis.table.layers),
        duplicate_sums=duplicate_sums,
        context=ANALYSIS_CONTEXT,
        path=source.file,
    )

    return link_table(
        analysis.table,
        target,
        analysis.table.obs_names,
        palettes=analysis.palettes,
        context=ANALYSIS_CONTEXT,
        path=source.file,
    )
