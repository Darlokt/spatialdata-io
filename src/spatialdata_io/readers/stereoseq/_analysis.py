"""Import SAW/Stereopy clustering H5ADs and match them to the raw GEF products.

An analysis H5AD (``<sample>.bin<N>_<r>.h5ad``, ``<sample>.cellbin_<r>[.adjusted].h5ad``
or a historical ``*.cluster.h5ad``) is a derived table written by Stereopy::

    obs.index        str((x << 32) | y), or "<prefix>:<x>_<y>" after reindexing
    obs["x"], ["y"]  optional copies of the grid coordinates
    obs["id"]        optional integer source cell IDs (cell bins)
    obsm["spatial"]  (n_obs, 2) DNB-grid coordinates, exact uint32 values
    uns["bin_type"]  "bins" or "cell_bins"; uns["bin_size"]: the square bin size
    uns["resolution"] physical pitch in nm per grid unit
    uns["sn"]        one-row DataFrame with the chip serial in column "sn"

The filename's ``<r>`` describes clustering. A matching selected GEF can
supply missing pitch. The analysis retains its own row and feature order,
annotations, embeddings and ``raw`` snapshot. When paired with a raw GEF,
every analysis feature, coordinate and cell ID must belong to it, even for
a filtered analysis. ``obs`` and ``var`` column names and
top-level ``uns`` keys that SpatialData rejects are sanitized with one warning
per frame or mapping; the names the reader reads or adds keep their spelling,
and ``uns`` values, their order and nested keys stay as stored.

References
----------
- `SAW 8.2 count outputs
  <https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/analysis/outputs/count-outputs>`_
- `STOmics gene expression format
  <https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/advanced/expression-matrix-format>`_
- `Stereopy H5AD resolution metadata
  <https://github.com/STOmics/Stereopy/blob/2b21b0019777dc875ab624a1aed42392f227c2bb/stereo/io/reader.py#L989-L996>`_
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import anndata as ad
import numpy as np
import pandas as pd
from spatialdata.models import TableModel

from spatialdata_io._positions import POSITIONS_KEY
from spatialdata_io.readers._utils.errors import ReaderErrorContext, add_reader_context
from spatialdata_io.readers._utils.names import sanitize_column_names, sanitize_uns_keys
from spatialdata_io.readers.stereoseq import _schemas

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy.typing as npt
    from anndata import AnnData

    from spatialdata_io.readers.stereoseq._cells import CellCounts
    from spatialdata_io.readers.stereoseq._layout import AnalysisSource, Population
    from spatialdata_io.readers.stereoseq._square import SquareCounts

# Columns and uns keys the reader relies on by name or adds before linkage.
_RESERVED_OBS = ("x", "y", "id", "region", "instance_id")
_RESERVED_UNS = ("bin_type", "bin_size", "resolution", "sn", POSITIONS_KEY, TableModel.ATTRS_KEY)


@dataclass(frozen=True, slots=True)
class AnalysisResult:
    """Keep the owned analysis table separate from its independent point target."""

    table: AnnData
    coordinates: npt.NDArray[np.int64]
    source: AnalysisSource
    name: str
    population: Population
    resolution: int


def read_analyses(
    sources: tuple[AnalysisSource, ...],
    *,
    counts: Mapping[Population, SquareCounts | CellCounts],
    resolution: int | None,
) -> tuple[tuple[AnalysisResult, ...], int | None]:
    """Return analyses in output-name order with one common physical pitch.

    Returns the analyses and the common pitch in nm, starting from the raw
    products' ``resolution`` when known.
    """
    results: list[AnalysisResult] = []
    names: set[str] = set()
    for source in sources:
        analysis = read_analysis(source, counts=counts)
        if resolution is not None and analysis.resolution != resolution:
            raise _schemas.schema_error(
                source.file,
                "coordinate frame",
                found=f"analysis pitch {analysis.resolution} nm",
                expected=f"common grid pitch {resolution} nm",
            )
        resolution = analysis.resolution
        if analysis.name in names:
            raise _schemas.schema_error(
                source.file,
                "analysis",
                found=f"duplicate analysis name {analysis.name!r}",
                expected="distinct normalized analysis products",
            )
        names.add(analysis.name)
        results.append(analysis)
    return tuple(sorted(results, key=lambda product: product.name)), resolution


def read_analysis(source: AnalysisSource, *, counts: Mapping[Population, SquareCounts | CellCounts]) -> AnalysisResult:
    """Read a native analysis product, preserving its values and row/feature order.

    Check the filename against the chip and population recorded by the
    H5AD. A matching raw population supplies missing pitch and constrains
    which features and sites can occur. The filename resolution contributes
    only to the analysis name, independently of physical pitch in nanometres.
    """
    try:
        table = ad.read_h5ad(source.file)
    except OSError as error:
        add_reader_context(error, context=ReaderErrorContext("stereoseq", "analysis table"), path=source.file)
        raise

    schema = _schemas.validate_analysis_table(table, source.file, cell=isinstance(source.population, str))

    # The default read_h5ad mode materializes annotations; AnnData also types backed frames.
    obs, var = cast("pd.DataFrame", table.obs), cast("pd.DataFrame", table.var)
    obs.columns = sanitize_column_names(
        list(obs.columns), source=f"stereoseq: the obs of {source.file.name}", reserved=_RESERVED_OBS
    )
    var.columns = sanitize_column_names(list(var.columns), source=f"stereoseq: the var of {source.file.name}")
    sanitize_uns_keys(table, source=f"stereoseq: the uns of {source.file.name}", reserved=_RESERVED_UNS)

    if schema.sample_id is not None and schema.sample_id != source.sample_id:
        raise _schemas.schema_error(
            source.file, "sample identity", found=schema.sample_id, expected=f"filename sample {source.sample_id!r}"
        )

    population = _population(source, schema)
    matching = counts.get(population)
    physical_resolution = schema.resolution
    identities = _analysis_keys(schema, population, source)

    if matching is not None:
        _match_counts(table, schema.coordinates, matching, source, identities)
        if physical_resolution is not None and physical_resolution != matching.source.grid.resolution:
            raise _schemas.schema_error(
                source.file,
                "physical pitch",
                found=str(physical_resolution),
                expected=f"matching GEF pitch {matching.source.grid.resolution} nm",
            )
        physical_resolution = matching.source.grid.resolution

    if physical_resolution is None:
        raise _schemas.schema_error(
            source.file,
            "coordinate units",
            found="missing physical resolution",
            expected="native uns['resolution'] pitch in nm or matching GEF",
        )

    analysis_name = f"{population_stem(population)}_analysis"
    if source.resolution is not None:
        analysis_name = f"{analysis_name}_r{source.resolution}"

    return AnalysisResult(
        table=table,
        coordinates=schema.coordinates,
        source=source,
        name=analysis_name,
        population=population,
        resolution=physical_resolution,
    )


def population_stem(population: Population) -> str:
    """Spell a population consistently for raw and derived products."""
    if isinstance(population, int):
        return f"bin_{population}"
    return "cell" if population == "cells" else "adjusted_cell"


def _population(source: AnalysisSource, schema: _schemas.AnalysisSchema) -> Population:
    """Require native bin type and size for historical square filenames that omit them."""
    population = source.population
    if population is None:
        if schema.bin_type != "bins" or schema.bin_size is None:
            raise _schemas.schema_error(
                source.file,
                "analysis population",
                found="missing historical square-bin identity",
                expected="native bin_type='bins' and bin_size",
            )
        population = schema.bin_size
    if isinstance(population, int):
        if schema.bin_type == "cell_bins" or (schema.bin_size is not None and schema.bin_size != population):
            raise _schemas.schema_error(
                source.file,
                "analysis population",
                found=f"bin type {schema.bin_type!r}, size {schema.bin_size}",
                expected=f"square bin {population}",
            )
    elif schema.bin_type == "bins":
        raise _schemas.schema_error(
            source.file, "analysis population", found="square-bin metadata", expected="native cell-bin metadata"
        )
    return population


def _analysis_keys(
    schema: _schemas.AnalysisSchema, population: Population, source: AnalysisSource
) -> pd.MultiIndex | tuple[str, ...]:
    """Choose unique analysis keys even when no corresponding GEF was requested.

    Square sites are identified by XY. Different cells can share a
    centroid only when the analysis supplies unique semantic cell IDs.
    In both cases the keys follow the original H5AD row order.
    """
    if schema.cell_ids is not None:
        return schema.cell_ids

    coordinates = _coordinate_index(schema.coordinates)
    if coordinates.is_unique:
        return coordinates

    if isinstance(population, int):
        raise _schemas.schema_error(
            source.file,
            "analysis coordinates",
            found="repeated square coordinates",
            expected="one observation per square site",
        )
    raise _schemas.schema_error(
        source.file,
        "analysis coordinates",
        found="repeated cell coordinates",
        expected="distinct semantic cell IDs for coincident centres",
    )


def _match_counts(
    table: AnnData,
    analysis_xy: npt.NDArray[np.int64],
    matching: SquareCounts | CellCounts,
    source: AnalysisSource,
    identities: pd.MultiIndex | tuple[str, ...],
) -> None:
    """Require feature and site membership, using cell IDs to disambiguate coincident centres.

    An analysis can omit raw observations or reorder them. Compare XY
    at the corresponding cell IDs when available. With coordinates alone,
    reject ambiguity only at sites used in this analysis. No matching
    operation changes either table.
    """
    coordinates = matching.coordinates
    if isinstance(identities, tuple):
        # Integer centroids may coincide. Explicit semantic cell IDs identify
        # filtered cells independently; coordinates then verify that association.
        positions = matching.table.obs_names.get_indexer(pd.Index(identities))
        if np.any(positions < 0) or not np.array_equal(coordinates[positions], analysis_xy):
            raise _schemas.schema_error(
                source.file,
                "analysis cell IDs/coordinates",
                found=f"mismatched cell IDs or coordinates among {len(identities)} observations",
                expected="GEF cell-ID membership with exact coordinate agreement",
            )
    else:
        raw_index = _coordinate_index(coordinates)

        if isinstance(source.population, str) and not raw_index.is_unique:
            # A filtered analysis may omit every ambiguous site. Only lookups
            # that actually hit one of those sites require semantic IDs.
            repeated = raw_index.duplicated(keep=False)
            if identities.isin(raw_index[repeated]).any():
                raise _schemas.schema_error(
                    source.file,
                    "GEF coordinates",
                    found="ambiguous source centroids without semantic analysis cell IDs",
                    expected="one raw match per selected centre",
                )
            raw_index = raw_index[~repeated]

        positions = raw_index.get_indexer(identities)
        if np.any(positions < 0):
            raise _schemas.schema_error(
                source.file,
                "analysis coordinates",
                found="coordinates absent from selected GEF",
                expected="exact source-coordinate membership",
            )

    if np.any(matching.table.var_names.get_indexer(table.var_names) < 0):
        raise _schemas.schema_error(
            source.file,
            "analysis features",
            found="features absent from selected GEF",
            expected="source feature-identity membership",
        )


def _coordinate_index(coordinates: npt.NDArray[np.int64]) -> pd.MultiIndex:
    """Index exact coordinate pairs without packing or converting them to floats."""
    return pd.MultiIndex.from_arrays((coordinates[:, 0], coordinates[:, 1]))
