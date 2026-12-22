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
from spatialdata_io.readers._utils.errors import ReaderFormatError, reading
from spatialdata_io.readers._utils.names import sanitize_column_names, sanitize_uns_keys
from spatialdata_io.readers._utils.table.h5ad import CategoricalPalettes
from spatialdata_io.readers.stereoseq import _schemas
from spatialdata_io.readers.stereoseq._layout import population_stem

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
    palettes: CategoricalPalettes
    coordinates: npt.NDArray[np.int64]
    source: AnalysisSource
    name: str
    population: Population
    pitch_nm: int
    matched_gef: bool


def read_analyses(
    sources: tuple[AnalysisSource, ...],
    *,
    counts: Mapping[Population, SquareCounts | CellCounts],
    pitch_nm: int | None,
) -> tuple[tuple[AnalysisResult, ...], int | None]:
    """Return analyses in output-name order with one common physical pitch."""
    results: dict[str, AnalysisResult] = {}
    for source in sources:
        analysis = read_analysis(source, counts=counts)
        with reading(_schemas.ANALYSIS_CONTEXT, source.file):
            if pitch_nm is not None and analysis.pitch_nm != pitch_nm:
                message = (
                    f"coordinate frame. Expected common grid pitch {pitch_nm} nm. "
                    f"Found analysis pitch {analysis.pitch_nm} nm."
                )
                raise ReaderFormatError(message)
            if analysis.name in results:
                previous = results[analysis.name].source.file
                message = f"Found duplicate analysis name {analysis.name!r}, already supplied by {previous}."
                raise ReaderFormatError(message)
        pitch_nm = analysis.pitch_nm
        results[analysis.name] = analysis
    return tuple(results[name] for name in sorted(results)), pitch_nm


def read_analysis(source: AnalysisSource, *, counts: Mapping[Population, SquareCounts | CellCounts]) -> AnalysisResult:
    """Read a native analysis product, preserving its values and row/feature order.

    Check the filename against the chip and population recorded by the
    H5AD. A matching raw population supplies missing pitch and constrains
    which features and sites can occur. The filename resolution contributes
    only to the analysis name, independently of physical pitch in nanometres.
    """
    with reading(_schemas.ANALYSIS_CONTEXT, source.file):
        table = ad.read_h5ad(source.file)
        schema = _schemas.validate_analysis_table(table, cell=isinstance(source.population, str))

        palettes = CategoricalPalettes.capture(table)
        # The default read_h5ad mode materializes annotations; AnnData also types backed frames.
        obs, var = cast("pd.DataFrame", table.obs), cast("pd.DataFrame", table.var)
        obs.columns = sanitize_column_names(
            list(obs.columns), source=f"stereoseq: the obs of {source.file.name}", reserved=_RESERVED_OBS
        )
        var.columns = sanitize_column_names(list(var.columns), source=f"stereoseq: the var of {source.file.name}")
        sanitize_uns_keys(table, source=f"stereoseq: the uns of {source.file.name}", reserved=_RESERVED_UNS)

        if schema.sample_id is not None and schema.sample_id != source.sample_id:
            message = f"sample identity. Expected filename sample {source.sample_id!r}. Found {schema.sample_id}."
            raise ReaderFormatError(message)

        population = _population(source, schema)
        matching = counts.get(population)
        _match_sites(schema, population, matching)
        pitch_nm = schema.resolution
        if matching is not None:
            if np.any(matching.table.var_names.get_indexer(table.var_names) < 0):
                message = f"analysis features. Found features absent from selected GEF {matching.source.file}."
                raise ReaderFormatError(message)
            pitch_nm = matching.source.grid.resolution
            if schema.resolution is not None and schema.resolution != pitch_nm:
                message = (
                    f"physical pitch. Expected {pitch_nm} nm from {matching.source.file}. Found {schema.resolution} nm."
                )
                raise ReaderFormatError(message)

        if pitch_nm is None:
            message = (
                "coordinate units. Expected native uns['resolution'] pitch in nm or matching GEF. "
                "Found missing physical resolution."
            )
            raise ReaderFormatError(message)

        analysis_name = f"{population_stem(population)}_analysis"
        if source.clustering_resolution is not None:
            analysis_name = f"{analysis_name}_r{source.clustering_resolution}"

        return AnalysisResult(
            table=table,
            palettes=palettes,
            coordinates=schema.coordinates,
            source=source,
            name=analysis_name,
            population=population,
            pitch_nm=pitch_nm,
            matched_gef=matching is not None,
        )


def _population(source: AnalysisSource, schema: _schemas.AnalysisSchema) -> Population:
    """Require native bin type and size for historical square filenames that omit them."""
    population = source.population
    if population is None:
        if schema.bin_type != "bins" or schema.bin_size is None:
            message = (
                "analysis population. Expected native bin_type='bins' and bin_size. "
                "Found missing historical square-bin identity."
            )
            raise ReaderFormatError(message)
        return schema.bin_size
    if isinstance(population, int):
        if schema.bin_type == "cell_bins" or (schema.bin_size is not None and schema.bin_size != population):
            message = (
                f"analysis population. Expected square bin {population}. "
                f"Found bin type {schema.bin_type!r}, size {schema.bin_size}."
            )
            raise ReaderFormatError(message)
    elif schema.bin_type == "bins":
        message = "analysis population. Expected native cell-bin metadata. Found square-bin metadata."
        raise ReaderFormatError(message)
    return population


def _match_sites(
    schema: _schemas.AnalysisSchema, population: Population, matching: SquareCounts | CellCounts | None
) -> None:
    """Require unique analysis sites and exactly one raw match per selected observation.

    Distinct cell IDs can disambiguate coincident centres. Without IDs,
    XY must be unique within the analysis even when no GEF is selected.
    """
    if schema.cell_ids is not None:
        if matching is None:
            return
        positions = matching.table.obs_names.get_indexer(schema.cell_ids)
        if np.any(positions < 0) or not np.array_equal(matching.coordinates[positions], schema.coordinates):
            message = (
                f"analysis cell IDs/coordinates. Expected GEF cell-ID membership with exact coordinate agreement. "
                f"Found mismatched cell IDs or coordinates against {matching.source.file}."
            )
            raise ReaderFormatError(message)
        return

    sites = pd.MultiIndex.from_arrays(tuple(schema.coordinates.T))
    if not sites.is_unique:
        if isinstance(population, int):
            message = (
                "analysis coordinates. Expected one observation per square site. Found repeated square coordinates."
            )
        else:
            message = "analysis coordinates. Expected distinct cell IDs for repeated cell coordinates."
        raise ReaderFormatError(message)

    if matching is None:
        return
    # get_indexer_for returns -1 for each miss and one entry per match.
    # Only coincident centroids actually selected by the analysis expand the result.
    positions = pd.MultiIndex.from_arrays(tuple(matching.coordinates.T)).get_indexer_for(sites)
    if len(positions) > len(sites):
        message = f"Found ambiguous source centroids in {matching.source.file} without analysis cell IDs."
        raise ReaderFormatError(message)
    if np.any(positions < 0):
        message = f"analysis coordinates. Found coordinates absent from selected GEF {matching.source.file}."
        raise ReaderFormatError(message)
