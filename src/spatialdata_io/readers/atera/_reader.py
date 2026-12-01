"""Assemble one native Atera ROI with final linkage to the selected cell population.

The cells archive supplies the identities shared by segmentation and expression.
A mask-linked table addresses one-based label ordinals. A boundary-linked table
addresses the packed cell IDs retained by the geometry policy. Link the finished
table after both populations are known. Raster pixels and transcript rows stay
path-backed when the assembled object is returned.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from spatialdata import SpatialData

from spatialdata_io._raster_defaults import DEFAULT_SCALE_FACTORS
from spatialdata_io.readers._utils.provenance import set_reader_provenance
from spatialdata_io.readers.atera._cells import read_cells
from spatialdata_io.readers.atera._images import read_morphology
from spatialdata_io.readers.atera._layout import discover_layout
from spatialdata_io.readers.atera._options import select_products
from spatialdata_io.readers.atera._tables import finalize_table, read_table
from spatialdata_io.readers.atera._transcripts import read_transcripts

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from xarray import DataArray, DataTree

    from spatialdata_io.readers.atera._layout import AteraLayout
    from spatialdata_io.readers.atera._options import Products


def _assemble(layout: AteraLayout, products: Products) -> SpatialData:
    cells = None
    if layout.cells is not None:
        cells = read_cells(
            layout.cells.path,
            cell_labels=products.cell_labels,
            nucleus_labels=products.nucleus_labels,
            cell_boundaries=products.cell_boundaries,
            nucleus_boundaries=products.nucleus_boundaries,
            table_target=products.target,
            invalid_geometries=products.invalid,
            pixel_size=layout.cells.pixel_size,
            raster=products.raster,
        )
    images: dict[str, DataArray | DataTree] = {
        name: read_morphology(source, version=layout.version, raster=products.raster)
        for name, source in (("morphology", layout.morphology), ("morphology_3d", layout.volume))
        if source is not None
    }
    points = (
        {"transcripts": read_transcripts(layout.transcripts, features=products.transcript_features)}
        if layout.transcripts is not None
        else {}
    )
    tables = {}
    if layout.counts is not None:
        cell_ids = cells.cell_ids if cells is not None else None
        boundary_ids = (
            cells.shapes["cell_boundaries"].index
            if cells is not None and products.target == "cell_boundaries"
            else None
        )
        table = read_table(layout.counts.csr, layout.counts.csc, feature_types=products.types, feature_ids=products.ids)
        tables["table"] = finalize_table(table, target=products.target, cell_ids=cell_ids, boundary_ids=boundary_ids)
    result = SpatialData(
        images=images,
        labels=dict(cells.labels) if cells is not None else None,
        shapes=cells.shapes if cells is not None else None,
        points=points,
        tables=tables,
    )
    if layout.analysis_version is not None:
        result.attrs["atera_analysis_sw_version"] = layout.analysis_version
    set_reader_provenance(result.attrs, reader="atera", format_version=layout.version)
    return result


def atera(  # noqa: PLR0913
    path: str | Path,
    *,
    include_table: bool = False,
    table_target: Literal["cell_labels", "cell_boundaries"] | None = "cell_labels",
    feature_types: Sequence[str] | Literal["all"] | None = None,
    feature_ids: Sequence[str] | None = None,
    include_cell_labels: bool = True,
    include_nucleus_labels: bool = False,
    include_cell_boundaries: bool = False,
    include_nucleus_boundaries: bool = False,
    invalid_geometries: Literal["keep", "drop", "raise"] = "keep",
    include_transcripts: bool = False,
    transcript_features: Sequence[str] | None = None,
    morphology_level: int | None = 0,
    morphology_3d_level: int | None = None,
    scale_factors: Sequence[int] = DEFAULT_SCALE_FACTORS,
    path_policy: Literal["strict", "relaxed"] = "strict",
) -> SpatialData:
    """Read one native 10x Genomics Atera ROI into SpatialData.

    Parameters
    ----------
    path
        Extracted ROI directory containing the native ``experiment.spatial`` manifest.
    include_table
        Read eager observation-by-feature counts as a canonical CSR sparse array.
    table_target
        Included cell labels or boundaries annotated by the table. Use ``None`` for an unlinked table.
    feature_types
        Select source feature types. The default selects Gene Expression. The string "all" retains controls.
    feature_ids
        Select distinct stable feature IDs in source order. Mutually exclusive with feature_types.
    include_cell_labels, include_nucleus_labels
        Include lazy uint32 YX masks with native chunks and zero background.
    include_cell_boundaries, include_nucleus_boundaries
        Include eager full-resolution polygons, their mask ordinals, and segmentation methods.
    invalid_geometries
        Preserve, remove or reject invalid polygons. Removing a cell polygon also removes its
        boundary-linked table row. Nucleus polygons have independent identities.
    include_transcripts
        Include lazy XYZ points at every quality and assignment, in source grid order.
    transcript_features
        Exact source feature names to read from transcript tiles independently of the count table.
    morphology_level
        Stored XY resolution of the 2D focus image (CYX), finest first. ``None`` omits it.
        Channel names and order come from the linked OME series.
    morphology_3d_level
        Stored XY resolution of the separate 3D stack (CZYX), finest first. All stored Z planes
        are retained. ``None`` omits the volume. Both images keep native chunks and uint16 intensities.
    scale_factors
        Integer factors of at least two, one per generated pyramid level for each selected raster.
        The base is the selected native image resolution or mask. Factors reduce all spatial axes,
        including Z for generated volume levels. Empty returns a single scale for each raster.
    path_policy
        Strict contains manifest paths within the ROI. Relaxed permits external symlink targets for
        those paths. Linked OME files must resolve alongside their entry TIFF.

    Returns
    -------
    SpatialData
        By default, ``morphology`` and ``cell_labels`` in global micrometres.
        Optional ``nucleus_labels`` use independent nucleus ordinals. Cell and
        nucleus outlines are returned as ``cell_boundaries`` and ``nucleus_boundaries``.
        ``table`` keeps barcode and feature-ID order and the native integer count dtype.
        It links through the one-based cell mask ordinal or the packed cell ID of a
        boundary. ``transcripts`` contains float32 XYZ points in global micrometres
        with stable source row ordinals. ``morphology_3d`` uses the separately
        calibrated ``morphology_3d_um`` frame.

    Raises
    ------
    FileNotFoundError
        A required selected artifact is absent.
    ReaderFormatError
        Native metadata or selected arrays violate the format. Point payload errors surface on compute.
    ValueError
        A selection is inconsistent, ambiguous or unavailable.
    TypeError
        An option has the wrong type.

    Notes
    -----
    The manifest identifies the selected artifacts. The result records its
    declared format as ``spatialdata_io_format_version`` and its producer label,
    when present, as ``atera_analysis_sw_version``. Counts and shapes are
    materialized during the call. Lazy images, masks and transcripts reopen
    their source files when computed.
    """
    products = select_products(
        include_table=include_table,
        table_target=table_target,
        feature_types=feature_types,
        feature_ids=feature_ids,
        include_cell_labels=include_cell_labels,
        include_nucleus_labels=include_nucleus_labels,
        include_cell_boundaries=include_cell_boundaries,
        include_nucleus_boundaries=include_nucleus_boundaries,
        invalid_geometries=invalid_geometries,
        include_transcripts=include_transcripts,
        transcript_features=transcript_features,
        morphology_level=morphology_level,
        morphology_3d_level=morphology_3d_level,
        scale_factors=scale_factors,
    )
    return _assemble(discover_layout(path, products, path_policy=path_policy), products)
