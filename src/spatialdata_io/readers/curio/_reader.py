"""Read a Seeker sample as an expression table linked to capture bead circles.

The H5AD defines bead identity and order. The filename prefix identifies
the sample and its optional analysis reports. The result is eager and
independent of the source files.

References
----------
https://knowledgebase.curiobioscience.com/wp-content/uploads/2025/05/Cloud-Analysis-of-Seeker-and-Trekker-Data-User-Manual-050525cb.pdf#page=13
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from spatialdata import SpatialData

from spatialdata_io.readers._utils.errors import warn_user
from spatialdata_io.readers._utils.provenance import set_reader_provenance
from spatialdata_io.readers.curio._geometry import CIRCLES
from spatialdata_io.readers.curio._layout import discover_layout
from spatialdata_io.readers.curio._tables import build_beads

if TYPE_CHECKING:
    from pathlib import Path


def curio(
    path: str | Path, *, analysis: bool = False, path_policy: Literal["strict", "relaxed"] = "strict"
) -> SpatialData:
    """Read expression and capture bead circles from a Curio Seeker primary export.

    Parameters
    ----------
    path
        One sample directory containing exactly one ``<sample>_anndata.h5ad``
        from the Seeker Primary Analysis Pipeline. The prefix identifies the sample.
    analysis
        Set to ``True`` to require cluster assignments, metrics, cluster
        features and Moran statistics for this sample. The default reads
        only the H5AD, including any embedded analysis.
    path_policy
        ``"strict"`` requires resolved artifacts to stay within the sample
        directory. ``"relaxed"`` permits external symlink targets for staged inputs.

    Returns
    -------
    SpatialData
        ``tables["table"]`` contains the imported expression as finite canonical
        CSR array ``X`` in source bead and feature order. Its categorical
        ``obs["region"]`` links to ``shapes["spot_circles"]`` through the
        original bead IDs in ``obs["bead_id"]``. The staged H5AD filename prefix
        is stored in ``attrs["spatialdata_io"]["dataset"]["sample_id"]``.

        Native XY pixels move from ``obsm["X_spatial"]`` to ``obsm["spatial_pixels"]``.
        The source origin, signs and dtype are retained. The approximate scale
        of 0.647 µm/pixel maps the native circles to ``global`` and gives
        float64 XY micrometres in ``obsm["spatial"]``. The nominal radius is
        5 µm. Circles depict capture locations.

        With analysis, ``obs["cluster"]`` categories follow first appearance
        in H5AD bead order. ``var`` gains float64 Moran statistics with NaN for unlisted
        features. ``uns["curio_metrics"]`` and ``uns["curio_cluster_features"]``
        are ordered text DataFrames.

    Raises
    ------
    TypeError
        If analysis is not a bool or path_policy is not a string.
    ValueError
        For an invalid policy, invalid expression or unsupported table storage.
    OSError
        For missing, unreadable or wrong-kind paths.
    ReaderFormatError
        For ambiguous inputs, containment violations, invalid coordinates,
        malformed reports, conflicting annotations or unmatched identifiers.

    Warns
    -----
    UserWarning
        When imported annotation names are repaired or duplicate sparse
        entries are combined, including any lossless integer sum promotion.

    Notes
    -----
    All data are eager. The reader owns the loaded table and preserves other
    layers, raw and embeddings. The optional source ``spatial`` must equal
    ``X_spatial`` exactly. Only primary Seeker pixels have the stated calibration.
    See the :doc:`Curio guide </readers/curio>` for supported analysis
    schemas and storage limits.

    References
    ----------
    Takara Bio USA, Seeker coordinate units and spatial resolution.
    https://help.takarabio.com/36168/kb/article/137541/what-is-the-unit-of-the-spatial-coordinates-from-the-seeker-primary-analysis-pipeline-how-do-i-convert-them-to-m
    https://help.takarabio.com/36168/kb/article/135263/what-is-the-spatial-resolution-of-the-curio-seeker-tile

    Examples
    --------
    Inspect bead identifiers in a three-bead sample, including the literal identifier ``NA``.

    >>> from spatialdata_io import curio
    >>> sdata = curio("sample")
    >>> sdata.attrs["spatialdata_io"]["dataset"]["sample_id"]
    'sample'
    >>> sdata.tables["table"].obs["bead_id"].head(3).tolist()
    ['002', 'NA', '001']

    If the sample also includes the analysis reports, inspect the cluster
    assignments in the same bead order.

    >>> analyzed = curio("sample", analysis=True)
    >>> analyzed.tables["table"].obs["cluster"].head(3).tolist()
    ['10', '2', '0007']
    """
    if not isinstance(analysis, bool):
        message = "curio: analysis must be a bool."
        raise TypeError(message)

    layout = discover_layout(path, analysis=analysis, path_policy=path_policy)
    table, circles, duplicates = build_beads(layout)

    result = SpatialData(tables={"table": table}, shapes={CIRCLES: circles})
    metadata = set_reader_provenance(result.attrs, reader="curio")
    metadata["dataset"] = {"sample_id": layout.sample_id}

    if duplicates:
        warn_user(f"curio {layout.sample_id}_anndata.h5ad: " + "; ".join(map(str, duplicates)))
    return result
