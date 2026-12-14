"""Read the Xenium 10x count sources, project features and scale protein intensities.

The full axes also define transcript membership, regardless of which expression
columns or table rows the caller keeps. A transcript-only request reads the
two axes without materializing the expression matrix. For MEX archives the
temporary extraction ends before either result leaves this module.

Only HDF5 carries the divisor needed to convert protein measurements to mean
stain intensity. Gene and protein panel annotations follow matrix feature
order, even when panel targets are listed in a different order.

References
----------
- `10x Genomics, Understanding Xenium outputs
  <https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/xoa-output-understanding-outputs>`_
- `10x Genomics, Gene and protein assay outputs
  <https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/protein-data>`_
"""

from __future__ import annotations

import gzip
import tarfile
import zlib
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa

from spatialdata_io.readers._utils.counts.h5 import read_10x_h5, read_10x_h5_axes
from spatialdata_io.readers._utils.counts.mtx import MtxFiles, MtxMember, read_10x_mtx, read_10x_mtx_fields
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.metadata.hdf5 import decode_hdf5_text
from spatialdata_io.readers._utils.names import sanitize_column_names
from spatialdata_io.readers._utils.paths.artifacts import require_directory, require_file
from spatialdata_io.readers.xenium._layout import H5Counts
from spatialdata_io.readers.xenium._schemas import STRING_DTYPE

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from scipy import sparse

    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers._utils.metadata.json import JsonValue
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactDirectory, ArtifactFile
    from spatialdata_io.readers.xenium._layout import CountSource
    from spatialdata_io.readers.xenium._metadata import GenePanel, ProteinPanel

type FeatureSelection = tuple[str, ...] | Literal["all"] | None

_GENE_EXPRESSION = "Gene Expression"
_PROTEIN_EXPRESSION = "Protein Expression"
_PROTEIN_METRIC = "MEAN_PER_CELL_STAIN"
# var columns the reader relies on or adds by name.
_PANEL_COLUMNS = ("long_name", "clone", "codeword_index")
_GENE_COVERAGE_COLUMNS = ("gene_coverage_base", "gene_coverage_current")
_VAR_COLUMNS = ("gene_ids", "feature_types", *_PANEL_COLUMNS)
_MTX_MEMBERS = frozenset({"barcodes.tsv.gz", "features.tsv.gz", "matrix.mtx.gz"})


@dataclass(frozen=True, slots=True)
class Counts:
    """Selected expression in source order and every source feature name.

    ``axes.features`` lists all matrix features, the transcript categories. ``protein``
    records the applied protein scaling when protein is selected. The full
    ``feature_ids`` index validates supplied differential-expression results.
    """

    matrix: sparse.csr_array
    axes: FeatureIndex
    feature_ids: pd.Index
    var: pd.DataFrame
    protein: dict[str, JsonValue] | None


@dataclass(frozen=True, slots=True)
class FeatureIndex:
    """Feature names and barcodes of a count source before selection."""

    features: pd.Index
    barcodes: pd.Index
    barcode_path: Path
    feature_path: Path


def _axes(features: pd.Index, barcodes: pd.Index, source: CountSource, context: ReaderErrorContext) -> FeatureIndex:
    """Check both full axes before filtering or building a points graph."""
    for name, values in (("features", features), ("barcodes", barcodes)):
        if not values.is_unique or values.hasnans or (values == "").any():
            path = (
                (source.features if name == "features" else source.barcodes).file
                if isinstance(source, MtxFiles)
                else source.file
            )
            raise ReaderFormatError(
                context=context,
                path=path,
                found=f"empty or repeated {name}",
                expected="unique nonempty feature names and barcodes",
            )
    if isinstance(source, MtxFiles):
        return FeatureIndex(features, barcodes, source.barcodes.file, source.features.file)
    return FeatureIndex(features, barcodes, source.file, source.file)


def _source_path(source: CountSource) -> Path:
    """Identify the count artifact to name in errors."""
    return source.matrix.file if isinstance(source, MtxFiles) else source.file


def _extract_archive(
    file: ArtifactFile, destination: Path, *, context: ReaderErrorContext, metadata_only: bool = False
) -> ArtifactDirectory:
    """Require all three MEX members and skip matrix extraction for transcript-only reads."""
    try:
        with tarfile.open(file, "r:gz") as archive:
            members = [member for member in archive if PurePosixPath(member.name).name in _MTX_MEMBERS]
            paths = [PurePosixPath(member.name) for member in members]
            if (
                len(paths) != len(_MTX_MEMBERS)
                or {path.name for path in paths} != _MTX_MEMBERS
                or len({path.parent for path in paths}) != 1
                or any(
                    path.is_absolute() or ".." in path.parts or len(path.parent.parts) > 1 or "\\" in path.as_posix()
                    for path in paths
                )
                or any(not member.isfile() for member in members)
            ):
                raise ReaderFormatError(
                    context=context,
                    path=file,
                    found=f"members {sorted(member.name for member in members)}",
                    expected="exactly one MEX trio in cell_feature_matrix/, a single folder or the archive root",
                )

            # Never use a deposited parent name to construct a destination path.
            selected = [
                member.replace(name=f"cell_feature_matrix/{path.name}", deep=False)
                for member, path in zip(members, paths, strict=True)
                if not metadata_only or path.name != "matrix.mtx.gz"
            ]
            archive.extractall(destination, members=selected, filter="data")
    except (tarfile.TarError, gzip.BadGzipFile, EOFError, zlib.error) as error:
        raise ReaderFormatError(
            context=context, path=file, found=str(error), expected="a readable gzip MEX archive"
        ) from error
    return require_directory(destination / "cell_feature_matrix", context=context)


def _read_matrix(
    source: CountSource, context: ReaderErrorContext
) -> tuple[sparse.csr_array, pd.DataFrame, pd.DataFrame]:
    """Read the count matrix and aligned frames into owned memory."""
    if isinstance(source, H5Counts):
        return read_10x_h5(source.file, context=context)
    if isinstance(source, MtxFiles):
        return read_10x_mtx(source, context=context)
    with TemporaryDirectory(prefix="xenium-mtx-") as temporary:
        directory = _extract_archive(source.file, Path(temporary), context=context)
        return read_10x_mtx(
            MtxFiles(
                MtxMember(require_file(directory / "matrix.mtx.gz", context=context), compressed=True),
                MtxMember(require_file(directory / "barcodes.tsv.gz", context=context), compressed=True),
                MtxMember(require_file(directory / "features.tsv.gz", context=context), compressed=True),
            ),
            context=context,
        )


def _protein_scaling(source: CountSource, context: ReaderErrorContext) -> int:
    """Return the positive HDF5 divisor for the supported protein intensity metric."""
    if not isinstance(source, H5Counts):
        raise ReaderFormatError(
            context=context,
            path=_source_path(source),
            found="Protein Expression features in a MatrixMarket matrix without the scaling factor",
            expected="cell_feature_matrix.h5, or feature_types without 'Protein Expression'",
        )

    with h5py.File(source.file, "r") as handle:
        factor: object = handle.attrs.get("protein_scaling_factor")
        metric: object = handle.attrs.get("protein_metric")
    if not isinstance(factor, int | np.integer) or isinstance(factor, bool) or factor <= 0:
        raise ReaderFormatError(
            context=context,
            path=source.file,
            found=f"protein_scaling_factor {factor!r}",
            expected="a positive integer protein_scaling_factor",
        )
    metric = decode_hdf5_text(metric, attribute="protein_metric", context=context, path=source.file)
    if metric != _PROTEIN_METRIC:
        raise ReaderFormatError(
            context=context, path=source.file, found=f"protein_metric {metric!r}", expected=repr(_PROTEIN_METRIC)
        )
    return int(factor)


def _selected_types(
    available: tuple[str, ...], feature_types: FeatureSelection, path: Path, context: ReaderErrorContext
) -> tuple[str, ...]:
    """Resolve default or explicit feature types against the count matrix vocabulary."""
    if feature_types == "all":
        return available
    if feature_types is None:
        return tuple(kind for kind in available if kind in (_GENE_EXPRESSION, _PROTEIN_EXPRESSION))

    missing = [kind for kind in feature_types if kind not in available]
    if missing:
        raise ReaderFormatError(
            context=context,
            path=path,
            found=f"feature types {missing!r} absent",
            expected=f"feature_types from {list(available)!r}",
        )
    return feature_types


def _protein_annotations(
    var: pd.DataFrame, is_protein: NDArray[np.bool_], panel: ProteinPanel, path: Path, context: ReaderErrorContext
) -> None:
    """Add 1:1 protein panel annotations; other features stay missing."""
    conflicts = [name for name in _PANEL_COLUMNS if name in var]
    if conflicts:
        raise ReaderFormatError(
            context=context,
            path=path,
            found=f"reserved protein annotation columns {conflicts!r}",
            expected="no source columns named long_name, clone or codeword_index when adding protein panel annotations",
        )

    ids = var["gene_ids"].to_numpy(dtype=np.str_)
    missing = [str(identifier) for identifier in ids[is_protein] if identifier not in panel.targets]
    if missing:
        raise ReaderFormatError(
            context=replace(context, artifact="protein_panel.json"),
            path=path,
            found=f"no targets for {missing!r}",
            expected="one target per protein feature",
        )

    targets = [
        panel.targets[identifier] if protein else None for identifier, protein in zip(ids, is_protein, strict=True)
    ]
    var["long_name"] = pd.Series([t and t.long_name for t in targets], index=var.index, dtype=STRING_DTYPE)
    var["clone"] = pd.Series([t and t.clone for t in targets], index=var.index, dtype=STRING_DTYPE)
    var["codeword_index"] = pd.Series(
        [t and t.codeword_index for t in targets], index=var.index, dtype=pd.ArrowDtype(pa.uint64())
    )


def _gene_annotations(var: pd.DataFrame, panel: GenePanel, path: Path, context: ReaderErrorContext) -> None:
    """Add vendor coverage for the exact gene-feature ID and name, in matrix order."""
    conflicts = [name for name in _GENE_COVERAGE_COLUMNS if name in var]
    if conflicts:
        raise ReaderFormatError(
            context=context,
            path=path,
            found=f"reserved gene coverage columns {conflicts!r}",
            expected="no source columns named gene_coverage_base or gene_coverage_current when adding gene coverage",
        )
    coverage = [
        panel.coverage.get((str(identifier), str(name))) if kind == _GENE_EXPRESSION else None
        for identifier, name, kind in zip(var["gene_ids"], var.index, var["feature_types"], strict=True)
    ]
    dtype = pd.ArrowDtype(pa.uint64())
    var["gene_coverage_base"] = pd.Series(
        [entry.base if entry is not None else None for entry in coverage], index=var.index, dtype=dtype
    )
    var["gene_coverage_current"] = pd.Series(
        [entry.current if entry is not None else None for entry in coverage], index=var.index, dtype=dtype
    )


def _scale_proteins(
    matrix: sparse.csr_array, is_protein: NDArray[np.bool_], factor: int, path: Path, context: ReaderErrorContext
) -> None:
    """Convert scaled counts to mean stain intensity in the owned CSR array.

    The mask indexes selected feature columns. Only stored protein entries
    need division. Widen the data buffer when the integer divisor would
    round in the current dtype and reject a divisor that even float64
    cannot represent exactly.
    """
    entries = is_protein[matrix.indices]
    if int(matrix.dtype.type(factor)) != factor:
        if int(float(factor)) != factor:
            raise ReaderFormatError(
                context=context,
                path=path,
                found=f"protein_scaling_factor {factor}",
                expected="an integer divisor exactly representable in float64",
            )
        matrix.data = matrix.data.astype(np.float64)

    matrix.data[entries] /= float(factor)


def read_counts(
    source: CountSource,
    feature_types: FeatureSelection,
    panel: ProteinPanel | None,
    *,
    context: ReaderErrorContext,
    gene_panel: GenePanel | None = None,
) -> Counts:
    """Select features in matrix order and scale only the protein entries.

    The full feature and barcode indexes remain available for transcript
    validation. A divisor that needs float64 widens the entire CSR array.

    Raises
    ------
    ReaderFormatError
        If feature names or barcodes repeat, count values are malformed,
        an explicit feature type is absent, protein is selected
        without a valid HDF5 factor and metric, a supplied panel omits a protein,
        or source columns conflict with the added panel annotations.
    """
    matrix, source_obs, source_var = _read_matrix(source, context)
    path = _source_path(source)
    axes = _axes(source_var.index, source_obs.index, source, context)

    types = source_var["feature_types"].to_numpy(dtype=np.str_)
    selected = np.isin(types, _selected_types(tuple(dict.fromkeys(types)), feature_types, path, context))
    if not selected.all():
        matrix = matrix[:, selected]
    var = source_var.loc[selected]
    selected_types = types[selected]

    coverage_panel = (
        gene_panel
        if gene_panel is not None and gene_panel.coverage and (selected_types == _GENE_EXPRESSION).any()
        else None
    )
    # Additional HDF5 feature datasets become var columns under their stored names.
    var.columns = sanitize_column_names(
        list(var.columns),
        source="xenium: the cell-feature matrix features",
        reserved=(*_VAR_COLUMNS, *_GENE_COVERAGE_COLUMNS) if coverage_panel is not None else _VAR_COLUMNS,
    )
    if coverage_panel is not None:
        _gene_annotations(var, coverage_panel, path, context)

    protein: dict[str, JsonValue] | None = None
    is_protein = selected_types == _PROTEIN_EXPRESSION
    if is_protein.any():
        factor = _protein_scaling(source, context)
        _scale_proteins(matrix, is_protein, factor, path, context)
        protein = {"scaling_factor": factor, "metric": _PROTEIN_METRIC}
        if panel is not None:
            _protein_annotations(var, is_protein, panel, path, context)

    return Counts(matrix, axes, pd.Index(source_var["gene_ids"]), var, protein)


def _mtx_feature_index(
    features: MtxMember, barcodes: MtxMember, context: ReaderErrorContext
) -> tuple[pd.Index, pd.Index]:
    """Project the feature symbols and barcodes needed by a transcript-only read."""
    names = read_10x_mtx_fields(features, {"symbol": 1}, context=context)
    ids = read_10x_mtx_fields(barcodes, {"barcode": 0}, context=context)
    return pd.Index(names["symbol"].array, dtype="str"), pd.Index(ids["barcode"].array, dtype="str")


def read_feature_index(source: CountSource, *, context: ReaderErrorContext) -> FeatureIndex:
    """Read feature names and barcodes without the matrix values.

    Return both complete axes for lazy transcript validation. For an
    archived MEX, read the feature and barcode members before removing
    the temporary directory.
    """
    if isinstance(source, H5Counts):
        names, barcodes = read_10x_h5_axes(source.file, context=context)
    elif isinstance(source, MtxFiles):
        names, barcodes = _mtx_feature_index(source.features, source.barcodes, context)
    else:
        with TemporaryDirectory(prefix="xenium-mtx-") as temporary:
            directory = _extract_archive(source.file, Path(temporary), context=context, metadata_only=True)
            names, barcodes = _mtx_feature_index(
                MtxMember(require_file(directory / "features.tsv.gz", context=context), compressed=True),
                MtxMember(require_file(directory / "barcodes.tsv.gz", context=context), compressed=True),
                context,
            )
    return _axes(names, barcodes, source, context)
