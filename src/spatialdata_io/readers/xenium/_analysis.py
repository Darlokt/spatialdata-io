"""Read opt-in Xenium secondary analysis aligned to the cells by exact barcode.

XOA writes an extracted ``analysis/`` directory (1.0.x) or ``analysis.tar.gz``
(1.9+) with one schema from XOA 1.0.2 to 4.0:

- ``clustering/<method>/clusters.csv``: ``Barcode,Cluster`` with positive
  integer clusters, becoming the categorical observation column ``<method>``
  whose text categories (``"1"``, ``"2"``, ...) follow numeric order, as
  scanpy clusterings do;
- ``pca/<method>/projection.csv`` and ``umap/<method>/projection.csv``:
  ``Barcode,PC-1..`` or ``Barcode,UMAP-1..``, becoming float64
  ``obsm["pca_<method>"]`` and ``obsm["umap_<method>"]``.

10x omits cells it filtered before clustering; they become missing values.
Each kind and method must name exactly one CSV. Methods are compared ignoring
letter case, as SpatialData compares annotation names. Supplied
``diffexp/<method>/differential_expression.csv`` reports keep their feature
subsets and column order in ``uns["diffexp"][method]``. PCA loadings and
protein z-score summaries stay unread.

References
----------
- `10x Genomics, Understanding Xenium outputs
  <https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/xoa-output-understanding-outputs>`_
"""

from __future__ import annotations

import gzip
import re
import tarfile
import zlib
from contextlib import closing
from dataclasses import dataclass, replace
from io import RawIOBase
from pathlib import PurePosixPath

# Typeshed omits the specific header errors distinguished by TarFile.next().
from tarfile import (
    InvalidHeaderError,  # pyrefly: ignore[missing-module-attribute]
    ReadError,
    TruncatedHeaderError,  # pyrefly: ignore[missing-module-attribute]
)
from typing import TYPE_CHECKING, override

import numpy as np
import pandas as pd
import pyarrow.csv as pacsv

from spatialdata_io.readers._utils.csv.header import csv_errors, csv_header
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.table.annotations import prepare_anndata_dataframe
from spatialdata_io.readers.xenium._layout import AnalysisDirectory
from spatialdata_io.readers.xenium._schemas import BARCODE, CLUSTER, analysis_schema, arrow_series, validate_report

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path
    from typing import IO

    import pyarrow as pa
    from numpy.typing import NDArray

    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers.xenium._layout import AnalysisSource
    from spatialdata_io.readers.xenium._schemas import AnalysisKind

_MEMBER = re.compile(
    r"(?:analysis/)?(?P<kind>[a-z]+)/(?P<method>[^/]+)/(?P<file>clusters|projection|differential_expression)\.csv"
)
_FILES: dict[AnalysisKind, str] = {
    "clustering": "clusters",
    "pca": "projection",
    "umap": "projection",
    "diffexp": "differential_expression",
}


@dataclass(frozen=True, slots=True)
class Analysis:
    """Barcode-aligned clusterings and projections, plus reports in supplied feature order."""

    clusters: dict[str, pd.Categorical]
    projections: dict[str, NDArray[np.float64]]
    diffexp: dict[str, pd.DataFrame]


class _AnalysisCSV(RawIOBase):
    """Replay a validated header in memory before borrowing the remaining source bytes."""

    def __init__(self, header: tuple[str, ...], source: IO[bytes]) -> None:
        """Prepare the expected header bytes and borrow the stream at its first data row."""
        self._prefix = (",".join(header) + "\n").encode()
        self._source = source

    @override
    def readable(self) -> bool:
        """Allow Arrow to consume the buffered header and remaining payload."""
        return True

    @override
    def read(self, size: int = -1, /) -> bytes:
        """Read at most the requested number of bytes in source order."""
        if not self._prefix:
            return self._source.read(size)
        if size < 0:
            prefix, self._prefix = self._prefix, b""
            return prefix + self._source.read(size)
        prefix, self._prefix = self._prefix[:size], self._prefix[size:]
        return prefix if len(prefix) == size else prefix + self._source.read(size - len(prefix))


class _AnalysisMember(tarfile.TarInfo):
    """Report a damaged member header even after earlier headers were read."""

    @classmethod
    @override
    def fromtarfile(cls, tarfile: tarfile.TarFile) -> _AnalysisMember:
        """Prevent archive iteration from treating a damaged header as the end."""
        try:
            return super().fromtarfile(tarfile)
        except (InvalidHeaderError, TruncatedHeaderError) as error:
            raise ReadError(str(error)) from error


def _identity(
    name: str, seen: set[tuple[AnalysisKind, str]], path: Path, context: ReaderErrorContext
) -> tuple[AnalysisKind, str] | None:
    """Identify a supported CSV and reject repeated kind and method pairs, ignoring case."""
    match = _MEMBER.fullmatch(name)
    if match is None:
        return None
    kind = match["kind"]
    if kind not in ("clustering", "pca", "umap", "diffexp") or match["file"] != _FILES[kind]:
        return None
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", match["method"]) or match["method"] in {".", ".."}:
        if kind != "diffexp":
            return None
        raise ReaderFormatError(
            context=context,
            path=path,
            found=name,
            expected="an analysis method containing letters, digits, underscores, hyphens or periods",
        )
    identity = kind, match["method"]
    folded = kind, match["method"].lower()
    if folded in seen:
        raise ReaderFormatError(
            context=context,
            path=path,
            found=f"repeated analysis identity {identity!r}",
            expected="one CSV per kind and method, ignoring letter case",
        )
    seen.add(folded)
    return identity


def _members(
    source: AnalysisSource, context: ReaderErrorContext
) -> Generator[tuple[int, AnalysisKind, str, IO[bytes], Path]]:
    """Yield one borrowed CSV stream at a time with its alphabetical path order.

    Each stream closes when iteration resumes. Archive members are read in
    physical order to avoid repeated decompression.
    """
    seen: set[tuple[AnalysisKind, str]] = set()
    if isinstance(source, AnalysisDirectory):
        files: list[tuple[AnalysisKind, str, Path]] = []
        for relative, path in source.files:
            identity = _identity(relative.as_posix(), seen, path, context)
            if identity is not None:
                files.append((*identity, path))
        for order, (kind, method, path) in enumerate(files):
            with path.open("rb") as handle:
                yield order, kind, method, handle, path
        return
    try:
        with tarfile.open(source.file, "r:gz", tarinfo=_AnalysisMember) as archive:
            members: list[tuple[int, AnalysisKind, str, tarfile.TarInfo]] = []
            ordered = sorted((member for member in archive if member.isfile()), key=lambda member: member.name)
            for order, member in enumerate(ordered):
                identity = _identity(str(PurePosixPath(member.name)), seen, source.file, context)
                if identity is not None:
                    members.append((order, *identity, member))

            # Parse in physical order. The gzip stream needs one rewind after preflight;
            # the saved order determines the returned annotations.
            for order, kind, method, member in sorted(members, key=lambda item: item[3].offset):
                member_handle = archive.extractfile(member)
                if member_handle is None:  # pragma: no cover - isfile() members always have a payload
                    raise ReaderFormatError(
                        context=context,
                        path=source.file,
                        found=f"{member.name} without payload",
                        expected="a regular CSV",
                    )
                with member_handle:
                    yield order, kind, method, member_handle, source.file
    except (tarfile.TarError, gzip.BadGzipFile, EOFError, zlib.error) as error:
        raise ReaderFormatError(
            context=context,
            path=source.file,
            found=f"malformed analysis archive ({error})",
            expected="a gzip tar archive",
        ) from error


def _table(
    handle: IO[bytes], header: tuple[str, ...], schema: pa.Schema, path: Path, context: ReaderErrorContext
) -> pa.Table:
    """Parse a borrowed CSV stream with text barcodes and typed values."""
    # Keep Arrow's header-only, record numbering and first-record BOM semantics
    # without seeking backwards in a compressed archive.
    with _AnalysisCSV(header, handle) as stream, csv_errors(context=context, path=path):
        return pacsv.read_csv(
            stream,
            read_options=pacsv.ReadOptions(use_threads=False),
            convert_options=pacsv.ConvertOptions(
                column_types=schema,
                include_columns=schema.names,
                null_values=[],
                strings_can_be_null=False,
            ),
        )


def _rows(table: pa.Table, barcodes: pd.Index, path: Path, context: ReaderErrorContext) -> NDArray[np.intp]:
    """Return the cell row of every record; barcodes must be unique and known."""
    rows = barcodes.get_indexer(pd.Index(arrow_series(table[BARCODE])))
    if (rows < 0).any() or not pd.Index(rows).is_unique:
        raise ReaderFormatError(
            context=context, path=path, found="unknown or repeated barcodes", expected="unique barcodes of known cells"
        )
    return rows


def _clusters(table: pa.Table, barcodes: pd.Index, path: Path, context: ReaderErrorContext) -> pd.Categorical:
    """Align positive cluster labels to matrix barcodes and mark absent analysis rows as missing."""
    values = table[CLUSTER].to_numpy()
    if (values == 0).any():
        raise ReaderFormatError(
            context=context, path=path, found="nonpositive clusters", expected="positive integer clusters"
        )

    categories = np.unique(values)
    codes = np.full(len(barcodes), -1, dtype=np.int64)
    codes[_rows(table, barcodes, path, context)] = np.searchsorted(categories, values)
    return pd.Categorical.from_codes(codes, categories=pd.Index(categories.astype(np.str_), dtype="str"))


def _projection(
    table: pa.Table, header: tuple[str, ...], barcodes: pd.Index, path: Path, context: ReaderErrorContext
) -> NDArray[np.float64]:
    """Align finite component vectors to matrix barcodes, filling absent rows with NaN."""
    # AnnData stores the projection as one NumPy obsm array.
    values = np.column_stack([table[name].to_numpy() for name in header[1:]])
    if not np.isfinite(values).all():
        raise ReaderFormatError(
            context=context, path=path, found="nonfinite projections", expected="finite projections"
        )

    matrix = np.full((len(barcodes), len(header) - 1), np.nan)
    matrix[_rows(table, barcodes, path, context)] = values
    return matrix


def read_analysis(
    source: AnalysisSource, barcodes: pd.Index, feature_ids: pd.Index, *, context: ReaderErrorContext
) -> Analysis:
    """Align cell annotations to barcodes and retain supplied differential-expression reports.

    Raises
    ------
    ReaderFormatError
        If the archive is malformed or a CSV has an unexpected header,
        malformed or nonfinite values, nonpositive clusters, unknown or
        repeated barcodes, or multiple CSVs for the same kind and method.
    """
    clusters: dict[int, tuple[str, pd.Categorical]] = {}
    projections: dict[int, tuple[str, NDArray[np.float64]]] = {}
    reports: dict[int, tuple[str, pd.DataFrame]] = {}
    with closing(_members(source, context)) as members:
        for order, kind, method, handle, path in members:
            member_context = replace(context, artifact=f"analysis {kind}/{method}/{_FILES[kind]}.csv")
            header = csv_header(path, context=member_context, source=handle)
            columns = analysis_schema(header, kind, path=path, context=member_context)
            table = _table(handle, header, columns, path, member_context)
            if kind == "diffexp":
                validate_report(table, feature_ids, path=path, context=member_context)
                report = table.to_pandas(types_mapper=pd.ArrowDtype).set_index("Feature ID")
                prepare_anndata_dataframe(report, context=member_context)
                reports[order] = (method, report)
            elif kind == "clustering":
                clusters[order] = (method, _clusters(table, barcodes, path, context))
            else:
                projections[order] = (f"{kind}_{method}", _projection(table, header, barcodes, path, context))
    return Analysis(
        dict(clusters[order] for order in sorted(clusters)),
        dict(projections[order] for order in sorted(projections)),
        dict(reports[order] for order in sorted(reports)),
    )
