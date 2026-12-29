"""Read sparse integer Matrix Market records and literal 10x MEX annotation fields."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
from scipy import sparse

from spatialdata_io.readers._utils.csv.streams import open_binary_stream, open_csv_stream
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, reading
from spatialdata_io.readers._utils.table.annotations import reject_nul
from spatialdata_io.readers._utils.table.counts import finalize_count_arrays
from spatialdata_io.readers._utils.table.sparse import as_csr_array

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from pathlib import Path
    from typing import BinaryIO

    from numpy.typing import NDArray

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile


@dataclass(frozen=True, slots=True)
class MtxMember:
    """A validated MEX file and the compression declared by its source name."""

    file: ArtifactFile
    compressed: bool
    archive_member: Path | None = None

    @property
    def source_path(self) -> Path:
        """Identify extracted members by their name inside the original archive."""
        return self.archive_member or self.file


@dataclass(frozen=True, slots=True)
class MtxFiles:
    """Validated matrix, barcode and feature members in one 10x MEX family."""

    matrix: MtxMember
    barcodes: MtxMember
    features: MtxMember
    legacy: bool = False


def read_10x_mtx_fields(member: MtxMember, fields: Mapping[str, int], /) -> pd.DataFrame:
    """Read named projections of zero-based fields in a headerless MEX annotation TSV.

    Projected fields must be NUL-free UTF-8. Preserve their literal spelling
    and return Arrow-backed columns in the requested order.
    """
    types = {f"f{i}": pa.large_string() for i in fields.values()}
    try:
        with open_csv_stream(member.file, compressed=member.compressed) as stream:
            if stream.peek(1):
                table = pacsv.read_csv(
                    stream,
                    read_options=pacsv.ReadOptions(autogenerate_column_names=True),
                    parse_options=pacsv.ParseOptions(delimiter="\t", quote_char=False),
                    convert_options=pacsv.ConvertOptions(
                        column_types=types, include_columns=list(types), null_values=[], strings_can_be_null=False
                    ),
                )
            else:
                table = pa.schema(types).empty_table()
    except pa.ArrowKeyError as error:
        message = f"Expected MEX annotation fields {dict(fields)}. Found {error!s}."
        raise ReaderFormatError(message) from error

    for name, column in zip(fields, table.columns, strict=True):
        reject_nul(column, name)
    return table.rename_columns(list(fields)).to_pandas(types_mapper=pd.ArrowDtype)


_BLOCK_BYTES = 4 * 1024 * 1024
_COORDINATE_FIELDS = 3
_DECIMAL_BYTES = b"0123456789- \r\n"


def _records(block: bytes) -> bytes:
    """Adapt Matrix Market whitespace, comments and decimal signs to Arrow's single delimiter."""
    if b"\t" in block:
        block = block.replace(b"\t", b" ")
    if b"%" in block:
        block = re.sub(rb"(?m)^ *%[^\n]*", b"", block)
    if b"+" in block:
        block = re.sub(rb"(?<!\S)\+(?=[0-9])", b"", block)
    if block.translate(None, _DECIMAL_BYTES):
        message = "Matrix Market records require decimal integer fields"
        raise ValueError(message)
    if b"  " in block:
        block = re.sub(rb" {2,}", b" ", block)
    if block.startswith(b" ") or block.endswith(b" ") or b"\n " in block or b" \n" in block or b" \r" in block:
        block = block.replace(b"\n ", b"\n").replace(b" \n", b"\n").replace(b" \r", b"\r").strip(b" ")
    return block


def _blocks(stream: BinaryIO) -> Iterator[bytes]:
    """Keep complete lines together, retaining at most two source blocks per read."""
    while block := stream.read(_BLOCK_BYTES):
        if not block.endswith(b"\n"):
            partial = len(block) - block.rfind(b"\n") - 1
            tail = stream.readline(_BLOCK_BYTES - partial + 1)
            if partial + len(tail) > _BLOCK_BYTES:
                message = "Matrix Market record exceeds the source block limit"
                raise ValueError(message)
            block += tail
        records = _records(block)
        if records and not records.isspace():
            yield records


def _dimensions(stream: BinaryIO) -> tuple[int, int, int]:
    """Read the first uncommented size record as feature, barcode and entry counts."""
    while line := stream.readline(_BLOCK_BYTES):
        if len(line) == _BLOCK_BYTES and not line.endswith(b"\n"):
            message = "Matrix Market size or comment line exceeds the source block limit"
            raise ValueError(message)
        fields = line.split()
        if fields and not fields[0].startswith(b"%"):
            if len(fields) == _COORDINATE_FIELDS and all(field.removeprefix(b"+").isdigit() for field in fields):
                return int(fields[0]), int(fields[1]), int(fields[2])
            break
    message = "expected three nonnegative integer Matrix Market dimensions"
    raise ValueError(message)


def _coordinates(
    stream: BinaryIO, shape: tuple[int, int], entries: int
) -> tuple[NDArray[np.int32 | np.int64], NDArray[np.int32 | np.int64], NDArray[np.int64]] | None:
    """Read one-based feature and barcode coordinates and their integer counts.

    Keep each column in source order. The returned arrays view independent
    buffers that grow with actual records, so a false entry count cannot
    trigger an allocation of that size. Return ``None`` for zero records.
    """
    index_dtype = np.dtype(np.int32 if max(shape) <= np.iinfo(np.int32).max else np.int64)
    index = pa.from_numpy_dtype(index_dtype)
    types = {"feature": index, "barcode": index, "count": pa.int64()}
    read = pacsv.ReadOptions(column_names=list(types))
    parse = pacsv.ParseOptions(delimiter=" ", quote_char=False)
    convert = pacsv.ConvertOptions(
        column_types=types, include_columns=list(types), null_values=[], strings_can_be_null=False
    )

    feature_bytes, barcode_bytes, count_bytes = bytearray(), bytearray(), bytearray()
    seen = 0
    for block in _blocks(stream):
        table = pacsv.read_csv(pa.py_buffer(block), read_options=read, parse_options=parse, convert_options=convert)
        seen += table.num_rows
        if seen > entries:
            message = f"Matrix Market declares {entries} records but contains more"
            raise ValueError(message)

        # Grow storage from parsed records so Arrow buffers stay bounded by
        # the source block size. NumPy can view the accumulated native values.
        for buffer, column in zip((feature_bytes, barcode_bytes, count_bytes), table.columns, strict=True):
            for chunk in column.chunks:
                buffer.extend(memoryview(chunk.to_numpy()).cast("B"))

    if seen != entries:
        message = f"expected {entries} Matrix Market records, found {seen}"
        raise ValueError(message)
    if not seen:
        return None

    return (
        np.frombuffer(feature_bytes, dtype=index_dtype),
        np.frombuffer(barcode_bytes, dtype=index_dtype),
        np.frombuffer(count_bytes, dtype=np.int64),
    )


def _mtx_counts(member: MtxMember, shape: tuple[int, int]) -> sparse.csr_array:
    """Read a feature-by-barcode Matrix Market file as barcode-by-feature CSR.

    Check one-based coordinates against the annotation lengths before
    changing the origin. Symmetric storage contributes each off-diagonal
    count twice, once on each side. Sum repeated coordinates exactly before
    choosing the output floating-point dtype.
    """
    path = member.file
    with open_binary_stream(path, compressed=member.compressed) as stream:
        banner = stream.readline(_BLOCK_BYTES)
        header = banner.lower().split()
        if (
            not banner.endswith(b"\n")
            or header[:-1] != [b"%%matrixmarket", b"matrix", b"coordinate", b"integer"]
            or header[-1:] not in ([b"general"], [b"symmetric"])
        ):
            message = (
                f"Expected an integer coordinate matrix with general or symmetric storage. "
                f"Found MatrixMarket header {banner[:128]!r}."
            )
            raise ReaderFormatError(message)

        features, barcodes, entries = _dimensions(stream)
        symmetric = header[-1] == b"symmetric"
        if (features, barcodes) != shape or (symmetric and features != barcodes):
            message = f"Matrix Market dimensions {(features, barcodes)} do not match annotations {shape} or symmetry"
            raise ValueError(message)
        coordinates = _coordinates(stream, shape, entries)

    if coordinates is None:
        return sparse.csr_array((barcodes, features), dtype=np.float32)

    row, column, data = coordinates
    if row.min() < 1 or row.max() > features or column.min() < 1 or column.max() > barcodes:
        message = "Matrix Market coordinates outside the declared matrix dimensions"
        raise ValueError(message)
    if data.min() < 0:
        message = "negative MatrixMarket count"
        raise ValueError(message)

    if symmetric:
        if (row < column).any():
            message = "symmetric Matrix Market records must occupy the lower triangle"
            raise ValueError(message)

        off_diagonal = row != column
        row, column = np.concatenate((row, column[off_diagonal])), np.concatenate((column, row[off_diagonal]))
        data = np.concatenate((data, data[off_diagonal]))

    # Transpose by exchanging the two coordinate arrays as they become zero-based.
    source = sparse.coo_array((data, (column - 1, row - 1)), shape=(barcodes, features))
    # SciPy's native conversion sums duplicate coordinates in the input dtype.
    # Use it when even concentrating all contributions in one cell is safe.
    counts = source.tocsr() if int(data.max()) * entries <= np.iinfo(np.int64).max else as_csr_array(source)
    return finalize_count_arrays((counts,))[0]


def read_10x_mtx(files: MtxFiles, /) -> tuple[sparse.csr_array, pd.DataFrame, pd.DataFrame]:
    """Read an explicit 10x MEX triplet as CSR counts, barcode and feature annotations.

    The first two legacy feature fields are the ID and symbol. Modern MEX
    additionally supplies the feature type. Repeated matrix coordinates are
    additive and feature symbols and barcodes are decoded literally in source
    order. All streams close before the owned result is returned.
    """
    with reading(SourceIdentity("10x", "MEX barcodes"), files.barcodes.source_path):
        barcodes = read_10x_mtx_fields(files.barcodes, {"barcode": 0})
    fields = {"gene_ids": 0, "symbol": 1}
    if not files.legacy:
        fields["feature_types"] = 2
    with reading(SourceIdentity("10x", "MEX features"), files.features.source_path):
        var = read_10x_mtx_fields(files.features, fields)

    with reading(SourceIdentity("10x", "MEX matrix"), files.matrix.source_path):
        try:
            counts = _mtx_counts(files.matrix, (len(var), len(barcodes)))
        except ReaderFormatError:
            raise
        except (ValueError, OverflowError) as error:
            message = (
                f"Expected a well-formed 10x integer coordinate matrix aligned to the annotation TSVs. Found {error!s}."
            )
            raise ReaderFormatError(message) from error

    # Use the same Arrow-backed string indexes as HDF5 for count axes and
    # transcript feature categories. Other annotation columns retain their Arrow types.
    dtype = pd.StringDtype(storage="pyarrow")
    obs = pd.DataFrame(index=pd.Index(barcodes["barcode"].array, dtype=dtype))
    var.index = pd.Index(var.pop("symbol").array, dtype=dtype)
    return counts, obs, var
