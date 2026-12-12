"""Construct one projected, path-backed CosMx transcript points element.

``<prefix>_tx_file.csv`` holds one record per decoded transcript, each on one
physical line. Points are placed at the global pixel position
(``x_global_px``, ``y_global_px``); the local position, ``fov``, ``cell_ID``
(0 for unassigned transcripts), ``target`` and the optional ``z``, ``CellComp``
and ``cell`` fields are annotations. Construction reads only the header; every
partition is parsed and validated when computed.

Plain CSV is split by the shared CSV block reader into newline-delimited byte
blocks of about 8 MiB, its default.

Gzip sources (``.csv.gz``) are read member by member. AtoMx writes
concatenated, independently compressed members, each ending at a record
boundary. Each member must be nonempty and end in a newline. The first
may hold only the header or the header and rows::

    byte 0                                                            EOF
    | member: header [+ rows] | member: rows | member: rows | ... |
    |<----- range 0 (8 MiB) ----->|<----- range 1 ----->|<- range 2 ->|

One task owns the members that start in its compressed range, including the
whole member crossing its end, so a range wholly inside a member yields an
empty partition. Each task continues from the exact end offset that its
predecessor verified, never scanning for a gzip magic number, and checks every
member's deflate stream, CRC and size trailer; corrupt or trailing data fails.
Source decoding is therefore sequential. A single-stream gzip file is one
member and forms one nonempty partition with all its rows.

Coordinate systems: ``global_pixels`` (identity) without ``pixel_size_um``, or
``global`` (scale to micrometres) with it, and every placed FOV's local pixel frame
``fov_<n>_pixels`` through the inverse of its placement.

References
----------
https://nanostring-biostats.github.io/CosMx-Analysis-Scratch-Space/posts/flat-file-exports/flat-files-compare.html
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, BinaryIO

import dask.dataframe as dd
import numpy as np
import pandas as pd
from dask import delayed
from spatialdata.models import PointsModel
from spatialdata.transformations import Identity, Scale

from spatialdata_io.readers._utils.csv.blocks import read_csv_blocks
from spatialdata_io.readers._utils.csv.records import parse_csv_records
from spatialdata_io.readers._utils.errors import ReaderErrorContext, add_reader_context
from spatialdata_io.readers._utils.points import categorize_features, suppress_points_index_warning
from spatialdata_io.readers.cosmx._schemas import (
    CELL,
    CELL_ID,
    COUNTS,
    FOV,
    TRANSCRIPTS,
    schema_error,
    validate_events,
)
from spatialdata_io.readers.cosmx._transforms import fov_frame, global_frame

if TYPE_CHECKING:
    from collections.abc import Mapping

    from dask.delayed import Delayed
    from spatialdata.transformations import BaseTransformation

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.cosmx._layout import ProjectedCsv
    from spatialdata_io.readers.cosmx._tables import CellMetadata
    from spatialdata_io.readers.cosmx._transforms import Placement

_GZIP_RANGE_BYTES = 8 * 1024 * 1024
_READ_BYTES = 1024 * 1024
_CONTEXT = ReaderErrorContext("cosmx", TRANSCRIPTS)


@dataclass(frozen=True, slots=True)
class Assignments:
    """Immutable, ordered cell and target indexes shared across event partitions."""

    keys: pd.MultiIndex
    vendor_ids: pd.Index | None
    features: pd.Index


def assignment_index(metadata: CellMetadata, features: tuple[str, ...]) -> Assignments:
    """Detach immutable graph inputs from future changes to the caller's table."""
    vendor = pd.Index(metadata.obs[CELL].array.copy()) if CELL in metadata.obs else None
    return Assignments(metadata.keys, vendor, pd.Index(features))


def _events(frame: pd.DataFrame, *, owners: Assignments, path: ArtifactFile) -> pd.DataFrame:
    """Check each positive assignment against its FOV, cell ID and any shared vendor ID.

    The check runs independently on each partition. Zero IDs remain
    unassigned. Targets must belong to the complete count header, even
    for unassigned events. Global pixels become XY coordinates and local
    pixels remain annotations.
    """
    validate_events(frame, path)
    assigned = frame[CELL_ID].ne(0)
    pairs = pd.MultiIndex.from_arrays([frame.loc[assigned, FOV].array, frame.loc[assigned, CELL_ID].array])
    indexer = owners.keys.get_indexer(pairs)
    if (indexer < 0).any():
        pair = pairs[int(np.argmax(indexer < 0))]
        raise schema_error(
            path,
            TRANSCRIPTS,
            found=f"unknown owner {pair}",
            expected="a metadata (fov, cell_ID) pair or cell_ID zero",
        )

    if owners.vendor_ids is not None and CELL in frame:
        actual = pd.Index(frame.loc[assigned, CELL].array)
        mismatch = actual != owners.vendor_ids.take(indexer)
        if mismatch.any():
            pair = pairs[int(np.argmax(mismatch))]
            raise schema_error(
                path,
                TRANSCRIPTS,
                found=f"conflicting cell for {pair}",
                expected="the literal vendor cell from metadata",
            )

    categories = categorize_features(frame["target"], owners.features)
    if categories is None:
        raise schema_error(
            path, TRANSCRIPTS, found="missing or unknown targets", expected="targets from the count vocabulary"
        )
    frame["target"] = categories

    # PointsModel needs native NumPy XY. Keep local positions as Arrow annotations.
    for name in ("x_global_px", "y_global_px"):
        frame[name] = frame[name].to_numpy(dtype=np.float64)
    return frame.rename(
        columns={"x_global_px": "x", "y_global_px": "y", "x_local_px": "x_local", "y_local_px": "y_local", "z": "z_raw"}
    )


def _decode_member(
    handle: BinaryIO, offset: int, path: ArtifactFile, payload: bytearray, pending: bytes
) -> tuple[int, bytes]:
    """Verify one complete gzip member and retain read-ahead bytes for the next member.

    Start at the verified compressed offset. The handle can already be
    ahead by the length of ``pending``. Return the next exact offset and
    unused compressed bytes. Reject empty members and missing final newlines.
    """
    # Reuse bounded compressed read-ahead across members within the same owned task.
    handle.seek(offset + len(pending))
    decoder = zlib.decompressobj(31)
    member_start = len(payload)

    while not decoder.eof:
        chunk = pending or handle.read(_READ_BYTES)
        if not chunk:
            raise schema_error(
                path, TRANSCRIPTS, found=f"corrupt gzip member at byte {offset}", expected="complete members"
            )
        try:
            decoded = decoder.decompress(chunk, _READ_BYTES)
        except zlib.error as error:
            raise schema_error(
                path, TRANSCRIPTS, found=f"corrupt gzip member at byte {offset}: {error}", expected="complete members"
            ) from error
        payload.extend(decoded)
        pending = decoder.unconsumed_tail

    if len(payload) == member_start or not payload.endswith(b"\n"):
        raise schema_error(
            path,
            TRANSCRIPTS,
            found=f"gzip member at byte {offset} ending inside a record",
            expected="record-aligned members",
        )

    return handle.tell() - len(decoder.unused_data), decoder.unused_data


def _gzip_range(
    projection: ProjectedCsv, cursor: tuple[int, int], *, stop: int
) -> tuple[tuple[int, int], pd.DataFrame]:
    """Read contiguously from the predecessor's verified boundary, never resynchronizing.

    The cursor carries the next compressed offset and the next transcript row.
    A member crossing several ranges belongs wholly to its first task;
    those subsequent ranges return empty partitions.
    """
    offset, first_row = cursor
    payload = bytearray()
    pending = b""
    path = projection.path
    try:
        with path.open("rb") as handle:
            while offset < stop:
                offset, pending = _decode_member(handle, offset, path, payload, pending)
    except OSError as error:
        add_reader_context(error, context=_CONTEXT, path=path)
        raise

    if cursor[0] == 0:
        del payload[: payload.find(b"\n") + 1]

    block = parse_csv_records(payload, header=projection.names, schema=projection.types, context=_CONTEXT, path=path)
    next_row = first_row + len(block)
    block.index = pd.RangeIndex(first_row, next_row)
    return (offset, next_row), block


def _frame(projection: ProjectedCsv, meta: pd.DataFrame) -> dd.DataFrame:
    """Return one partition per plain-CSV block or compressed member range."""
    path = projection.path
    if not projection.compressed:
        return read_csv_blocks(path, header=projection.names, schema=projection.types, context=_CONTEXT)
    try:
        size = path.stat().st_size
    except OSError as error:
        add_reader_context(error, context=_CONTEXT, path=path)
        raise
    cursor: tuple[int, int] | Delayed = (0, 0)
    partitions: list[Delayed] = []
    for start in range(0, size, _GZIP_RANGE_BYTES):
        task = delayed(_gzip_range, nout=2)(projection, cursor, stop=min(start + _GZIP_RANGE_BYTES, size))
        cursor, partition = task
        partitions.append(partition)
    return dd.from_delayed(partitions, meta=meta)


def read_transcripts(
    source: ProjectedCsv,
    *,
    owners: Assignments,
    count_path: ArtifactFile,
    placements: Mapping[int, Placement],
    pixel_size_um: float | None = None,
) -> dd.DataFrame:
    """Return lazy global XY points with local frames for placed FOVs.

    Records must each occupy one physical line. Values are validated when their
    partition is computed.
    """
    path = source.path
    raw = source.types.empty_table().to_pandas(types_mapper=pd.ArrowDtype)
    meta = _events(raw.copy(), owners=owners, path=path)
    frame = _frame(source, raw).map_partitions(_events, owners=owners, path=path, meta=meta)
    if not frame["target"].cat.known:
        raise schema_error(
            count_path,
            COUNTS,
            found="a target name reserved by Dask for unknown categories",
            expected="a known categorical vocabulary for lazy transcripts",
        )

    transformations: dict[str, BaseTransformation] = {
        global_frame(pixel_size_um): (
            Identity() if pixel_size_um is None else Scale([pixel_size_um, pixel_size_um], axes=("x", "y"))
        )
    }
    transformations.update({fov_frame(fov): placement.global_to_local() for fov, placement in placements.items()})
    # Partitions are deliberately unsorted. Known target categories and
    # sort=False avoid the public model's eager category and index scans.
    with suppress_points_index_warning():
        return PointsModel.parse(
            frame, coordinates={"x": "x", "y": "y"}, feature_key="target", transformations=transformations, sort=False
        )
