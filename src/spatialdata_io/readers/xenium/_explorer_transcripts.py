"""Read level-zero Xenium Explorer events in declared grid order.

Explorer provides neither cell assignments nor the nucleus overlap flag.
The ZIP owns its own gene, codeword and acquisition vocabularies. Only
declarations are inspected eagerly. Each task reopens its archive and
decodes consecutive chunk-aligned slices, preserving all quality scores.

References
----------
- `10x Genomics, Xenium Zarr outputs
  <https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/advanced/xoa-output-zarr>`_
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from json import JSONDecodeError
from typing import TYPE_CHECKING, cast
from zipfile import BadZipFile, ZipFile

import dask
import dask.dataframe as dd
import numpy as np
import pandas as pd
import pyarrow as pa
import zarr
from spatialdata.transformations import Identity
from zarr.errors import GroupNotFoundError, MetadataValidationError
from zarr.storage import ZipStore

from spatialdata_io.readers._explorer.version import format_version
from spatialdata_io.readers._utils.errors import ReaderFormatError, reading
from spatialdata_io.readers._utils.metadata.json import parse_json_object
from spatialdata_io.readers._utils.points import parse_transcript_points
from spatialdata_io.readers.xenium._schemas import EXPLORER_ARRAYS

if TYPE_CHECKING:
    from zarr.core.metadata import ArrayMetadata

    from spatialdata_io.readers._utils.errors import SourceIdentity
    from spatialdata_io.readers._utils.metadata.json import JsonValue
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_TARGET_BYTES = 16 * 1024**2
_MAX_ROW_BYTES = sum(width * max(np.dtype(t).itemsize for t in types) for width, types in EXPLORER_ARRAYS.values())


@dataclass(frozen=True, slots=True)
class _Archive:
    path: ArtifactFile
    context: SourceIdentity
    genes: pd.Index
    fovs: pa.Array
    mapping: pa.Array


@dataclass(frozen=True, slots=True)
class _Slice:
    key: str
    start: int
    stop: int


def _names(value: object, field: str) -> tuple[str, ...]:
    """Require a nonempty list of distinct, nonempty strings and preserve its order."""
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(item, str) and item for item in value)
        or len(set(value)) != len(value)
    ):
        message = f"expected distinct nonempty names in {field}"
        raise ReaderFormatError(message)
    return tuple(value)


def _declarations(
    path: ArtifactFile, context: SourceIdentity, root: dict[str, object], features: pd.Index | None
) -> tuple[_Archive, dict[str, JsonValue]]:
    """Validate the version, global micrometre frame and vocabularies, then select provenance fields."""
    version = format_version(
        root.get("major_version"), root.get("minor_version"), source=path.name, known_majors=(4, 5)
    )
    for field in ("number_genes", "codeword_count"):
        value = root[field]
        if type(value) is not int or value < 0:
            message = f"expected nonnegative integer {field}"
            raise ReaderFormatError(message)

    if root["spatial_units"] != "micron" or root["coordinate_space"] != "refined-final_global_micron":
        message = "expected spatial_units micron and coordinate_space refined-final_global_micron"
        raise ReaderFormatError(message)

    genes = pd.Index(_names(root["gene_names"], "gene_names"))
    fovs = _names(root["fov_names"], "fov_names")
    if features is not None and not genes.isin(features).all():
        message = "gene_names outside the full matrix feature names"
        raise ReaderFormatError(message)

    mapping = root["codeword_gene_mapping"]
    if not isinstance(mapping, list) or not mapping or not all(type(i) is int and 0 <= i < len(genes) for i in mapping):
        message = "invalid codeword_gene_mapping"
        raise ReaderFormatError(message)
    if len(genes) != root["number_genes"] or len(mapping) != root["codeword_count"]:
        message = "number_genes or codeword_count disagrees with vocabularies"
        raise ReaderFormatError(message)

    # The strict JSON decoder supplies only JSON values. _tiles validates the RNA count.
    facts: dict[str, JsonValue] = {
        name: cast("JsonValue", root[name]) for name in ("spatial_units", "coordinate_space", "number_rnas")
    }
    facts.update(encoding="explorer", archive_version=version)

    if "dataset_uuid" in root:
        identifier = root["dataset_uuid"]
        if not isinstance(identifier, str) or not re.fullmatch(
            r"[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}", identifier
        ):
            message = "invalid dataset_uuid"
            raise ReaderFormatError(message)
        facts["dataset_uuid"] = identifier

    return _Archive(path, context, genes, pa.array(fovs, type=pa.string()), pa.array(mapping, type=pa.uint32())), facts


def _tiles(grids: dict[str, object], total: object) -> tuple[tuple[str, int], ...]:
    """Pair level-zero tile keys with positive counts that sum to the declared RNA total."""
    keys = grids["grid_keys"]
    counts = grids["grid_number_objects"]
    if (
        not isinstance(keys, list)
        or not keys
        or not isinstance(counts, list)
        or not counts
        or not isinstance(counts[0], list)
    ):
        message = "missing level-zero grid_keys or grid_number_objects"
        raise ReaderFormatError(message)

    names = _names(keys[0], "grid_keys")
    sizes = counts[0]
    if not all(re.fullmatch(r"[0-9]+,[0-9]+", name) for name in names):
        message = "expected numeric grid_keys"
        raise ReaderFormatError(message)
    if (
        type(total) is not int
        or len(names) != len(sizes)
        or not all(type(n) is int and n > 0 for n in sizes)
        or sum(sizes) != total
    ):
        message = "expected positive tile counts summing to number_rnas"
        raise ReaderFormatError(message)

    return tuple(zip(names, sizes, strict=True))


def _inspect_tile(group: zarr.Group, members: Counter[str], rows: int) -> tuple[int, str]:
    """Verify the tile and return its common row stride and codeword dtype."""
    alignment = 1
    arrays = {name: _array(group, name) for name in EXPLORER_ARRAYS}
    for name, array in arrays.items():
        width, types = EXPLORER_ARRAYS[name]
        if array.shape != (rows, width) or array.dtype.str not in types:
            message = f"expected {array.path} shape {(rows, width)} with dtype {' or '.join(types)}"
            raise ReaderFormatError(message)

        height, columns = array.chunks
        alignment = math.lcm(alignment, height)

        # Zarr would silently substitute fill values for missing chunks.
        for i in range(math.ceil(rows / height)):
            for j in range(math.ceil(width / columns)):
                key = f"{array.path}/{array.metadata.encode_chunk_key((i, j))}"
                if members[key] != 1:
                    message = f"expected one chunk {key}, found {members[key]}"
                    raise ReaderFormatError(message)
    return alignment, arrays["codeword_identity"].dtype.str


def _inspect(
    spec: _Archive, archive: ZipFile, tiles: tuple[tuple[str, int], ...], grids: dict[str, object]
) -> list[tuple[_Slice, ...]]:
    """Check archive declarations and plan chunk-aligned batches in declared tile order."""
    members = Counter(archive.namelist())
    for name, count in members.items():
        if count > 1 and name != "grids/.zattrs":
            message = f"duplicate ZIP member {name}"
            raise ReaderFormatError(message)

    keys = {match[1] for name in members if (match := re.fullmatch(r"grids/0/([^/]+)/\.zgroup", name))}
    if keys != set(dict(tiles)):
        message = "level-zero grid_keys disagree with stored tiles"
        raise ReaderFormatError(message)

    target = _TARGET_BYTES // _MAX_ROW_BYTES
    codeword_dtype = None
    batches: list[tuple[_Slice, ...]] = []
    batch: list[_Slice] = []
    used = 0

    with ZipStore(spec.path, mode="r") as store:
        group = zarr.open_group(store=store, path="grids", mode="r", zarr_format=2, use_consolidated=False)
        if group.attrs.asdict() != grids:
            message = "ZIP store must expose the final grids/.zattrs revision"
            raise ReaderFormatError(message)

        for key, rows in tiles:
            tile = group[f"0/{key}"]
            if not isinstance(tile, zarr.Group):
                message = f"expected tile group {key}"
                raise ReaderFormatError(message)

            alignment, dtype = _inspect_tile(tile, members, rows)
            if codeword_dtype is not None and dtype != codeword_dtype:
                message = f"{tile.path}/codeword_identity dtype {dtype} differs from the first tile's {codeword_dtype}"
                raise ReaderFormatError(message)
            codeword_dtype = dtype
            step = max(1, target // alignment) * alignment
            for start in range(0, rows, step):
                stop = min(rows, start + step)
                if batch and used + stop - start > target:
                    batches.append(tuple(batch))
                    batch = []
                    used = 0
                batch.append(_Slice(key, start, stop))
                used += stop - start
    batches.append(tuple(batch))
    return batches


def _array(group: zarr.Group, name: str) -> zarr.Array[ArrayMetadata]:
    """Resolve the named tile member and require it to be a Zarr array."""
    array = group[name]
    if not isinstance(array, zarr.Array):
        message = f"expected array {group.path}/{name}"
        raise ReaderFormatError(message)
    return array


def _events(group: zarr.Group, part: _Slice, spec: _Archive) -> pd.DataFrame:
    """Decode and validate one row slice, resolving vocabulary codes and packed transcript IDs."""
    tile = group[part.key]
    if not isinstance(tile, zarr.Group):
        message = f"missing group {part.key}"
        raise ReaderFormatError(message)

    rows = slice(part.start, part.stop)
    xyz = np.asarray(_array(tile, "location")[rows, :])
    quality = np.asarray(_array(tile, "quality_score")[rows, 0])
    genes = np.asarray(_array(tile, "gene_identity")[rows, 0])
    codes = np.asarray(_array(tile, "codeword_identity")[rows, 0])
    fovs = np.asarray(_array(tile, "id")[rows, 1])
    words = np.asarray(_array(tile, "uuid")[rows, :])

    if not np.isfinite(xyz).all() or not np.isfinite(quality).all():
        message = f"nonfinite location or quality_score in {part.key}"
        raise ReaderFormatError(message)
    if (fovs >= len(spec.fovs)).any() or (codes >= len(spec.mapping)).any() or (genes >= len(spec.genes)).any():
        message = f"out-of-range FOV, gene or codeword in {part.key}"
        raise ReaderFormatError(message)
    if not np.array_equal(spec.mapping.take(codes).to_numpy(), genes):
        message = f"codeword and gene disagree in {part.key}"
        raise ReaderFormatError(message)

    ids = (words[:, 1].astype(np.uint64) << 32) | words[:, 0]
    return pd.DataFrame(
        {
            "x": xyz[:, 0],
            "y": xyz[:, 1],
            "z": xyz[:, 2],
            "feature_name": pd.Categorical.from_codes(genes, categories=spec.genes),
            "transcript_id": pd.arrays.ArrowExtensionArray(pa.array(ids, type=pa.uint64())),
            "fov_name": pd.arrays.ArrowExtensionArray(spec.fovs.take(fovs)),
            "codeword_index": pd.arrays.ArrowExtensionArray(pa.array(codes, type=pa.uint32())),
            "qv": pd.arrays.ArrowExtensionArray(pa.array(quality, type=pa.float32())),
        }
    )


def _partition(spec: _Archive, batch: tuple[_Slice, ...], offset: int) -> pd.DataFrame:
    """Open the archive for one batch and assign consecutive row indices from the supplied offset."""
    with reading(spec.context, spec.path):
        try:
            with ZipStore(spec.path, mode="r") as store:
                group = zarr.open_group(store=store, path="grids/0", mode="r", zarr_format=2, use_consolidated=False)
                frames = [_events(group, part, spec) for part in batch]
        except (BadZipFile, KeyError, JSONDecodeError, GroupNotFoundError, MetadataValidationError) as error:
            message = f"Expected valid Explorer event arrays. Found {error!s}."
            raise ReaderFormatError(message) from error
        frame = pd.concat(frames, ignore_index=True)

    frame.index = pd.RangeIndex(offset, offset + len(frame))
    return frame


def read_explorer_transcripts(
    path: ArtifactFile, *, features: pd.Index | None, context: SourceIdentity
) -> tuple[dd.DataFrame, dict[str, JsonValue]]:
    """Validate the ZIP declarations and return lazy events with archive provenance."""
    with reading(context, path):
        try:
            with ZipFile(path) as archive:
                root = parse_json_object(archive.read(".zattrs"))
                grids = parse_json_object(archive.read("grids/.zattrs"))
                spec, facts = _declarations(path, context, root, features)
                tiles = _tiles(grids, root["number_rnas"])
                batches = _inspect(spec, archive, tiles, grids)
        except (BadZipFile, KeyError, JSONDecodeError, GroupNotFoundError, MetadataValidationError) as error:
            message = f"Expected valid level-zero Explorer transcript archive. Found {error!s}."
            raise ReaderFormatError(message) from error

        meta = pd.DataFrame(
            {
                "x": np.empty(0, np.float32),
                "y": np.empty(0, np.float32),
                "z": np.empty(0, np.float32),
                "feature_name": pd.Categorical([], categories=spec.genes),
                "transcript_id": pd.arrays.ArrowExtensionArray(pa.array([], type=pa.uint64())),
                "fov_name": pd.arrays.ArrowExtensionArray(pa.array([], type=pa.string())),
                "codeword_index": pd.arrays.ArrowExtensionArray(pa.array([], type=pa.uint32())),
                "qv": pd.arrays.ArrowExtensionArray(pa.array([], type=pa.float32())),
            }
        )

        shared = dask.delayed(spec, pure=True)
        parts = []
        offsets = [0]
        for batch in batches:
            parts.append(dask.delayed(_partition)(shared, batch, offsets[-1]))
            offsets.append(offsets[-1] + sum(s.stop - s.start for s in batch))

        frame = dd.from_delayed(parts, meta=meta, divisions=(*offsets[:-1], offsets[-1] - 1))
        points = parse_transcript_points(
            frame,
            axes="xyz",
            feature_key="feature_name",
            transformations={"global": Identity()},
        )
    return points, facts
