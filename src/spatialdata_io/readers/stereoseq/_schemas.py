"""Validate the GEF (HDF5) and analysis H5AD schemas that the Stereo-seq reader consumes.

GEF compound datasets are read by field name, never by column position, so
field order may vary. Integer compound fields and optional count vectors accept
either byte order at the supported unsigned widths; ``x``
and ``y`` are exact int32 or uint32 DNB-grid values. Root attributes ``omics``
(``"Transcriptomics"`` when present; absent in historical files) and ``sn``
(chip serial) are strict UTF-8 text. The optional root attribute ``version``
identifies the GEF schema independently of the SAW release. The reader
accepts one positive integer and records it as ``gef-<n>``. Versions 1
through 4 exist. Version 4 stores ``geneID`` beside ``geneName``. The fields
present in the file determine how the reader decodes features.

Square-bin GEF (``<sample>.raw.gef``, ``.tissue.gef`` or ``.gef``)::

    geneExp/bin<N>/
    ├── gene        (G,)  gene | geneID + geneName (fixed-width UTF-8), offset, count
    ├── expression  (R,)  x, y, count; attrs minX, minY, resolution (nm per grid unit)
    └── exon        (R,)  optional per-record exon counts

Cell-bin GEF (``<sample>[.adjusted].cellbin.gef``; root attrs offsetX,
offsetY, resolution)::

    cellBin/
    ├── cell          (C,)  id, x, y, offset, geneCount, expCount, dnbCount, area,
    │                       cellTypeID, clusterID
    ├── gene          (G,)  geneName | geneID + geneName, offset, cellCount | cellcount,
    │                       expCount, maxMIDcount
    ├── cellExp       (R,)  geneID (uint16/uint32 feature index), count
    ├── cellExpExon   (R,)  optional; cellExon (C,) and geneExon (G,) optional summaries
    ├── cellTypeList  (T,)  optional cell-type names
    └── cellBorder    (C, 32, 2) int16 contour offsets, read only for polygons

``offset`` and the count field of each feature (square) or cell (cell bins)
must tile the expression records contiguously. Stored ``x, y`` of every bin
size are bin-1 grid coordinates; ``resolution`` is the physical pitch of that
grid in nanometres (typically 500 nm). Analysis H5AD contracts are
described in ``_analysis``. Feature fields become ``var`` columns under their
GEF names. Cell annotations go to ``obs``, while XY positions go to ``obsm``.

References
----------
- `SAW 8.2 count outputs
  <https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/analysis/outputs/count-outputs>`_
- `STOmics gene expression format
  <https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/advanced/expression-matrix-format>`_
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csc_array, csc_matrix, csr_array, csr_matrix

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity
from spatialdata_io.readers._utils.metadata.hdf5 import decode_hdf5_text
from spatialdata_io.readers._utils.table.owned import is_numpy_array

if TYPE_CHECKING:
    import numpy.typing as npt
    from anndata import AnnData


EXPRESSION_BUFFER_BYTES = 8 * 1024 * 1024
ANALYSIS_CONTEXT = SourceIdentity("stereoseq", "analysis table")
EXPRESSION_LAYERS = ("exon", "counts", "log1p")


@dataclass(frozen=True, slots=True)
class FeatureSchema:
    """Identify the validated feature identity and native span fields."""

    identity: str
    name: str | None
    count: str
    columns: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AnalysisSchema:
    """Hold validated native AnnData identity and source-local grid coordinates."""

    coordinates: npt.NDArray[np.int64]
    bin_type: Literal["bins", "cell_bins"] | None
    bin_size: int | None
    resolution: int | None
    sample_id: str | None
    cell_ids: tuple[str, ...] | None


def require_group(parent: h5py.Group, name: str) -> h5py.Group:
    """Require a named HDF5 group."""
    value = _local_node(parent, name)
    if not isinstance(value, h5py.Group):
        message = f"{name}. Expected an HDF5 group. Found {type(value).__name__}."
        raise ReaderFormatError(message)
    return value


def square_bin_names(group: h5py.Group) -> dict[int, str]:
    """Identify each positive native square bin by its unique numeric size."""
    bins: dict[int, str] = {}
    for name in group:
        match = re.fullmatch(r"bin0*([1-9][0-9]*)", name)
        if match is None:
            continue
        try:
            size = int(match[1])
        except ValueError as error:
            message = f"{group.name}. Expected a positive bin size. Found bin name {name!r}."
            raise ReaderFormatError(message) from error
        if size in bins:
            message = f"{group.name}. Expected unique numeric bin names. Found aliases {bins[size]!r} and {name!r}."
            raise ReaderFormatError(message)
        bins[size] = name
    return bins


def require_dataset(parent: h5py.Group, name: str, *, ndim: int = 1) -> h5py.Dataset:
    """Require a dataset stored in the GEF with the declared rank."""
    value = _local_node(parent, name)
    artifact = f"{parent.name}/{name}"
    if not isinstance(value, h5py.Dataset) or value.ndim != ndim:
        expected = "a one-dimensional HDF5 dataset" if ndim == 1 else f"a {ndim}-dimensional HDF5 dataset"
        message = f"{artifact}. Expected {expected}. Found {value!s}."
        raise ReaderFormatError(message)
    if value.is_virtual or value.external:
        message = f"{artifact}. Expected local HDF5 dataset storage. Found externally backed dataset."
        raise ReaderFormatError(message)
    return value


def _local_node(parent: h5py.Group, name: str) -> h5py.Group | h5py.Dataset | None:
    """Check the link before HDF5 can open another file."""
    link = parent.get(name, getlink=True)
    if link is not None and not isinstance(link, h5py.HardLink):
        message = f"{parent.name}/{name}. Expected a local HDF5 hard link. Found {type(link).__name__}."
        raise ReaderFormatError(message)
    return parent.get(name)


def integer_dtype(
    dtype: np.dtype[np.generic],
    artifact: str,
    *,
    signed: bool = False,
    widths: tuple[int, ...] = (1, 2, 4, 8),
) -> None:
    """Validate an unsigned integer or explicitly signed coordinate dtype in either byte order."""
    kinds = "iu" if signed else "u"
    if dtype.kind not in kinds or dtype.itemsize not in widths:
        message = f"{artifact}. Expected integer dtype kind {kinds!r}, byte widths {widths}. Found {dtype!s}."
        raise ReaderFormatError(message)


def _field(dataset: h5py.Dataset, name: str) -> np.dtype[np.generic]:
    """Require a named member of a compound HDF5 dataset and return its dtype."""
    fields = dataset.dtype.fields
    if fields is None or name not in fields:
        message = f"{dataset.name}. Expected a named field {name!r}. Found {dataset.dtype!s}."
        raise ReaderFormatError(message)
    return fields[name][0]


def feature_schema(dataset: h5py.Dataset, *, kind: Literal["square", "cell"]) -> FeatureSchema:
    """Validate name-only and stable-ID feature storage profiles by field name.

    Select a unique feature identity field separately from the display
    name. Stable-ID profiles can repeat display names. The span length
    field depends on whether the source describes bins or cells.
    """
    names = dataset.dtype.names or ()
    label: str | None
    if "geneID" in names:
        identity, label = "geneID", "geneName"
        if "gene" in names:
            message = f"{dataset.name}. Expected one unambiguous feature identity profile. Found {names!s}."
            raise ReaderFormatError(message)
    else:
        identity, label = ("gene", None) if kind == "square" else ("geneName", None)

    text_fields = (identity,) if label is None else (identity, label)
    for name in text_fields:
        if _field(dataset, name).kind != "S":
            message = f"{dataset.name}. Expected fixed-width UTF-8 bytes in {name!r}. Found {dataset.dtype!s}."
            raise ReaderFormatError(message)

    columns: tuple[str, ...]
    if kind == "square":
        count, columns = "count", ("offset", "count")
    else:
        alternatives = [name for name in ("cellCount", "cellcount") if name in names]
        if len(alternatives) != 1:
            message = f"{dataset.name}. Expected exactly one cellCount or cellcount field. Found {names!s}."
            raise ReaderFormatError(message)
        count = alternatives[0]
        columns = ("offset", count, "expCount", "maxMIDcount")

    for name in columns:
        integer_dtype(_field(dataset, name), f"{dataset.name}/{name}")
    return FeatureSchema(identity, label, count, columns)


def expression_schema(dataset: h5py.Dataset, *, kind: Literal["square", "cell"]) -> None:
    """Validate primitive expression fields without positional interpretation."""
    integer_dtype(_field(dataset, "count"), f"{dataset.name}/count")
    if kind == "square":
        for name in ("x", "y"):
            integer_dtype(_field(dataset, name), f"{dataset.name}/{name}", signed=True, widths=(4,))
    else:
        integer_dtype(_field(dataset, "geneID"), f"{dataset.name}/geneID", widths=(2, 4))


def cell_schema(dataset: h5py.Dataset) -> tuple[str, ...]:
    """Validate the native cell IDs, positions, spans and annotations."""
    columns = ("id", "offset", "geneCount", "expCount", "dnbCount", "area", "cellTypeID", "clusterID")
    for name in columns:
        integer_dtype(_field(dataset, name), f"{dataset.name}/{name}")
    for name in ("x", "y"):
        integer_dtype(_field(dataset, name), f"{dataset.name}/{name}", signed=True, widths=(4,))
    return columns


def cell_type_names(group: h5py.Group) -> h5py.Dataset | None:
    """Check optional category storage before decoding the cell matrix."""
    if "cellTypeList" not in group:
        return None
    names = require_dataset(group, "cellTypeList")
    if names.dtype.kind != "S":
        message = f"{names.name}. Expected fixed-width UTF-8 category text. Found {names.dtype!s}."
        raise ReaderFormatError(message)
    return names


def border_schema(group: h5py.Group, count: int) -> None:
    """Require 32 signed XY offsets per native cell contour."""
    value = require_dataset(group, "cellBorder", ndim=3)
    if value.shape != (count, 32, 2) or value.dtype != np.dtype(np.int16):
        message = f"cellBorder. Expected int16 shape ({count}, 32, 2). Found {value!s}."
        raise ReaderFormatError(message)


def validate_spans(
    offsets: npt.NDArray[np.generic],
    lengths: npt.NDArray[np.generic],
    records: int,
    artifact: str,
) -> npt.NDArray[np.int64]:
    """Require contiguous spans with overflow-safe Python integer arithmetic.

    The returned pointer array indexes either the records of each square
    feature or the features of each cell. Zero-length spans are valid.
    Reject gaps, overlaps and trailing records before sparse assembly.
    """
    indptr = np.empty(len(offsets) + 1, dtype=np.int64)
    indptr[0] = 0
    end = 0

    for index, (offset, length) in enumerate(zip(offsets, lengths, strict=True)):
        if int(offset) != end:
            message = f"{artifact}. Expected contiguous offset {end}. Found offset {int(offset)} at row {index}."
            raise ReaderFormatError(message)
        end += int(length)
        if end > records:
            message = f"{artifact}. Expected an extent within {records} records. Found span ending at {end}."
            raise ReaderFormatError(message)
        indptr[index + 1] = end

    if end != records:
        message = f"{artifact}. Expected exactly {records} expression records. Found terminal extent {end}."
        raise ReaderFormatError(message)
    return indptr


def decode_strings(values: npt.NDArray[np.bytes_], artifact: str) -> list[str]:
    """Decode fixed-width source strings strictly."""
    try:
        return [bytes(value).decode("utf-8") for value in values]
    except UnicodeDecodeError as error:
        message = f"{artifact}. Expected UTF-8 feature or category text. Found invalid UTF-8."
        raise ReaderFormatError(message) from error


def integer_attribute(attributes: h5py.AttributeManager, name: str, artifact: str, *, positive: bool = False) -> int:
    """Require one integer value, accepting scalar or single-element storage."""
    value = np.asarray(attributes.get(name))
    if value.size != 1 or value.dtype.kind not in "iu":
        message = f"{artifact}. Expected one integer attribute value. Found {name}={value!r}."
        raise ReaderFormatError(message)

    result = int(value.reshape(-1)[0])
    if positive and result <= 0:
        message = f"{artifact}. Expected a positive integer. Found {name}={result}."
        raise ReaderFormatError(message)
    return result


def format_version(attributes: h5py.AttributeManager) -> str | None:
    """Read the optional root GEF schema ``version`` as ``gef-<n>``; ``None`` when absent."""
    if "version" not in attributes:
        return None
    return f"gef-{integer_attribute(attributes, 'version', 'GEF version', positive=True)}"


def text_attribute(attributes: h5py.AttributeManager, name: str) -> str:
    """Decode one text attribute stored as a scalar or as a one-element vector."""
    value = attributes[name]
    # Stereo-CITE writes ``omics`` as a one-element vector; other producers write scalars.
    if isinstance(value, np.ndarray) and value.shape == (1,):
        value = value[0]
    return decode_hdf5_text(value, attribute=name)


def validate_transcriptomics(attributes: h5py.AttributeManager) -> None:
    """Reject explicitly unsupported GEF modalities before reading payloads."""
    if "omics" not in attributes:
        return

    modality = text_attribute(attributes, "omics")
    if modality != "Transcriptomics":
        message = f"omics. Expected 'Transcriptomics', or an absent attribute in historical files. Found {modality!r}."
        raise ReaderFormatError(message)


def sample_id(handle: h5py.File) -> str | None:
    """Read the optional producer sample identifier ``sn``."""
    return text_attribute(handle.attrs, "sn") if "sn" in handle.attrs else None


def optional_counts(group: h5py.Group, name: str, size: int) -> h5py.Dataset | None:
    """Validate an optional aligned integer summary or expression layer."""
    if name not in group:
        return None
    dataset = require_dataset(group, name)
    integer_dtype(dataset.dtype, dataset.name)
    if len(dataset) != size:
        message = f"{dataset.name}. Expected exactly {size} aligned rows. Found {len(dataset)} rows."
        raise ReaderFormatError(message)
    return dataset


def _analysis_integer(value: object, name: str) -> int:
    """Read a positive integer from an analysis annotation without coercing other types."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) <= 0:
        message = f"{name}. Expected a positive integer. Found {value!r}."
        raise ReaderFormatError(message)
    return int(value)


def validate_analysis_table(table: AnnData, *, cell: bool) -> AnalysisSchema:
    """Validate native Stereopy annotations without changing the owned table.

    Return the source-local grid and independent declarations of sample,
    population, bin size and pitch. Expression storage and finiteness are
    checked during normalization after source membership is established.
    """
    # The reader owns an eager read_h5ad result; AnnData also types backed frames.
    obs, var = cast("pd.DataFrame", table.obs), cast("pd.DataFrame", table.var)

    for name, frame in (("obs", obs), ("var", var)):
        if not frame.columns.is_unique or not frame.index.is_unique:
            message = f"{name}. Expected unique columns and source identities. Found duplicate columns or index."
            raise ReaderFormatError(message)
        index = frame.index
        if len(index) and (
            pd.api.types.infer_dtype(index, skipna=False) != "string" or index.hasnans or bool(np.any(index == ""))
        ):
            message = f"{name}. Expected nonempty text source identities. Found empty or nontext identity."
            raise ReaderFormatError(message)

    matrix = table.X
    if not is_numpy_array(matrix) and not isinstance(matrix, (csr_array, csc_array, csr_matrix, csc_matrix)):
        message = f"X. Expected a materialized numerical expression array. Found {type(matrix).__name__}."
        raise ReaderFormatError(message)
    values = matrix if isinstance(matrix, np.ndarray) else matrix.data
    if values.dtype.kind not in "iuf":
        message = "X. Expected numerical analysis expression. Found nonnumerical values."
        raise ReaderFormatError(message)
    # The reader validates sparse storage and finiteness during final expression normalization.

    coordinates = _analysis_coordinates(table, obs)
    bin_type, bin_size, resolution = _analysis_metadata(table)
    sample = _analysis_sample(table)

    if (cell or bin_type == "cell_bins") and bin_size not in (None, 1):
        message = f"uns/bin_size. Expected 1 for native cell bins. Found {bin_size!s}."
        raise ReaderFormatError(message)
    cell_ids = _analysis_identities(obs, coordinates, cell=cell)
    return AnalysisSchema(coordinates, bin_type, bin_size, resolution, sample, cell_ids)


def _analysis_coordinates(table: AnnData, obs: pd.DataFrame) -> npt.NDArray[np.int64]:
    """Require exact uint32-range grid sites and matching copies of XY in observations."""
    if "spatial" not in table.obsm:
        message = "obsm/spatial. Expected an observation-by-2 source-local DNB-grid array. Found missing."
        raise ReaderFormatError(message)

    spatial = np.asarray(table.obsm["spatial"])
    if spatial.shape != (table.n_obs, 2) or spatial.dtype.kind not in "iuf":
        message = (
            f"obsm/spatial. Expected a numerical (n_obs, 2) array. Found shape {spatial.shape}, dtype {spatial.dtype}."
        )
        raise ReaderFormatError(message)
    # 2**32 is exact in float32. An inclusive uint32 maximum would round up.
    if (
        not np.isfinite(spatial).all()
        or np.any(spatial < 0)
        or np.any(spatial >= 2**32)
        or np.any(spatial != np.floor(spatial))
    ):
        message = (
            "obsm/spatial. Expected exact uint32 DNB-grid coordinates. "
            "Found nonfinite, fractional or out-of-range coordinates."
        )
        raise ReaderFormatError(message)

    coordinates = spatial.astype(np.int64, copy=False)
    for axis, column in enumerate(("x", "y")):
        if column in obs and not np.array_equal(obs[column].to_numpy(), coordinates[:, axis]):
            message = f"obs/{column}. Expected exact coordinate agreement. Found coordinates disagree with spatial."
            raise ReaderFormatError(message)
    return coordinates


def _analysis_metadata(table: AnnData) -> tuple[Literal["bins", "cell_bins"] | None, int | None, int | None]:
    """Keep physical chip pitch separate from population and bin size."""
    # Stereopy exports chip pitch as uns['resolution']; it does not store the
    # filename's clustering resolution there:
    # https://github.com/STOmics/Stereopy/blob/2b21b0019777dc875ab624a1aed42392f227c2bb/stereo/io/reader.py#L989-L996
    metadata = cast("dict[str, object]", table.uns)
    bin_type = metadata.get("bin_type")
    if bin_type is not None and (not isinstance(bin_type, str) or bin_type not in ("bins", "cell_bins")):
        message = f"uns/bin_type. Expected 'bins' or 'cell_bins'. Found {bin_type!r}."
        raise ReaderFormatError(message)
    normalized_type: Literal["bins", "cell_bins"] | None = None
    if bin_type == "bins":
        normalized_type = "bins"
    elif bin_type == "cell_bins":
        normalized_type = "cell_bins"

    bin_size = _analysis_integer(metadata["bin_size"], "uns/bin_size") if "bin_size" in metadata else None
    resolution = _analysis_integer(metadata["resolution"], "uns/resolution") if "resolution" in metadata else None
    return normalized_type, bin_size, resolution


def _analysis_sample(table: AnnData) -> str | None:
    """Read the native chip serial while preserving arbitrary sample labels."""
    metadata = cast("dict[str, object]", table.uns)
    sample: str | None = None
    if "sn" in metadata:
        serials = metadata["sn"]
        if not isinstance(serials, pd.DataFrame) or "sn" not in serials or len(serials) != 1:
            message = f"uns/sn. Expected one native single-sample sn row. Found {serials!r}."
            raise ReaderFormatError(message)
        serial: object = serials["sn"].iloc[0]
        if not isinstance(serial, str) or not serial:
            message = f"uns/sn. Expected a nonempty sample identifier. Found {serial!r}."
            raise ReaderFormatError(message)
        sample = serial
    # orig.ident is the converter's arbitrary sample_id label, not the chip serial.
    return sample


def _analysis_identities(
    obs: pd.DataFrame, coordinates: npt.NDArray[np.int64], *, cell: bool
) -> tuple[str, ...] | None:
    """Validate packed or explicitly reindexed observations and optional semantic IDs.

    Stereopy names an observation ``str((x << 32) | y)``; a reindexed table
    uses ``<prefix>:<x>_<y>``. Coordinates are validated uint32 values.
    """
    x, y = coordinates[:, 0], coordinates[:, 1]
    packed = (x.astype(np.uint64) << np.uint64(32)) | y.astype(np.uint64)
    other = obs.index != pd.Index(packed.astype(str))
    if other.any():
        # pandas string methods keep variable-width names; NumPy's fixed-width
        # strings would size every name like the longest one.
        names = pd.Series(obs.index[other])
        parts = names.str.rpartition(":")
        expected = np.strings.add(np.strings.add(x[other].astype(str), "_"), y[other].astype(str))
        reindexed = (
            (parts[0] != "").to_numpy() & (parts[1] == ":").to_numpy() & (parts[2].to_numpy(dtype=object) == expected)
        )
        if not reindexed.all():
            message = (
                f"obs identity. Expected native packed-coordinate or sample:x_y source identities. "
                f"Found {names[~reindexed].iloc[0]!r}."
            )
            raise ReaderFormatError(message)

    cell_ids: tuple[str, ...] | None = None
    if cell and "id" in obs:
        ids = obs["id"].to_numpy()
        if ids.dtype.kind not in "iu" or np.any(ids < 0):
            message = f"obs/id. Expected nonnegative exact integer cell IDs. Found {ids.dtype!s}."
            raise ReaderFormatError(message)
        cell_ids = tuple(ids.astype(str).tolist())
        if len(set(cell_ids)) != len(cell_ids):
            message = "obs/id. Expected unique source cell IDs. Found duplicate cell IDs."
            raise ReaderFormatError(message)
    return cell_ids
