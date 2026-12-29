# Implement tables and transcript points

Choose the source below, then [check identities](#check-identities-before-filtering)
before filtering. For transcript points, keep the full source vocabulary.
For tables, finish the rows and features before [linking to a target](#choose-the-table-target)
or [describing positions](#write-an-anndata-position-declaration).
Module paths below start at `spatialdata_io.readers._utils`.

## Tabular sources and execution

| Input | Read strategy |
| --- | --- |
| CSV annotations | [Read eagerly](#parse-csv-values) with `pyarrow.csv.read_csv()`. |
| Wide CSV expression | [Stream batches](#bound-wide-expression-batches) through `pyarrow.csv.open_csv()`. |
| Transcript CSV | [Build lazy partitions](#keep-point-records-lazy) with a projected Arrow schema. |
| Parquet | Inspect the footer and physical types with Arrow. Project supported fields and use checked casts or projected batches. |
| 10x HDF5 or Matrix Market | [Decode the matrix or just the axes](#10x-matrix-orientation). |
| H5AD | [Preserve annotations and normalize owned expression](#import-an-h5ad). |
| Native numerical buffers such as FCS | Keep native arrays through numerical processing and [sparse construction](#expression-annotation-storage-and-linkage). |

Declare CSV and Parquet field roles and Arrow types in `_schemas.py`.
Bind each version's schema to its artifact during discovery. Specify
required, optional and additional columns, nulls, duplicates and index
semantics. Accept named fields in any order where possible. Identify
positional fields explicitly. Derive dynamic features from a validated
header and positive evidence for each expression column.

Use unsigned integers for nonnegative domains, choosing widths from the
supported range. Reject zero for positive IDs. Keep meaningful negatives
and signed sentinels explicit. Preserve text identifiers such as `007`.

### Parse CSV values

Use `csv.header.csv_header()` to parse a named header and reject duplicate
names. How you open the source determines what Arrow sees next.

| Input to the parser | `pyarrow.csv.ReadOptions` |
| --- | --- |
| File reopened after `csv_header(path)` | Let Arrow read the header at the start of the file. |
| Same stream after `header = csv_header(stream)` | Set `column_names=list(header)` in full source order. The stream is already at the first data record. |
| Headerless report | Set `column_names` from the positional schema. |

Use `csv.streams.open_csv_stream()` for sequential reads. Keep iteration
inside the context manager to catch late parse errors and close the stream.
Plain input is the default. For gzip, set `compressed=True` on each operation
that opens the path, even if a resolved link has lost its suffix. Pass
decompressed bytes to `csv_header(stream)`. Its `max_bytes` counts the BOM
and line ending. Use `stream.tell()` to include consumed header bytes in a
whole-file limit. Wrap borrowed archive members or in-memory reads and
iteration in `csv.streams.csv_errors()`.

Set `column_types`, `include_columns`, `null_values` and `strings_can_be_null`
explicitly. With `null_values=[]` and `strings_can_be_null=False`,
strings retain literal values including `NA` and the empty string. Check
required values independently of Arrow nullability metadata. Enable
`newlines_in_values=True` where eager formats allow quoted multiline
records. The Curio example also handles reports containing only a header.

```{literalinclude} ../../../src/spatialdata_io/readers/curio/_tables.py
:language: python
:pyobject: _read_report
```

### Check numeric spellings

Arrow integer fields trim spaces and tabs and accept hexadecimal.
A decimal point, exponent, leading plus sign or digit separator fails.
Out-of-range decimal and unsigned hexadecimal values fail. Signed
hexadecimal can wrap. For example, int64 `0xffffffffffffffff` becomes
`-1`. Where that could mimic a sentinel, validate source spellings as text
and cast with overflow checks.

Floating fields round directly to the declared width, including underflow
to zero. Check parsed `nan` and `inf` explicitly for fields that must be finite.

### Bound wide expression batches

Set `ReadOptions(block_size=...)` so every record fits in one block.
Estimate typed payload size from the block size times the declared dtype
width divided by the shortest field width in bytes. Budget separately
for conversion buffers. For projected, non-null uint64 counts in feature
order, `table.counts.count_batch_to_csr(batch)` converts one bounded dense
batch to exact floating CSR. Finish each batch before reading the next.

### Preserve annotation types

Use `table.to_pandas(types_mapper=pd.ArrowDtype)` for CSV or Parquet
annotations. Keep Arrow-backed indexes and columns through joins and
alignment. Convert only at the destination, for example NumPy for
`AnnData.obsm` and circle radii. Do not recast an entire imported H5AD.
Mixing uint64 and int64 instance IDs in concatenation can promote to
float64 and lose identity. Use a narrower unsigned width when the source
range permits it. [Storage details](../../user-guide/spatialdata/tables.md)

### Keep point records lazy

For uncompressed files, call
`csv.blocks.read_csv_blocks(path, header=header, schema=schema, identity=identity)`.
Supply the complete header in source order and a projected `pyarrow.Schema`
in output order. For independent decompressed members, pass headerless
record bytes to `csv.records.parse_csv_records()` with the same header and
schema. Both paths use physical lines. Quoted multiline records fail at
computation. A long record can exceed the block target.
See the [CSV implementation notes](https://github.com/scverse/spatialdata-io/blob/main/src/spatialdata_io/readers/_utils/csv/README.md)
for record boundaries, parser memory and gzip stream ownership.

1. Validate records and [identify the source](contracts.md#identify-the-source-once) inside each task.
   Supply explicit Dask metadata and NumPy coordinate dtypes. Use source
   IDs for stable identity because generated row labels depend on partitioning.
   Preserve coincident events.
2. Use `map_partitions` with the normalized empty frame as `meta`, as in
   `build_transcripts()` in `readers/merscope/_transcripts.py`. Inside each
   partition call `points.categorize_features(values, vocabulary)` with a
   named pandas Series and a unique `pd.Index` of all features. Keep unused
   categories in source order. Attribute invalid vocabularies to the declaring file.
   Missing or unknown event features fail in their partition with a
   `ReaderFormatError` and up to five distinct examples.
3. Pass the normalized Dask frame, `axes="xy"` or `axes="xyz"`, feature
   key, optional instance key and transformations to
   `points.parse_transcript_points()`. It checks categorical metadata
   before `PointsModel.parse()` can scan events. Dask reserves
   `__UNKNOWN_CATEGORIES__` for unknown categories.
   Set Dask divisions only when partition order and bounds are known.
   The helper uses this metadata to avoid scanning the index.

## Expression, annotation storage and linkage

The [table implementation notes](https://github.com/scverse/spatialdata-io/blob/main/src/spatialdata_io/readers/_utils/table/README.md)
describe buffer sharing, duplicate arithmetic and the storage conversion
for each Arrow dtype.

Keep expression eager and sparse in observation-by-feature order.
Use SciPy sparse arrays for arithmetic. `table.sparse.as_csr_array()`
produces finite canonical CSR and can share input buffers. Reject
forbidden duplicate coordinates before conversion. Where duplicates are
allowed, sum deterministically and test overflow. Never densify sparse
expression.

### Aggregate nonnegative counts

Pass a proven bound on partial sums to
`table.counts.count_accumulation_dtype()`. It returns float32 through
2²⁴, float64 through 2⁵³ and `None` above. Choose an exact fallback or fail
before aggregation if the bound is too high.

After aggregation and filtering, pass related owned canonical CSR arrays
together to `table.counts.finalize_count_arrays()`. It checks for finite
nonnegative integers and chooses a shared floating dtype. A family already
in one floating dtype is never widened. Precision lost earlier cannot
be recovered.

### Import an H5AD

1. Read an owned, in-memory table with `anndata.read_h5ad()`. Remove
   unwanted source columns and check that generated columns and metadata
   have free destinations. Exact reserved names keep their spelling.
2. Pass the reader's reserved names to
   `palettes = sanitize_h5ad_names(table, source=source, reserved_obs=obs_keys, reserved_uns=uns_keys)`
   from `table.h5ad`. Supply `reserved_var` for protected feature annotations.
   The helper [repairs names](contracts.md#element-and-annotation-names) in place
   and preserves column and top-level `uns` order. Choose the index policy
   below before calling it.
3. Append generated fields, including linkage columns, then call
   `palettes.validate(table)`. A new column cannot claim an existing palette.
   Check the final index and column names according to the reader's policy.
4. After the last reader changes, call
   `table.owned.normalize_owned_anndata(table, expression_layers=...)`.
   This changes `X` and the named expression layers in place, preserving
   other layers and `raw`. Discard the table on failure. Collect duplicate
   sums with `duplicate_sums` and warn once after successful assembly.

An index and a column with the same name share a storage key. Choose
the rule that matches the reader's handling of identifiers.

| Reader policy | Check | Examples |
| --- | --- | --- |
| Prevent name repair from creating a match | Set `protect_index=True`. Existing matches pass. Check generated fields separately. | Curio, Steinbock |
| Require distinct names | Reject every index and column name match after adding generated fields. | DBiT |
| Allow identical annotations to share a key | After `prepare_anndata_dataframe()`, call `table.h5ad.validate_storage_key(frame, slot=...)` on each frame. Values, order and dtype must agree. | ISS, Stereo-seq |

## 10x matrix orientation

See the [10x decoder notes](https://github.com/scverse/spatialdata-io/blob/main/src/spatialdata_io/readers/_utils/counts/README.md)
for feature annotations, projected fields and precision limits.

A standalone 10x HDF5 matrix stores features by barcodes in CSC. The shared counts
reader returns barcodes by features in CSR. Native Atera AnnData ZIPs already have
cells on the first axis, including the optional CSC file optimized for feature
selection. For three cells and four features both Atera stores describe a 3 × 4
matrix. Validate both annotated axes before reading a projected CSC column and
keep the authoritative CSR annotations. [Atera reader](../../readers/atera.md)

| Need | Decoder and result |
| --- | --- |
| Expression and annotations | `counts.h5.read_10x_h5(path)` and `counts.mtx.read_10x_mtx(files)` return CSR, observation frame and feature frame. HDF5 rejects duplicate coordinates. Matrix Market sums them exactly. |
| HDF5 axes alone | `counts.h5.read_10x_h5_axes(path)` returns feature names first, then barcodes. |
| Matrix Market companion fields | `counts.mtx.read_10x_mtx_fields(member, {"barcode": 0})` names the first headerless field `barcode`. |

Apply the same identifier checks with or without expression. Both decoders
reject NULs in the strings they read. HDF5 removes trailing fixed-width
padding first. MEX preserves literal text in projected fields. For other
Arrow text columns that must be NUL-free, call
`table.annotations.reject_nul(column, name)` before converting them.
Keep feature naming, library metadata and scaling in the reader.

Pass `counts.h5.FEATURE_ID_COLUMNS` and role-specific names as `reserved`
to `names.sanitize_column_names()` when repairing extra tags. The decoder
rejects exact conflicts with the three matrix names. Check any additional
reader-owned names yourself. Reserve all three matrix names even without
a probe ID column to prevent collisions after repair or case changes.

## Check identities before filtering

Check all selected sources even if the caller requests an unlinked table
or only spatial elements. Verify acquisition identity before joining local
IDs. [Xenium](../../readers/xenium.md) illustrates three relationships.

| Population | Check before dropping invalid geometry |
| --- | --- |
| Complete | Barcodes, the cells file and native cell IDs agree in identity and order for positional operations. |
| Subset | Simplified cell polygons can omit cells. Each owner must belong to the complete population. |
| Repeated owner | Several nucleus polygons can share a cell. Check every owner, including those whose polygons would be dropped. |

Align secondary analysis by barcode before applying a common selection
to expression, observations and projections. Retain the original axes for
products that need them. Transcript categories can include all source
features even when the table contains only gene expression.

## Choose the table target

Choose one instance per observation. A [Xenium](../../readers/xenium.md#selecting-elements)
cell can own several nucleus polygons. By default the table links each
cell to one instance in `cell_labels` through `label_id`.

1. Finish row and feature selection, scaling, geometry drops and target
   construction. Check for stale `uns["spatialdata_attrs"]` before linkage.
2. Use `table.membership.TableLinkage` with the exact emitted region keys
   and distinct region and instance column names. Every region must occur.
   Add categorical regions with `table.annotations.constant_categorical(target, len(obs))`
   for a single target. Each region and instance pair must be unique and
   non-null. Use homogeneous strings or parser-compatible signed or
   unsigned 16-, 32- or 64-bit integers for instance IDs.
3. Finish [imported table checks](#import-an-h5ad). Call
   `table.annotations.prepare_anndata_dataframe()` once per owned `obs`
   and `var` after the last mutation. Enable `allow_float_nulls=True`
   only when the schema equates floating nulls with NaN.
4. Call `table.linkage.parse_linked_table()` once on the owned table.
   Supply independent materialized target indexes as `expected_instance_ids`.
   Each supplied region must match exactly in membership. Check positional
   order separately wherever it matters.

Curio uses the bead IDs on its circles as the independent index.
`CIRCLES` is `"spot_circles"` and `LINK_COLUMNS` is `("region", "bead_id")`.

```{literalinclude} ../../../src/spatialdata_io/readers/curio/_tables.py
:language: python
:start-at: circles = make_circles(
:end-at: return linked, circles, duplicates
:dedent: 4
```

For lazy labels without an independent ID index, validate against available
metadata such as the mask dtype. Keep the pixels lazy. An ID in range does
not prove a pixel exists. Check known source pixels in the fixture.
[Check a Steinbock mask against measurements](../../readers/steinbock.md#check-a-mask-against-the-measurements)

## Write an AnnData position declaration

Align coordinate rows to the final `obs` order. Canonical `obsm["spatial"]`
requires finite float64 XY micrometres, a source definition of the
position and a verified frame for every row. Here a synthetic row
illustrates a Xenium cell centroid in one frame.

```python
import numpy as np
from anndata import AnnData

from spatialdata_io._positions import FixedFrame, set_position_metadata

table = AnnData(shape=(1, 0))
table.obsm["spatial"] = np.array([[12.0, 7.5]], dtype=np.float64)
description: FixedFrame = {
    "axes": ["x", "y"],
    "units": "micrometer",
    "position": "vendor cell centroid",
    "frame": "global",
    "calibration": {"global": "Xenium cells x_centroid/y_centroid in micrometres"},
}
set_position_metadata(table, {"spatial": description})
assert table.uns["spatialdata_io_positions"]["coordinates"]["spatial"]["frame"] == "global"
```

The helper takes ownership of the complete mapping and replaces the
previous declaration. An empty mapping clears it. The coordinate arrays
stay unchanged, as does linkage in `uns["spatialdata_attrs"]`.

For row-specific frames, use `RowFrames` with `frame_key` in place of `frame`. It names a
categorical string observation column. Key physical calibration evidence by
frame. Keep pixel or grid positions under their respective native keys, or in
documented source columns. Preserve an unverified imported `spatial` array
exactly as `spatial_source` without inventing a declaration for it. Check for
occupied destinations before writing. If any contributing sample lacks
calibration, retain all rows and their native data and omit canonical `spatial`.

For zero-based regionprops centroid indices,
`centroids.scale_regionprops_centroids()` adds half a pixel and applies
validated XY spacing in place on an owned float64 array. Vendor-reported
centres can have a different origin. Test XY order, native and physical
values and frame membership after a Zarr round trip.
[AnnData fields in reader output](../../user-guide/spatialdata/tables.md#where-to-find-annotations-and-positions)
