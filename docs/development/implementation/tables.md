# Implement tables and transcript points

Start with the selected source. For CSV and Parquet, [declare the schema](#tabular-sources-and-execution).
For H5AD or 10x counts, [choose the expression utility](#expression-annotation-storage-and-linkage).
Both paths meet at [alignment](#check-identities-before-filtering) and
[linkage](#choose-the-table-target). Module paths below start at
`spatialdata_io.readers._utils`.

## Tabular sources and execution

Declare Arrow types and field roles in the reader's `_schemas.py`. Pair a
version-specific artifact with its types in layout discovery. Derive dynamic
features from the validated header and evidence that identifies expression
columns. Validate missing, duplicate and additional columns, support arbitrary
order for named fields where the format allows it, and retain any documented
positional roles. Use unsigned Arrow integers for nonnegative domains,
reject zero for positive IDs and keep text identifiers such as `007`
literal. Choose widths from the supported range and use checked casts.
Keep meaningful negatives and signed sentinels explicit.

| Source | Storage and parsing |
| --- | --- |
| Eager CSV annotations | Read headers through `csv.header.csv_header()` with duplicate-name rejection. Use `pyarrow.csv.read_csv()` with explicit projection, types and null options. |
| Wide CSV expression | Use `pyarrow.csv.open_csv()` with an explicit source block size and the same conversion options. Convert each typed batch to sparse storage before reading the next batch. |
| Lazy point CSV | Use `csv.blocks.read_csv_blocks()` with the full validated header and projected schema for uncompressed sources. The physical-record decoder `csv.records.parse_csv_records()` also accepts independent decompressed partitions. |
| Parquet | Inspect the footer and physical types with Arrow, project supported columns and use checked casts or projected batches. |
| Native numerical inputs | Keep HDF5 numeric data, FCS buffers and expression batches in Arrow or native numerical arrays until numerical or sparse construction. |

### Parse CSV values

For sequential reads, pass the stream from `csv.streams.open_csv_stream(path, context=context)`
to Arrow. Keep batch iteration inside the block so even a late parse failure
identifies the artifact and closes the stream. Plain input is the default.
Set `compressed=True` on both `csv_header()` and `open_csv_stream()` when the
logical artifact declares gzip. A resolved symlink target can have any suffix.

To read a header and continue on the same stream, pass
`csv_header(path, context=context, source=stream)`. The optional `max_bytes`
counts decompressed header bytes, including any UTF-8 BOM and line ending.
The stream stays open at the first data record. Use `stream.tell()` to include
the consumed bytes in a limit on the whole file, even for gzip.

When parsing a borrowed archive member or an in-memory buffer, wrap the Arrow
read or iteration in `csv.streams.csv_errors(context=context, path=path)`.

For a working example, Curio's `_schemas.py` defines each analysis report's
types. In `_tables.py`, the reader checks the named header with `csv_header()`
before passing the selected schema to this function. For a headerless
report the schema supplies the column names.

```{literalinclude} ../../../src/spatialdata_io/readers/curio/_tables.py
:language: python
:pyobject: _read_report
```

For eager CSV reads, set `column_types`, `include_columns`, `null_values`
and `strings_can_be_null` explicitly. With `null_values=[]` and
`strings_can_be_null=False`, text retains its literal spelling, including
empty strings and strings such as `NA`. Validate required values separately
from Arrow's schema metadata. Enable `newlines_in_values` for eager formats
that permit quoted multiline records. For wide eager batches, set
`ReadOptions(block_size=...)` so each record fits one block. Estimate
typed memory from block size times the declared dtype width divided by
the shortest field width in bytes.

Arrow's declared CSV types define numeric conversion. Integer fields trim
spaces and tabs and accept hexadecimal. Decimal/exponent spellings for
integers, a leading plus sign and digit separators fail. Values outside the
declared decimal type or unsigned hexadecimal range fail. Signed hexadecimal
may wrap, for example int64 `0xffffffffffffffff` becomes `-1`. Where that
could be mistaken for a meaningful sentinel, validate the source spelling as
text and cast with overflow checks. Floating fields round directly to their
declared width, including underflow to zero. Parsed `nan` and `inf` require
an explicit finiteness check where the format requires finite values.
Validate other semantics such as positive identifiers, uniqueness and target
membership at the boundary that owns them.

### Preserve annotation types

Use `table.to_pandas(types_mapper=pd.ArrowDtype)` for CSV or Parquet
annotations. Keep Arrow-backed indexes and columns through joins and
alignment. Convert only at the destination, for example NumPy for
`AnnData.obsm` and circle radii. Do not recast an entire imported H5AD.
Mixing uint64 and int64 instance IDs in concatenation can promote to
float64 and lose identity. Use a narrower unsigned width when the source
range permits it. [Storage details](../../user-guide/spatialdata/tables.md)

### Keep point records lazy

Read the header, then call
`read_csv_blocks(path, header=header, schema=projection, context=context)`
for plain CSV. Supply a projected Arrow schema in output order. Validate
rows inside partitions and supply explicit Dask metadata. Physical lines
delimit records, so quoted multiline values fail on computation. A long
record can exceed a block target. Use source IDs for stable identity
because generated row labels depend on partitioning.

Convert coordinates to NumPy numbers within each partition. For feature
names drawn from a count matrix, call
`points.categorize_features(values, vocabulary, context=context, path=path)`
with the named feature column and the complete count vocabulary. It keeps
unused categories in source order. Missing or unknown features raise a
`ReaderFormatError` when the partition runs, with up to five distinct examples.
Preserve distinct records even at coincident coordinates.

Pass the normalized Dask frame to `points.parse_transcript_points()` with
`axes="xy"` or `axes="xyz"`, the feature key, any instance key and the
reader's transformations. Supply the context and path of the artifact that
declares the vocabulary. The helper checks Dask's categorical metadata before
`PointsModel.parse()` can scan the events. It passes `sort=False` for
independent partitions and suppresses only the corresponding index warning.
Use `sort=True` when the source guarantees ordered divisions.

## Expression, annotation storage and linkage

Keep expression eager and sparse in observation-by-feature order.
Use SciPy sparse arrays for arithmetic and return canonical finite
`scipy.sparse.csr_array` in `X`. Preserve exact identifiers and feature
order. Never densify sparse inputs.

| Source | Operation |
| --- | --- |
| 10x HDF5 or Matrix Market | `counts.h5.read_10x_h5()` and `counts.mtx.read_10x_mtx()` return CSR, observation frame and feature frame. HDF5 rejects duplicate coordinates. Matrix Market sums them exactly. Keep feature names, library metadata and scaling in the reader. |
| Other expression encodings | Use `table.sparse.as_csr_array()` for canonical storage. Where duplicates are allowed, sum deterministically and test overflow. |
| Nonnegative integer aggregation | Pass a proven upper bound on partial sums to `table.counts.count_accumulation_dtype()`. It returns float32 through 2²⁴, float64 through 2⁵³ and `None` above. Choose an exact fallback or fail. Call `finalize_count_arrays()` on related arrays together after aggregation and filtering. |
| Imported H5AD | Read an owned, in-memory table with `table.h5ad.read_owned_h5ad(path, context=context)`. After the final mutations, use `table.owned.normalize_owned_anndata()` for `X` and explicitly named expression layers. Preserve other layers and `raw`. Report collected duplicate summaries after successful assembly. |

For 10x HDF5, the full and axes-only decoders remove trailing fixed-width
padding and reject embedded NULs in the strings they read. Readers still
check required values, uniqueness and scientific meaning under the original
field names. MEX fields retain literal text, so check for embedded NULs
separately where required.

Pass `counts.h5.FEATURE_ID_COLUMNS` and any role-specific names as
`reserved` to `names.sanitize_column_names()` when repairing extra tags.
The decoder rejects exact conflicts with the three matrix columns. The
reader protects them from case variants and names that would become
identical after repair, even when the matrix lacks a probe ID column.

## Check identities before filtering

Identify which selected sources enumerate the complete population, which
can omit observations and which can repeat an owner. Check complete sources
for compatible identifiers and, before positional operations, matching order.
Check subset membership against a complete source when available. Do this
even when the caller requests an unlinked table or only spatial elements.

In Xenium, barcodes, the cells file and native cell IDs share an order.
Simplified cell polygons can omit cells. Multiple nucleus polygons can share
one owner. Validate these relationships before dropping invalid polygons,
then require exact membership for the final table target. An unknown owner
is a source error even if the polygon would be dropped.

Keep the original axes available to products that use the full population.
For example, transcript categories follow all source features even if the
table contains only gene expression. For points alone, the shared
`counts.h5.read_10x_h5_axes()` and `counts.mtx.read_10x_mtx_fields()`
avoid decoding expression. Apply the same identifier checks to either read
path. Align secondary analysis by barcode before applying the same row
selection to expression, observations and projections.

## Choose the table target

Choose a target with a unique instance per observation. Check acquisition
identity before joining local IDs. A cell can have several slice polygons,
so [Pyxa](../../readers/pyxa.md) links counts to one centroid per cell.

1. Complete row and feature selection, scaling, geometry drops and target
   construction. Reserve the linkage columns and check for stale imported
   `uns["spatialdata_attrs"]`. For H5AD inputs, import `CategoricalPalettes`
   from `table.h5ad`. After removing unwanted source columns and before
   repairing names, call `palettes = CategoricalPalettes.capture(table)`.
   Preserve the order of retained columns and top-level `uns` keys.
2. Add categorical regions with the exact emitted keys and the final
   instance IDs. Each declared region must occur. Region and instance
   pairs must be unique and non-null. For a single target, use
   `table.annotations.constant_categorical(target, len(obs))`.
   Append generated fields, then call
   `palettes.validate(table, context=context, path=path)` on imported H5ADs.
   A column and its palette can be renamed together. A generated column
   cannot claim a previously unused palette.
3. Call `table.annotations.prepare_anndata_dataframe()` once per owned
   `obs` and `var` after the last mutation. Allow floating nulls to become
   NaN only when the schema equates them. Normalize imported expression.
4. Import `TableLinkage` from `table.membership` and `parse_linked_table`
   from `table.linkage`. Link each finished table once. Supply independent
   materialized target indexes for exact membership checks.

For example, Curio builds circles with bead IDs as the index. Its
`_tables.py` finishes the table as follows. Here `CIRCLES` is
`"spot_circles"` and `LINK_COLUMNS` is `("region", "bead_id")`.

```{literalinclude} ../../../src/spatialdata_io/readers/curio/_tables.py
:language: python
:start-at: circles = make_circles(
:end-at: return linked, circles, duplicates
:dedent: 4
```

For lazy labels without an independent ID index, validate against available
metadata such as the mask dtype. Keep the pixels lazy. An ID in range does
not prove a pixel exists. Check known source pixels in the fixture.
[ISS table and mask](../../readers/iss.md#anndata-tables)

## Write an AnnData position declaration

Use `spatialdata_io._positions.set_position_metadata()` to attach the complete
set of coordinate descriptions to an owned table. The helper owns the
`uns["spatialdata_io_positions"]` key and schema version. It replaces the
previous declaration and removes it if the mapping is empty. The reader owns
the meaning of each array. Align coordinate rows to the **final**
`obs` order. Canonical `obsm["spatial"]` requires finite float64 XY micrometres,
the source definition of the position, and an established frame for every row.
For example, Xenium records the vendor cell centroid in a single frame.
Here `table` is the reader's AnnData with the XY coordinates already stored
in `table.obsm["spatial"]`. The declaration describes that array and does
not transform its values.

```python
from spatialdata_io._positions import FixedFrame, set_position_metadata

description: FixedFrame = {
    "axes": ["x", "y"],
    "units": "micrometer",
    "position": "vendor cell centroid",
    "frame": "global",
    "calibration": {"global": "Xenium cells x_centroid/y_centroid in micrometres"},
}
set_position_metadata(table, {"spatial": description})
```

For row-specific frames, use `RowFrames` with `frame_key` in place of `frame`. It names a
categorical string observation column. Key physical calibration evidence by
frame. Keep pixel or grid positions under their respective native keys, or in
documented source columns. Preserve an unverified imported `spatial` array
exactly as `spatial_source` without inventing a declaration for it. Check for
occupied destinations before writing. If any contributing sample lacks
calibration, retain all rows and their native data and omit canonical `spatial`.

Choose the conversion that matches the source definition. For zero-based
regionprops centroid indices, `centroids.scale_regionprops_centroids()` shifts
to pixel centres and applies validated XY spacing on an owned float64 array.
Vendor-reported cell centres can have a different origin. Test native and
physical values, XY order, frame membership and preservation after a Zarr round
trip. Table linkage is recorded separately in `uns["spatialdata_attrs"]`.
[AnnData fields in reader output](../../user-guide/spatialdata/tables.md#where-to-find-annotations-and-positions)

## 10x matrix orientation

A standalone 10x HDF5 matrix stores features by barcodes in CSC. The shared counts
reader returns barcodes by features in CSR. Native Atera AnnData ZIPs already have
cells on the first axis, including the optional CSC file optimized for feature
selection. For three cells and four features both Atera stores describe a 3 × 4
matrix. Validate both annotated axes before reading a projected CSC column and
keep the authoritative CSR annotations. [Atera reader](../../readers/atera.md)
