# Implement tables and transcript points

## Tabular sources and execution

Declare Arrow types and field roles in the reader's `_schemas.py`. Pair a
version-specific artifact with its types in layout discovery. Derive dynamic
features from the validated header and evidence that identifies expression
columns. Validate missing, duplicate and additional columns, support arbitrary
order for named fields where the format allows it, and retain any documented
positional roles.

| Source | Storage and parsing |
| --- | --- |
| Eager CSV annotations | Read headers through `csv.header.csv_header()` with duplicate-name rejection. Use `pyarrow.csv.read_csv()` with explicit projection, types and null options. Wrap the read in `csv.header.csv_errors()`. |
| Wide CSV expression | Use `pyarrow.csv.open_csv()` with an explicit source block size and the same conversion options. Wrap iteration in `csv.header.csv_errors()`. Convert each typed batch to sparse storage before reading the next batch. |
| Lazy point CSV | Use `csv.blocks.read_csv_blocks()` with the full validated header and projected schema for uncompressed sources. The physical-record decoder `csv.records.parse_csv_records()` also accepts independent decompressed partitions. `csv.streams.open_csv_stream()` owns sequential plain or gzip streams. |
| Parquet | Inspect the footer and physical types with Arrow, project supported columns and use checked casts or projected batches. |
| Native numerical inputs | Keep HDF5 numeric data, FCS buffers and expression batches in Arrow or native numerical arrays until numerical or sparse construction. |

### Parse CSV values

For eager CSV reads, set `column_types`, `include_columns`, `null_values`
and `strings_can_be_null` explicitly. With `null_values=[]` and
`strings_can_be_null=False`, text retains its literal spelling, including
empty strings and strings such as `NA`. Validate required values separately
from Arrow's schema metadata. Enable `newlines_in_values` for eager formats
that permit quoted multiline records. Shared lazy CSV partitions use physical
lines, so multiline records fail on computation. Generated point row labels depend on partition boundaries and are unique within
the file. Use source identifiers for stable identity. An oversized record may
exceed the target size of a lazy CSV block. For eager numerical batches,
record the source block size, required record bound and declared value width
when estimating peak allocation.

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

Build pandas annotations from Arrow with `types_mapper=pd.ArrowDtype`. Use
Arrow-backed indexes and columns for alignment until the destination requires
a concrete representation. For `PointsModel`, convert coordinates to NumPy
numbers and supply known categories for a categorical feature key. The
`points.categorize_features()` helper uses an existing vocabulary's order
and returns `None` for unknown or missing values. The reader decides what
those values mean. For `AnnData.obsm` and expression, use supported NumPy and
SciPy storage.

## Expression, annotation storage and linkage

| Boundary | Contract |
| --- | --- |
| `counts` | `counts.h5.read_10x_h5()` and `counts.mtx.read_10x_mtx()` return the same three components, a canonical CSR array and the observation and feature frames. The reader chooses feature naming and constructs AnnData. HDF5 rejects duplicate matrix coordinates. Matrix Market duplicate records are summed exactly. Readers own feature selection, library metadata, additional aggregation and identifier semantics. |
| `table.sparse.as_csr_array()` | Establish canonical finite CSR sparse-array storage. Use sparse arrays during numerical work. Keep row and feature order and avoid densifying expression. |
| `table.counts.count_accumulation_dtype()` and `table.counts.finalize_count_arrays()` | Prove exact nonnegative integer accumulation using a bound on the sum, and choose the final storage after arithmetic and filtering. Pass related count arrays, such as genes and blanks, together. Integer and mixed storage use float32 through 2²⁴ and float64 through 2⁵³, and raise above that range. A family already stored in one floating dtype is validated at source precision and may be narrowed when the values fit. |
| `table.owned.normalize_owned_anndata()` | Normalize `X` and the specified expression layers of an owned in-memory table. Dense numeric arrays and CSR/CSC storage are accepted. Integer duplicates are additive and must reduce and promote exactly. An optional summary collector allows the reader to report unexpected duplicate normalization after successful assembly. Unrelated layers, aligned mappings and imported `raw` keep their source semantics. |
| `table.annotations.validate_categorical_palettes()` | When sanitizing imported columns and `uns` keys, preserve each categorical column’s association with its `<column>_colors` entry. Appended categories must not claim an imported palette. |
| `table.annotations.prepare_anndata_dataframe()` | After the final annotation mutations, adapt the owned Arrow-backed `obs` or `var` frame and index once for AnnData. Preserve integer width and signedness, text and missingness. Permit conversion of Arrow floating nulls to NaN only where the schema explicitly equates them. |
| `table.linkage.parse_linked_table()` | After filtering, order, identifiers and targets are final, link each table once using `TableLinkage`. The declared regions must occur and region/instance pairs must be unique and non-null. Supply independently available target indexes to validate exact set membership per region. For lazy labels, use available metadata such as the label dtype and keep pixel reads lazy. |

Choose identifier widths from the format. Validate before casting. A table
with uint64 instance IDs cannot be concatenated directly with an int64
instance column, because NumPy promotes the pair to float64. Source domains
that fit in uint16 or uint32 can use those widths and combine with int64
without promotion to floating point. [Table linkage and storage](../../user-guide/spatialdata/tables.md)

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

Identify what one observation represents and which element supplies a unique
instance for that observation. A vendor instance mask can supply the target
when the format defines the correspondence. For Pyxa, counts and XYZ centroids
independently enumerate the same cells. A cell can have many slice polygons
and disappear entirely when sampled on a coarse voxel grid. The counts
therefore stay linked to centroids across optional selections.

Establish acquisition identity before linking by a field-of-view number and
cell ID. In CosMx, both can repeat in another acquisition. Also check which
coordinate system users can query through the target. For example, a CODEX
mask can use the table's cell IDs while its registration to the measured
centroids is unknown. The centroids still support queries in the table frame.
[CosMx file selection](../../readers/cosmx.md#selecting-elements) · [CODEX mask linkage](../../readers/codex.md#link-segmented-cells-to-a-mask)

A positive integer assigned to a source cell lets users look up a raster
value in the table. The mapping alone cannot establish that the chosen grid
contains a voxel with that value. Preserve source molecule assignments even
when coordinates coincide, since records can carry distinct cell IDs. Where the
producer supplies per-cell counts, comparing them by cell and feature gives
an independent check on the interpretation. [Pyxa cell expression](../../readers/pyxa.md#anndata-tables)

## Write an AnnData position declaration

Use `spatialdata_io._positions.PositionsMetadata` and `POSITIONS_KEY` when
constructing an owned reader table. Align coordinate rows to the **final**
`obs` order. Canonical `obsm["spatial"]` requires finite float64 XY micrometres,
the source definition of the position, and an established frame for every row.
For example, Xenium records the vendor cell centroid in a single frame.
Here `table` is the reader's AnnData with the XY coordinates already stored
in `table.obsm["spatial"]`. The declaration describes that array and does
not transform its values.

```python
from spatialdata_io._positions import POSITIONS_KEY, PositionsMetadata

positions: PositionsMetadata = {
    "schema_version": 1,
    "coordinates": {
        "spatial": {
            "axes": ["x", "y"],
            "units": "micrometer",
            "position": "vendor cell centroid",
            "frame": "global",
            "calibration": {"global": "Xenium cells x_centroid/y_centroid in micrometres"},
        }
    },
}
table.uns[POSITIONS_KEY] = positions
```

For row-specific frames, supply `frame_key` in place of `frame`. It names a
categorical string observation column. Key physical calibration evidence by
frame. Keep pixel or grid positions under their respective native keys, or in
documented source columns. Preserve an unverified imported `spatial` array
exactly as `spatial_source` without inventing a declaration for it. Check for
occupied destinations before writing. If any contributing sample lacks
calibration, retain all rows and their native data and omit canonical `spatial`.

At the [legacy AnnData boundary](../../user-guide/spatialdata/legacy_anndata.md), standalone
`spatial` denotes the selected pixel or physical XY. Move the version 1
declaration with its embedding. Restore pixels to `spatial_pixels` on import.
Require explicit units for undeclared coordinates without embedded images.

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
