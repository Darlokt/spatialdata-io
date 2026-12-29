# Table storage and linkage

[Shared utilities](../README.md) · [Reader guide to tables](../../../../../docs/development/implementation/tables.md#expression-annotation-storage-and-linkage)

The package works on in-memory values. Its operations differ in who owns
the inputs and when a failure can leave a result partially updated.

| Operation | Ownership and mutation |
| --- | --- |
| [CSR conversion](sparse.py) | Borrows input. The output can share storage. |
| [Count storage](counts.py) | Reuses suitable owned arrays and can share index buffers after conversion. |
| [H5AD name repair](h5ad.py) | Records palette ownership and renames retained annotations in place. |
| [Expression normalization](owned.py) | Replaces selected slots in an owned AnnData sequentially. |
| [Annotation preparation](annotations.py) | Replaces Arrow storage in an owned frame sequentially. |
| [Linkage](linkage.py) | Checks membership before passing the owned table to SpatialData. |

## Canonical CSR storage

`as_csr_array()` produces a finite two-dimensional SciPy CSR array with
sorted indices and no duplicate coordinates. It accepts plain NumPy arrays
and two-dimensional SciPy sparse arrays or matrices. Restricting the
inputs prevents implicit computation of lazy or backed values. Sparse
inputs stay sparse. Floating values are checked in bounded batches.

For CSR and CSC, a fresh wrapper validates the compressed structure and
recomputes canonicality independently of the caller's cached flags.
Checks cover buffer lengths, pointer endpoints, monotonicity and active
index bounds. Unused capacity can be trimmed on the wrapper. Other sparse
formats go through COO and are grouped by row before reduction so a
conversion cannot silently sum duplicates in a narrow source dtype.

A compatible canonical CSR array can pass through unchanged. A CSR matrix
or row-ordered COO input can also share buffers with the result. Sorting
and duplicate summation use independent storage. Callers that need to
mutate the output independently must copy it.

## Imported sparse duplicates

[_duplicates.py](_duplicates.py) copies CSR or CSC input into owned CSR
storage and sorts each row. Rows with unique coordinates need no addition.
For repeated integer coordinates, the reducer scans row lengths in bounded
batches. The longest row and the smallest and largest values bound every
partial sum. If the source dtype cannot cover that range, the reducer
uses int64 or uint64.

When the bound exceeds 64 bits, the reducer checks the positive and
negative subtotals separately for each repeated coordinate. This allows
extreme values at unrelated coordinates. It also catches unsafe
cancellation. For example, `[INT64_MAX, 1, -1]` sums to `INT64_MAX`,
but adding the first two values would overflow.

Only the value buffer is cast before summation. Casting the whole sparse
array could let SciPy combine duplicates before the checked reduction.

Completed sums retain the original integer dtype when possible. Otherwise
every result, including unaffected entries, must be exactly representable
in float32 or, failing that, float64. Inexact promotion raises. Explicit
zeros remain stored. Floating and boolean inputs keep their own arithmetic.

`normalize_owned_anndata()` can collect `SparseDuplicateSummary` values
for each affected slot, with the number of combined entries and both
dtypes. Collecting summaries leaves the arithmetic unchanged. Readers
[report imported duplicates](../../../../../docs/development/implementation/tables.md#import-an-h5ad)
after successful assembly.

## Count accumulation and completed families

[Count arithmetic](counts.py) uses a stronger guarantee for nonnegative
integer counts. An accumulator must represent every integer through the
bound on partial sums. For example, 2²⁴ + 2 is representable in float32,
but 2²⁴ + 1 is not. A bound of 2²⁴ + 2 therefore requires float64.
`count_accumulation_dtype()` accepts a Python integer bound and returns
`None` above 2⁵³ so the reader can choose a fallback or fail.

`finalize_count_arrays()` checks the active values of related canonical
CSR arrays for finite, nonnegative integers. The family maximum selects
one storage dtype, float32 through 2²⁴ or float64 through 2⁵³. Larger
integer or mixed-storage families fail. A family already stored in one
floating dtype can narrow to float32 for small counts. Widening cannot
recover earlier rounding, so such a family never widens.

Conversion preserves explicit zeros, order, shapes and sparse index widths.
Converted arrays own new values and can share the original structural
buffers. For dense uint64 Arrow input, `count_batch_to_csr()` limits the
temporary dense tensor to one projected batch. The reader controls the
[batch size](../../../../../docs/development/implementation/tables.md#bound-wide-expression-batches).

## Owned AnnData expression

[owned.py](owned.py) rejects views and backed tables before accessing
expression. It checks all requested layer names before changing any slot,
then normalizes `X` when present and each selected layer in turn. Owned
expression accepts dense NumPy or compressed CSR/CSC storage. Other layers,
`raw`, annotations and aligned mappings stay unchanged. Sequential
conversion limits peak memory. A failure in a later slot requires
discarding the partially converted table.

## H5AD names, palettes and storage keys

[`sanitize_h5ad_names()`](h5ad.py) captures palette ownership before
repairing `obs` and `var` column names and top-level `uns` keys. Each
namespace has its own reserved names. [Name repair](../names.py) sets
aside usable spellings before assigning suffixes, so an earlier repair
cannot displace a later valid name. For example, `cell type` followed by
`cell_type` becomes `cell_type_1` followed by `cell_type`.

The returned snapshot identifies a categorical column and its palette
by axis, column position and position of the `uns` key. Renaming both
`cell type` and `cell type_colors` together preserves their association.
After the reader appends derived fields, `palettes.validate(table)`
detects lost, redirected or newly claimed palettes. For example, adding
a categorical `region` column cannot claim an existing `region_colors`.

Index conflicts can arise during repair or later when a reader changes
identifiers, adds columns or converts dtypes. With `protect_index=True`,
repair rejects a new match such as `gene id` becoming `gene_id` beside
an index named `gene_id`. Existing matches pass this check. On a prepared
frame, `validate_storage_key()` accepts a shared name only if the column
equals the index in values, order and dtype. The
[reader's index policy](../../../../../docs/development/implementation/tables.md#import-an-h5ad)
determines which checks apply.

## Owned annotation frames

The `reject_nul()` check in [annotations.py](annotations.py) catches NUL
before text conversion can truncate a value. For slices, only the visible
UTF-8 byte range counts. Null entries can cover arbitrary bytes, so checks
on nullable arrays skip those entries.

`prepare_anndata_dataframe()` adapts general Arrow extension storage for
AnnData writers and SpatialData linkage. Columns, indexes and MultiIndex
levels follow the same rules.

| Arrow input | Final storage |
| --- | --- |
| Signed or unsigned integers without nulls | NumPy integers of the same width and signedness |
| Integers with nulls | Corresponding pandas nullable integer extension |
| Boolean without or with nulls | NumPy bool or pandas nullable boolean |
| Float32 or float64 without nulls | NumPy floats of the same width, preserving valid NaNs |
| Float32 or float64 with nulls | Rejected by default, including all-null columns |
| String or large string | pandas `StringDtype(storage="pyarrow")` |
| Decimal, nested, binary, temporal or other unsupported Arrow storage | `ReaderFormatError` |

Arrow distinguishes a null from a valid NaN. Only a schema that treats
both as missing can opt into `allow_float_nulls=True`. This replaces
nulls with NaN and preserves the width and existing NaNs.

The same frame retains column labels, order, index names, MultiIndex
codes and compatible arrays such as categoricals. AnnData separately
limits which indexes can be stored. Conversion can partially update a
frame before failure. The [persistence tests](../../../../../tests/integration/readers/_utils/table/)
check values, missingness and linkage across H5AD and Zarr.

## Linked tables

[membership.py](membership.py) checks that every declared region occurs
and that each `(region, instance)` pair is unique. The same instance can
occur in several regions. Independently materialized target indexes can
cover any subset of regions. For each supplied target the two sets of
identifiers must match exactly, regardless of order. Lazy label pixels
stay unread.

String and integer identifiers are distinct. Leading zeros matter and
booleans are invalid IDs. Integer target indexes, including categorical
indexes, can differ in width or signedness if all values fit the table
dtype. Temporary comparison arrays use that dtype to avoid lossy promotion
of mixed signed and unsigned integers. Borrowed indexes stay unchanged.

[linkage.py](linkage.py) rejects existing linkage metadata and unexpected
target names before calling `TableModel.parse()` once. Membership failures
leave the table unchanged. A failure inside the public parser can leave
the table partially mutated.
