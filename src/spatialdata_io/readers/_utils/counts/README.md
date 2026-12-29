# 10x counts

[Shared utilities](../README.md) · [Reader guide to 10x matrices](../../../../../docs/development/implementation/tables.md#10x-matrix-orientation)

Both decoders return an owned tuple of canonical CSR counts, a pandas barcode
frame, and a pandas feature frame. The matrix is observation by feature and
both axes retain source order. [Count storage](../table/README.md#count-accumulation-and-completed-families)
uses float32 through 2²⁴ and float64 through 2⁵³. Larger integer counts
raise. Floating HDF5 counts must already be finite, nonnegative and integral.
The decoders close every source they open before returning.

## HDF5

[`read_10x_h5()`](h5.py) reads a single-genome legacy group or a modern
`matrix` group, including probe IDs and feature annotations.
Feature-by-barcode CSC storage supplies the observation-by-feature CSR
buffers directly. Duplicate entries, misaligned annotations and pointers that
leave counts unreferenced are malformed. The decoder skips nested metadata
groups.

Full and axes-only reads check each required entry they access. A missing
entry raises `ReaderFormatError` with its HDF5 path, for example
`/matrix/features/name`. A soft or external link raises a distinct
diagnostic because the entry must be a hard link in the count file.
Even a local dataset must store its own data. Virtual datasets and
external data storage are rejected.

Both reads return the optional integer matrix version. As in the
[Space Ranger loader](https://github.com/10XGenomics/spaceranger/blob/main/lib/python/cellranger/matrix.py#L1239-L1270),
version 1 uses a legacy genome and version 2 uses `matrix`. For unversioned
files the group layout determines which fields to read. An unfamiliar positive
version uses the same layout checks and warns once after decoding. Visium and Visium HD
also check the declaration when inspecting run identity before loading counts.

In a modern matrix, `features/id` supplies `gene_ids` unless `features/gene_id`
is present. In that case `gene_id` supplies the target genes and `id` supplies
`probe_ids`. Only `features/feature_type` supplies `feature_types`. Extra
datasets with any of these three output names are rejected even when
`probe_ids` is absent. Readers reserve `FEATURE_ID_COLUMNS` when repairing
other tag names.

Both full and axes-only reads remove trailing NUL padding from fixed-width
strings and reject embedded NULs in every text vector they decode. H5AD
cannot store these characters. Full reads check identifiers, feature types
and extra text tags before feature selection. Readers enforce nonempty
identifiers where required. Empty text tags are valid. Boolean tags remain
boolean and numeric tags are represented as text.

## Matrix Market

[`read_10x_mtx()`](mtx.py) takes the three validated members in `MtxFiles`.
The layout declares gzip compression separately for each path, using the source name
even when path validation resolves a symlink to a differently named file.
For extracted files, diagnostics identify the original archive member.

The layout also declares whether the feature TSV has the two legacy fields
or includes the modern feature-type field. Barcode, feature ID and symbol
fields are literal UTF-8 strings, including quotes, leading zeros and
null-like text. Every projected field must be free of NUL characters,
including trailing NULs. Unselected fields are skipped.

The decoder supports general and lower-triangular symmetric integer
coordinate matrices. It checks record count, one-based coordinates, decimal
integer spelling and nonnegative counts before combining repeated
coordinates. Arrow parses complete lines from 4 MiB source blocks. A single
record must fit in one source block. Native buffers grow as records are
parsed, and the source block size bounds Arrow buffers. The returned
sparse array is eager.

## Projections

`read_10x_h5_axes()` and `read_10x_mtx_fields()` give Xenium transcript-only
reads the feature vocabulary and barcodes without decoding expression or
additional feature annotations.
