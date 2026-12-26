# Curio Seeker

{func}`spatialdata_io.curio` reads one sample from the Seeker Primary
Analysis Pipeline. Each expression row describes a capture bead.

## Input

Pass a sample directory containing one `<sample>_anndata.h5ad` from the
primary pipeline. Check that `obsm["X_spatial"]` still holds the original XY
pixels. A later processing step can change the origin or units while keeping
the same key, which would invalidate the [calibration](#coordinates-and-transformations).

## Quick conversion

Choose one method and a new output directory. Keep the input available
until writing finishes.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import curio

sdata = curio("sample")
sdata.write("sample.zarr")
```
:::
:::{tab-item} Command line
:sync: cli

```bash
python -m spatialdata_io curio -i sample -o sample.zarr
```
:::
::::

The store links the bead measurements in `table` to `spot_circles`.
[Reopen the store](../user-guide/spatialdata/saving.md) or check the
{option}`command options <python -m spatialdata_io curio --input>`.

### Inspect the result in Python

Use the bead ID to find the capture circle for an expression row.

```python
table = sdata.tables["table"]
first_bead = sdata.shapes["spot_circles"].loc[table.obs["bead_id"].iloc[0]]
print(table.obsm["spatial"][0])
```

The printed pair gives the first bead's centre in micrometres. The circle
itself uses native pixels. The default keeps embedded H5AD analysis and
skips all external reports, even malformed ones. To include cluster assignments
and metrics, [select all four reports](#selecting-elements).

## Output

The reader always returns a linked pair.

| Element | Contents |
| --- | --- |
| `tables["table"]` | Bead-by-feature AnnData in the original H5AD row and feature order |
| `shapes["spot_circles"]` | One nominal capture circle per bead, indexed by the same bead IDs in the same order |

### Import metadata

Read the sample ID from `sdata.attrs["spatialdata_io"]["dataset"]["sample_id"]`.
It preserves the exact prefix before `_anndata.h5ad` in the staged filename,
even when the file links to a differently named target. The import record
also identifies the reader and package version. These files supply no
reliable dataset format version.

[Saving the table separately](../user-guide/spatialdata/saving.md#inspect-import-metadata)
keeps its positions and selected analysis reports. The sample ID and circles
remain in the SpatialData store.

### AnnData tables

| Field | Contents |
| --- | --- |
| `X` | Imported expression as a finite, canonical SciPy CSR array. The reader makes no assumption about prior normalization. |
| `obs["region"]`, `obs["bead_id"]` | Categorical target `spot_circles` and the original `obs_names` matching the circle index |
| `obsm["spatial_pixels"]`, `obsm["spatial"]` | Native XY pixels and float64 XY micrometres in `global`, described in `uns["spatialdata_io_positions"]` |
| `obs["cluster"]` with analysis | Categorical assignments matched by bead ID, with categories in first appearance order after alignment |
| `var` with analysis | Additional float64 Moran statistics in report column order. Unlisted features have NaN values. |
| `uns["curio_metrics"]` with analysis | Ordered DataFrame of `Metric`, `Value` and `Category` strings |
| `uns["curio_cluster_features"]` with analysis | Complete defining-feature report as an ordered text DataFrame |

Other H5AD annotations, embeddings, layers, pairwise arrays and `raw` are
retained. Imported clusterings such as `seurat_clusters` remain independent
of the external assignments.

## Supported layouts

The first file is required. Select `analysis=True` to require the other four
files from the same sample and run.

```text
sample/
├── sample_anndata.h5ad
├── sample_cluster_assignment.txt
├── sample_Metrics.csv
├── sample_variable_features_clusters.txt
└── sample_variable_features_spatial_moransi.txt
```

Only the immediate directory is searched. Multiple matching H5ADs are
ambiguous. The staged H5AD filename determines the exact companion names,
even when it is a symbolic link. Files with other prefixes cannot satisfy
a missing report. The default [path policy](../user-guide/spatialdata/paths.md) confines
resolved files to the sample directory. Use `path_policy="relaxed"` for
staged links to external files.

Trekker, merged or reprocessed samples, uppercase `X_SPATIAL` exports,
standalone matrices and raw bead maps are outside this profile.

## Selecting elements

The table and circles always describe the same population. The optional
`analysis` flag adds annotations to the table. Use it when the four reports
follow the [schemas below](#external-reports) and come from the same run.
Matching filenames alone cannot establish that relationship.

```python
from spatialdata_io import curio

sdata = curio("sample", analysis=True)
table = sdata.tables["table"]
print(table.obs[["bead_id", "cluster"]].head())
print(table.uns["curio_metrics"])
```

## Coordinates and transformations

The primary `obsm["X_spatial"]` must contain one finite `(x, y)` pair per
bead in a dense array of shape `(n_obs, 2)`. Floating types through float64
are supported. Integer coordinates must lie in the inclusive range
[−2⁵³, 2⁵³] so circle centres can represent every integer in that range.
An optional `obsm["spatial"]` must contain exactly the same native values.
An existing `spatial_pixels` or `X_SPATIAL` key raises an error.

The native array moves to `obsm["spatial_pixels"]` in the `seeker_pixels`
frame, preserving dtype, axis order, signs and origin. The manufacturer's
approximate calibration of **0.647 µm per pixel** maps both axes to
`global`. For example, (−9253.7, 14319.3) pixels gives approximately
(−5987.1439, 9264.5871) µm in `obsm["spatial"]`.

Circle centres use native pixels. The radius is `5 / 0.647` pixels, based
on the nominal 10 µm bead diameter. The XY scale to `global` therefore
gives a radius of 5 µm. Distinct beads may share a centre. These circles
represent capture sites. They provide no cell segmentation or registration
between samples.

## Format-specific behavior

### Expression and IDs

`X` must have at least one bead and one feature. Both indexes must contain
unique, nonempty string IDs as decoded by AnnData, which may convert numeric
indexes to strings. Dense input is accepted. Duplicate sparse entries are
summed with a warning. Integer sums retain the original dtype when possible,
promote to an exact float32 or float64 representation when necessary, and
fail if neither can preserve the values.

### External reports

Check each report against the fields below before enabling `analysis=True`.
The manufacturer lists these four files. Their combined schemas have been
verified only on synthetic exports so far.

| Report | Required fields and interpretation |
| --- | --- |
| Cluster assignments | Headerless TSV with exactly two nonempty fields, bead ID then cluster label. Each H5AD bead must appear exactly once. |
| Metrics | CSV with `Metric`, `Value` and `Category` in any order. Additional fields are validated and discarded. Require at least one row and a unique pair of nonempty category and metric names per row. Empty values remain empty strings. |
| Defining features | Named TSV. Retain all fields, repeated rows and original order. Empty fields become missing values. A header alone is valid. The feature and cluster namespaces are unverified, so this report is stored without a join. |
| Moran statistics | TSV with feature IDs in the first field, whose header may be empty. IDs must be a unique, nonempty-string subset of `var_names`. Gene symbols in other fields are ignored for matching. Require at least one named statistic. A header alone leaves all statistics missing. |

Files use UTF-8 with an optional BOM, LF or CRLF and no NUL characters.
Named headers occupy one physical line and must be unique and nonempty
apart from the Moran exception. Records must match the full width.
Quoted data may span lines. Empty physical records are skipped. Strings
retain literal spellings such as `007`, `NA` and `TRUE`.

Use finite float64 statistics. Decimal numbers and exponents can have
surrounding spaces or tabs. Very small values can round to zero. Empty statistics, NaN, infinity,
hexadecimal, booleans and digit separators are rejected.

### Names and failures

An observation index named `bead_id` is supported. Existing columns or
metadata occupying generated fields raise an error. Analysis fields are
reserved only when selected. Moran names must avoid both the original and
repaired feature columns and the feature index name. Invalid SpatialData
names and case-only collisions in annotations or top-level `uns` keys
are repaired with a warning. Curio rejects changes that detach an imported
`uns["<column>_colors"]` palette or assign it to another categorical column.
For example, an unused `cluster_colors` key conflicts with the generated
`cluster` column when `analysis=True`.

Direct annotation and index names, top-level mapping keys and stored
report columns cannot be `zarr.json`. Defining-feature headers also exclude
`_index`, `.`, `..` and names containing `/`. Metric labels are values, so
`median reads/UMI` is valid. Nested inherited metadata and `raw` remain
subject to AnnData's storage restrictions.

## Performance and memory

Allow enough memory for the H5AD, selected reports and one circle per bead.
Dense expression needs extra memory during conversion to sparse counts.

## CLI examples

To include all four reports from the same run with the table and circles,
add `--analysis` and use a fresh destination.

```bash
python -m spatialdata_io curio --input sample --output analysis.zarr --analysis
```

## References

- Takara Bio, [Cloud Analysis of Seeker and Trekker Data, pages 13–14](https://knowledgebase.curiobioscience.com/wp-content/uploads/2025/05/Cloud-Analysis-of-Seeker-and-Trekker-Data-User-Manual-050525cb.pdf#page=13)
- Takara Bio, [Seeker coordinate units and conversion](https://help.takarabio.com/36168/kb/article/137541/what-is-the-unit-of-the-spatial-coordinates-from-the-seeker-primary-analysis-pipeline-how-do-i-convert-them-to-m)
  and [nominal spatial resolution](https://help.takarabio.com/36168/kb/article/135263/what-is-the-spatial-resolution-of-the-curio-seeker-tile)
- Public samples [GSM9057740](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9057740)
  and [GSM8970260](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM8970260)
  illustrate differing embedding conventions. Only the former's `X_spatial`
  convention is covered here.
