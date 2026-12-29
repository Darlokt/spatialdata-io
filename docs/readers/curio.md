# Curio Seeker

Use {func}`spatialdata_io.curio` to link each bead's expression to its
capture site in one Seeker sample.

## Input

Pass a folder containing one `<sample>_anndata.h5ad` from the Seeker
Primary Analysis Pipeline. Check that `obsm["X_spatial"]` still contains
the original XY pixels. If a later analysis changed their units or origin,
the bead positions will be wrong.

The default reads the H5AD, including embedded analyses. You can also
[include four external reports](#include-the-four-analysis-reports).

## Quick conversion

Choose one method and a new output directory.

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

The store contains `table` and `spot_circles`.
[Reopen the store](../user-guide/spatialdata/saving.md#reopen-the-store)
or check the {option}`command options <python -m spatialdata_io curio --input>`.

### Inspect the result in Python

Use `sdata` from the Python tab or set `sdata = stored` after reopening.
Look up the first bead by ID and compare its centre in pixels and micrometres.

```python
table = sdata.tables["table"]
bead_id = table.obs["bead_id"].iloc[0]
circle = sdata.shapes["spot_circles"].loc[bead_id]
print(bead_id, circle.geometry.coords[0], "pixels")
print(table.obsm["spatial"][0], "µm")
```

Each pixel corresponds to approximately **0.647 µm** on both axes.
For example, (−9253.7, 14319.3) pixels becomes (−5987.1439, 9264.5871) µm.

## Output

`tables["table"]` and `shapes["spot_circles"]` always describe the same
beads in H5AD order. The circles represent capture sites with a nominal
diameter of 10 µm. Distinct beads can share a centre, so match by ID.

### AnnData tables

| Field | What you get |
| --- | --- |
| `X` | Imported bead-by-feature expression as a sparse CSR array in source order. Check the pipeline settings for normalization. |
| `obs["region"]`, `obs["bead_id"]` | `spot_circles` and the original observation name matching the circle index |
| `obsm["spatial_pixels"]` | Original `X_spatial` values, dtype and origin in `seeker_pixels` |
| `obsm["spatial"]` | Float64 XY positions in `global` micrometres |

The reader keeps other annotations, embeddings, layers and `raw`.
Allow memory for the full H5AD, one circle per bead and any selected reports.
Dense expression needs extra memory during [sparse conversion](../user-guide/spatialdata/tables.md#raw-count-precision).

### Coordinates and transformations

Circle centres and radii use native pixels. The scale from `seeker_pixels`
to `global` gives a radius of 5 µm. Register separate samples before
overlaying them. A shared frame name alone cannot align their origins.

## Include the four analysis reports

Use `analysis=True` when **all four reports come from the same run**.
This adds annotations to the table and keeps existing clusterings such
as `seurat_clusters` separate. The [report formats](#report-formats) below
are covered by synthetic fixtures. The public sample used for end-to-end
testing includes only the H5AD.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import curio

sdata = curio("sample", analysis=True)
print(sdata.tables["table"].obs[["bead_id", "cluster"]].head())
sdata.write("analysis.zarr")
```
:::
:::{tab-item} Command line
:sync: cli

```bash
python -m spatialdata_io curio -i sample -o analysis.zarr --analysis
```
:::
::::

| Report | Where to find it |
| --- | --- |
| Cluster assignments | `obs["cluster"]`, matched by bead ID, with categories in first appearance order |
| Metrics | `uns["curio_metrics"]`, an ordered table of text values |
| Defining features | `uns["curio_cluster_features"]`, kept in report order without joining to genes |
| Moran statistics | Float64 columns in `var` and an optional boolean flag, matched by feature ID. Unlisted features have missing values |

## Supported layouts

Only the first file is required by default. Keep the same filename prefix
on every report. The reader searches the immediate folder only.

```text
sample/
├── sample_anndata.h5ad
├── sample_cluster_assignment.txt
├── sample_Metrics.csv
├── sample_variable_features_clusters.txt
└── sample_variable_features_spatial_moransi.txt
```

Trekker, merged samples, raw bead maps and exports with `X_SPATIAL`
use different conventions.

### Import metadata

`sdata.attrs["spatialdata_io"]["dataset"]["sample_id"]` holds the prefix
before `_anndata.h5ad` in the [staged filename](../user-guide/spatialdata/paths.md).
[Saving only the table](../user-guide/spatialdata/saving.md#inspect-import-metadata)
keeps the reports and coordinates. The sample ID and circles stay in SpatialData.

:::{dropdown} Check a rejected H5AD

Use a nonempty expression matrix with finite values. Both `obs` and `var`
must be present with unique, nonempty bead and feature IDs. `X_spatial`
needs one finite XY pair per bead in a dense array. Use floats up to
float64 or integers from −2⁵³ through 2⁵³.
If `spatial` exists it must match `X_spatial` exactly. Keep `spatial_pixels`
free for the original coordinates. Case variants of these three keys
are ambiguous and cause an error.

Check for existing columns or metadata with generated names. For example,
an unused `cluster_colors` palette conflicts with a new `cluster` column.
The reader warns when repairing annotation names and rejects changes that
would reassign a palette. Avoid `zarr.json` as a storage key.
:::

### Report formats

Use the metrics header to identify which set of files you have. The reader
uses it to interpret the two feature reports together. Mixing layouts can
shift an entire row by one column, so an unexpected field count fails.

| Report | R output from the linked pipeline scripts | Named-column layout |
| --- | --- | --- |
| Metrics CSV | First header field blank, with `Values` and `Category`. The first field of each row is the metric name. | `Metric`, `Value` and `Category` in any order |
| Defining features TSV | Include `gene` and `cluster`. Every row starts with a unique, nonempty row name **without a header field**. It becomes the report index. | Each field has a column name |
| Moran TSV | Include `MoransI_observed`. Each row starts with a feature ID **without a header field**. The optional `moransi.spatially.variable` flag takes `TRUE` or `FALSE`. | The first field holds feature IDs and has a header field, which may be blank. Supply at least one named statistic. |

Both layouts use the same headerless cluster assignment TSV. Include
each bead exactly once with its ID followed by a nonempty cluster label.
If an analysis covers only a subset of the beads, read the H5AD alone.

:::{dropdown} Check report values

- Use UTF-8 and unique, single-line headers. Text such as `007` and `NA`
  stays literal. Quoted values can span lines.
- Metrics need at least one row. Category and metric pairs must be unique
  and nonempty. Empty values stay empty. Extra fields are checked for valid
  text and omitted. Both layouts yield `Metric`, `Value` and `Category`.
- Defining features retain repeated genes and row order. Empty annotation
  fields become missing values. Avoid `_index`, `.`, `..`, `zarr.json` and
  names containing `/`.
- Moran feature IDs must be unique members of `var_names`. Numeric statistics
  accept finite decimal or exponential values with surrounding spaces or
  tabs. Empty statistics fail. Both feature reports may contain just a header.
:::

## References

- Takara Bio, [Cloud Analysis of Seeker and Trekker Data, Seeker pipeline outputs (mirror)](https://manuals.plus/m/f74d0a75985eb8f59b8618b96284d3377b045cfedd40f7cc2a63da7aff6dd49f)
- Public pipeline copy, [metrics](https://github.com/wzheng0520/curio_pipeline/blob/252c9a2bd3ec7334068f6d26f2065dd1228d6da5/bin/genmetrics.R#L85-L139)
  and [analysis reports](https://github.com/wzheng0520/curio_pipeline/blob/252c9a2bd3ec7334068f6d26f2065dd1228d6da5/bin/analysis.R#L148-L158).
  See [R row-name conventions](https://stat.ethz.ch/R-manual/R-devel/library/utils/html/write.table.html)
  and [Seurat Moran fields](https://github.com/satijalab/seurat/blob/v4.3.0/R/preprocessing.R#L3820-L3829).
- Takara Bio, [Seeker coordinate units and conversion](https://help.takarabio.com/36168/kb/article/137541/what-is-the-unit-of-the-spatial-coordinates-from-the-seeker-primary-analysis-pipeline-how-do-i-convert-them-to-m)
  and [nominal spatial resolution](https://help.takarabio.com/36168/kb/article/135263/what-is-the-spatial-resolution-of-the-curio-seeker-tile)
- Public samples [GSM9057740](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9057740)
  and [GSM8970260](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM8970260)
  illustrate differing embedding conventions. Only the former's `X_spatial`
  convention is covered here.
