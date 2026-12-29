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

## Include the four analysis reports

Use `analysis=True` when [all four reports](#supported-layouts) come from
the same run as the H5AD and **every bead has a cluster assignment**.
If a report or assignment is missing, use the [default conversion](#quick-conversion).
It keeps any analysis already in the H5AD.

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
| Cluster assignments | `obs["cluster"]`, matched by bead ID. Categories follow first appearance in H5AD order. |
| Metrics | `uns["curio_metrics"]`, an ordered table of text values |
| Defining features | `uns["curio_cluster_features"]`, kept in report order without joining to genes |
| Moran statistics | Float64 columns in `var`, matched by feature ID, with NaN for unlisted features |

## Coordinates and transformations

Circle centres and radii use native pixels. Scaling from `seeker_pixels`
to `global` gives a radius of 5 µm. Register separate samples before
overlaying them. A shared frame name alone cannot align their origins.

## Supported layouts

The default needs only the H5AD. For `analysis=True`, put all five files
in the same folder with the same sample prefix.

```text
sample/
├── sample_anndata.h5ad
├── sample_cluster_assignment.txt
├── sample_Metrics.csv
├── sample_variable_features_clusters.txt
└── sample_variable_features_spatial_moransi.txt
```

The four-report layout has been tested with synthetic data only.
Trekker, merged samples, raw bead maps and exports with `X_SPATIAL`
use different conventions.

:::{dropdown} Check a rejected H5AD

- Check that `X` is nonempty and finite. Both `obs` and `var` must be
  present with unique, nonempty bead and feature IDs.
- `obsm["X_spatial"]` needs one finite XY pair per bead in a dense array.
  Use floats up to float64 or integers from −2⁵³ through 2⁵³. If
  `obsm["spatial"]` exists, it must match `X_spatial` exactly.
- Leave `obsm["spatial_pixels"]` free. With `analysis=True`, existing
  `obs["cluster"]` or `uns["cluster_colors"]` entries conflict with the
  new assignments. The reader keeps `obs["seurat_clusters"]` separate.
:::

:::{dropdown} Check the four report formats

- **Cluster assignments** require a headerless TSV with one row per bead.
  Put the bead ID first and the cluster label second. Both are required.
- **Metrics** need a CSV with `Metric`, `Value` and `Category` in any order.
  Include at least one row. Each category and metric pair must be unique
  and nonempty. Empty values stay empty. Extra columns are omitted.
- **Defining features** use a TSV with a name for every column. Repeated
  rows stay in order and empty fields become missing values. Avoid
  `_index`, `.`, `..`, `zarr.json` and names containing `/`.
- **Moran statistics** use a TSV with unique feature IDs from `var_names`
  in the first column. Its header field may be blank. Include at least
  one named statistic. Each value must be a finite number in decimal or
  scientific notation. Both feature reports can contain just a header.

Use UTF-8 and the same field count on each row. Where headers are required,
use unique names on a single line. Text such as `007` and `NA` stays literal.
Quoted values can span lines.
:::

### Import metadata

`sdata.attrs["spatialdata_io"]["dataset"]["sample_id"]` holds the prefix
before `_anndata.h5ad` in the [staged filename](../user-guide/spatialdata/paths.md).
[Saving only the table](../user-guide/spatialdata/saving.md#inspect-import-metadata)
keeps the reports and coordinates. The sample ID and circles stay in SpatialData.

## Performance and memory

The full H5AD, one circle per bead and any selected reports load into memory.
Dense expression needs extra memory during [sparse conversion](../user-guide/spatialdata/tables.md#raw-count-precision).

## References

- Takara Bio, [Cloud Analysis of Seeker and Trekker Data, Seeker pipeline outputs (mirror)](https://manuals.plus/m/f74d0a75985eb8f59b8618b96284d3377b045cfedd40f7cc2a63da7aff6dd49f)
- Takara Bio, [Seeker coordinate units and conversion](https://help.takarabio.com/36168/kb/article/137541/what-is-the-unit-of-the-spatial-coordinates-from-the-seeker-primary-analysis-pipeline-how-do-i-convert-them-to-m)
  and [nominal spatial resolution](https://help.takarabio.com/36168/kb/article/135263/what-is-the-spatial-resolution-of-the-curio-seeker-tile)
- Public samples [GSM9057740](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9057740)
  and [GSM8970260](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM8970260)
  illustrate differing embedding conventions. Only the former's `X_spatial`
  convention is covered here.
