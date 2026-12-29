# Xenium

```{index} !experiment.xenium, !Xenium CLI
```

{func}`spatialdata_io.xenium` reads 10x Genomics Xenium Onboard Analysis (XOA)
1.0 to 4.x bundles and Xenium Ranger outputs with the same layouts.

## Input

Pass the extracted directory containing `experiment.xenium`. Leave
`cells.zarr.zip` intact. For a native Atera ROI with `experiment.spatial`,
use [Atera](atera.md).

For the default read, keep the cells, cell and nucleus boundaries,
transcripts, count matrix, `cells.zarr.zip` and focus TIFFs together.
See [bundle families](#bundle-families) for filenames or
[select fewer elements](#selecting-elements) for partial exports.

To try a public bundle, [convert a sample dataset](../getting-started/first-conversion.md).

## Quick conversion

Choose one method and a new output directory. Keep the input available
until writing finishes.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import xenium

sdata = xenium("outs")
sdata.write("sample.zarr")
```
:::
:::{tab-item} Command line
:sync: cli

```bash
python -m spatialdata_io xenium -i outs -o sample.zarr
```
:::
::::

This writes `table`, `cell_labels`, `nucleus_labels`, `cell_boundaries`,
`nucleus_boundaries`, `transcripts` and `morphology_focus`, plus available
H&E and IF images. [Reopen the store](../user-guide/spatialdata/saving.md#reopen-the-store)
or check the {option}`command options <python -m spatialdata_io xenium --input>`.

### Inspect the result in Python

Use `sdata` from the Python tab or set `sdata = stored` after reopening.

```python
table = sdata.tables["table"]
print(table.obs[["cell_id", "label_id"]].head())
```

Match transcripts and cell polygons by `cell_id`. Look up pixels in the
[native mask](../user-guide/spatialdata/rasters.md#select-the-base-array)
by `label_id`. **These IDs can differ.** To query a region,
[register a stain or import an Explorer selection](xenium_alignment.md).

## Selecting elements

An [explicit selection](../user-guide/spatialdata/selection.md) replaces the
defaults. Keep `experiment.xenium` for every read.

```python
from spatialdata_io import xenium

masks = xenium("outs", elements=("cell_labels",))
points = xenium("outs", elements=("transcripts",))
counts = xenium("outs", elements=("table",), table_target=None)
```

| Selection | What to keep beside the experiment file |
| --- | --- |
| `masks` | `cells.zarr.zip` |
| `points` | Transcript Parquet or CSV with assignment fields and a [count source](#count-sources) for barcodes and feature names |
| `counts` | Cells file and count matrix. `table_target=None` leaves the table unlinked. |

For a linked table, include `"table"` and its target together. The
`region` column names that target. Without a table, leave `table_target`
at its default or use `None`.

| `table_target` | Instance column | Requires |
| --- | --- | --- |
| `"cell_labels"` (default) | `label_id` | `cell_labels` |
| `"cell_boundaries"` | `cell_id` | `cell_boundaries` |
| `"cell_circles"` | `cell_id` | `cell_circles` |
| `None` | none | an unlinked table |

Use `elements="all"` to include available extras such as circles and
maximum-intensity projections. If the bundle contains cells and counts,
also keep the table target or choose `table_target=None`. All declared
images must be present. With only a transcript ZIP, select
[Explorer events](#explorer-archives) explicitly.

```python
from spatialdata_io import xenium

sdata = xenium("outs", elements="all")
```

```bash
python -m spatialdata_io xenium -i outs -o available.zarr --elements all
```

### Xenium Ranger and stripped deposits

`relabel`, `rename` and `resegment` read like XOA bundles.
For a transcript-assignment import with placeholder masks, or a deposit
with only cells, cell polygons and counts, link to cell polygons.
To keep circles too, see [how to save both shapes with the counts](#link-expression-to-cell-polygons).

```python
from spatialdata_io import xenium

sdata = xenium(
    "outs",
    elements=("table", "cell_boundaries"),
    table_target="cell_boundaries",
)
```

- Without `cells.zarr.zip`, masks are unavailable. Hexadecimal-ID nuclei
  also need this archive to resolve `seg_mask_value`.
- For cells-only imports with zero nuclei, omit `nucleus_boundaries`.
  Discovery keeps both masks and skips verified empty nucleus boundaries.
- Some early XOA 2.0 nucleus polygons lack `label_id`. Use an explicit
  selection omitting `nucleus_boundaries` in that case.

## Output

| Element | Selection and contents |
| --- | --- |
| `images["morphology_focus"]` | Default. Lazy `c, y, x` image with source dtype and OME channel names such as `DAPI`, `18S` and protein markers. |
| `images["morphology_mip"]` | Optional on XOA 1.x. |
| `images["he_image"]`, `images["if_image"]` | Default when present. Registered images use `global`. Others use separate native pixel frames. |
| `labels["cell_labels"]`, `labels["nucleus_labels"]` | Default. Exact uint32 masks from `cells.zarr.zip`. |
| `shapes["cell_boundaries"]` | Default. Simplified polygons indexed by `cell_id`. |
| `shapes["cell_circles"]` | Optional. Centroids indexed by `cell_id` with `radius = sqrt(cell_area / pi)`. |
| `shapes["nucleus_boundaries"]` | Default. Indexed by nucleus mask label `label_id` with parent `cell_id`. |
| `points["transcripts"]` | Default. Every decoded transcript, loaded lazily. |
| `tables["table"]` | Default. Counts and cell annotations. |

### AnnData tables

`X` contains sparse CSR measurements in matrix order. `obs_names` are
barcodes and `var_names` are unique feature names. Cell order must agree
across the cells file, matrix and native store when used.

| Field | Contents |
| --- | --- |
| `obs` | Source cells columns, including `cell_id`, areas in µm² and count summaries. The native store adds `label_id` and nucleus centroids. |
| `obsm["spatial"]` | Float64 XY vendor cell centroids in `global` µm from `x_centroid` and `y_centroid`. See `uns["spatialdata_io_positions"]`. |
| `var` | Available matrix annotations including `gene_ids`, `feature_types` and `genome`, plus optional panel annotations |
| `obs["<method>"]`, `obsm["pca_<method>"]`, `obsm["umap_<method>"]` | Optional clustering and embeddings with `analysis=True` |

### Choose expression measurements

The default keeps Gene Expression counts and any Protein Expression
intensities. Use `feature_types="all"` to include controls and codewords,
or select exact types with `feature_types=("Gene Expression",)`.
Filter individual genes afterward by `var_names` or `var["gene_ids"]`.
Table filters leave transcripts unchanged.

**Protein Expression** (XOA 4.0) measures mean stain intensity per cell.
Use `cell_feature_matrix.h5` for proteins. It includes the scaling factor
needed to recover fractional intensities. The returned values already
account for scaling and the 100-count offset. Transcript points cannot
recover protein intensities.

Panel files can add `long_name`, `clone` and `codeword_index` for proteins
and `gene_coverage_base` and `gene_coverage_current` for
[boosted genes](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/advanced/boosted-gene-outputs)
in `table.var`. Unmatched annotations stay missing.

### Include secondary analysis

Use `analysis=True` with a table and `analysis/` or `analysis.tar.gz`.
Clusters are categorical text in numeric order. PCA and UMAP use float64.
Cells excluded by 10x retain missing values.

```python
from spatialdata_io import xenium

cells = xenium("outs", elements=("table",), table_target=None, analysis=True)
reports = cells.tables["table"].uns.get("diffexp", {})
```

```bash
python -m spatialdata_io xenium -i outs -o reports.zarr --elements table --table-target none --analysis
```

Each available `diffexp/<method>/differential_expression.csv` becomes
`table.uns["diffexp"][method]` indexed by original `Feature ID`.
Reports keep their source rows and column order even after table filtering.
A protein clustering can report gene statistics.

(xenium-transcripts)=
### Transcripts

To compare transcript points with **Gene Expression** counts, keep rows
meeting all three conditions.

1. `qv >= 20`.
2. The assigned `cell_id` occurs in `table.obs["cell_id"]`.
3. The `feature_name` occurs among the selected Gene Expression columns in
   `table.var_names`.

Count rows by cell and feature in table order, in batches for large data.
The point set also contains low-quality, control and unassigned molecules.

Points contain float32 XYZ in µm, categorical `feature_name` in full matrix
order, `cell_id` (`UNASSIGNED` or integer −1 for unassigned), `transcript_id`,
`overlaps_nucleus` and `qv`. Optional columns include `fov_name`,
`nucleus_distance`, `codeword_index`, `codeword_category` and `is_gene`.
Rows follow file order. To match molecules across files in one bundle,
check `transcript_id` uniqueness first. Integer row labels can change.

### Explorer archives

With just `experiment.xenium` and `transcripts.zarr.zip`, choose the
Explorer source. This ignores Parquet and CSV. The ZIP lacks `cell_id`
and `overlaps_nucleus`, so these points cannot reproduce assigned counts.

```python
from spatialdata_io import xenium

events = xenium("outs", elements=("transcripts",), transcripts_source="explorer")
archive = events.attrs["spatialdata_io"]["elements"]["transcripts"]["source"]
```

```bash
python -m spatialdata_io xenium -i outs -o explorer.zarr --elements transcripts --transcripts-source explorer
```

Explorer transcripts use `transcripts.zarr.zip` formats **4.x and 5.x**.
If the archive layout has changed, select [Parquet or CSV](#image-and-transcript-files)
with `transcripts_source="auto"` when available.

Explorer points include XYZ in `global` µm, `qv`, `transcript_id`, `fov_name`,
`codeword_index` and `feature_name` in tile order. If you also select a
table, the full matrix must contain every feature name in the archive.

## Coordinates and transformations

`global` uses µm from the top-left corner of the morphology image.
Transform elements to this frame before comparing positions.

| Element | Mapping to `global` |
| --- | --- |
| Morphology images | Multiply XY pixels by `pixel_size` in µm. |
| Masks | Divide by the [native XY gains](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/advanced/xoa-output-zarr) in pixels per µm. |
| Cell and nucleus polygons | Add half a morphology pixel in X and Y to register boundary pixel centres. Source vertices stay unchanged. |
| Circles and transcripts | Identity. Transcript Z also uses µm. |
| Post-run H&E and IF | Map to morphology pixels, then apply `pixel_size`. Unregistered images stay in `he_image_pixels` or `if_image_pixels`. |

To sample a mask, apply the inverse mask transform to transcript XY
in float64, round down and index the native grid (`scale0` for a pyramid)
in YX order. Rounding the gains to the nominal morphology pitch can change
edge pixels. Use the supplied `cell_id` for transcript assignment.

If `experiment.xenium` omits `pixel_size`, include a morphology image
with equal X and Y spacing or a calibrated mask when reading polygons
or registering a stain. Transcripts alone need no pixel size. See
[how to use recovered calibration](xenium_alignment.md#register-a-separate-image).

## How invalid boundaries affect linked cells

10x simplifies boundary polygons. `invalid_geometries="keep"` retains
representable invalid polygons. `"raise"` identifies invalid elements.
`"drop"` removes an invalid cell polygon together with its circle, nucleus
polygons and table row. An invalid nucleus polygon alone removes only
that polygon. Rings with fewer than four coordinates require `"drop"`.

Without `cell_boundaries` no cells are dropped. **Labels and transcripts
stay unchanged.** Each remaining table row must still match its target.

## Performance and memory

Tables, secondary analysis and shapes load into memory. Images, masks
and transcripts are lazy. Keep the bundle available until computation or
writing finishes. Unknown cells or features, missing data and nonfinite
coordinates or quality metrics can first fail during writing.
[Check the source in the exception notes](../reference/api.md#log-a-failed-read).

Default [chunks](../user-guide/spatialdata/rasters.md) are `(1, 1024, 1024)`
for images and `(1024, 1024)` for masks. Pyramid reductions must leave at
least one pixel on each axis. For trusted external links use
[relaxed paths](../user-guide/spatialdata/paths.md#keep-multi-file-ome-tiff-images-together).
Keep multi-file OME channel files together at their real location.

## Supported layouts

### Bundle families

Check the [format version](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/advanced/experiment-file)
in `experiment.xenium`, including for Xenium Ranger. Formats 1 through 6
accept any minor and patch release with the corresponding layout.
Only XOA 1.0 and 1.1 can omit the version fields. An unknown experiment
major version stops the read because it determines how cells map to masks.

| Family | Format version | XOA | Cell IDs | Mask label of a cell |
| --- | --- | --- | --- | --- |
| Integer IDs | absent or 1.x | 1.0–1.2 | integers | the cell ID |
| Hexadecimal IDs | 2.x–3.x | 1.3–1.9 | `aaaaaaab-1`, ... | `seg_mask_value` |
| Polygon sets | 4.x–6.x | 2.0–4.x | `aaaaaaab-1`, ... | polygon index + 1 |

Cell and transcript archives have their own versions. The reader warns
outside 4.x–6.x for `cells.zarr.zip` and 4.x–5.x for `transcripts.zarr.zip`.
Compatible archives remain readable.

In the first two families a nucleus carries the cell's mask label. Polygon
sets index nuclei separately, allowing several per cell or none.

#### Integer and hexadecimal families (XOA 1.0–1.9)

```text
outs/
├── experiment.xenium
├── cells.parquet                      # or cells.csv(.gz)
├── cell_boundaries.parquet            # or cell_boundaries.csv(.gz)
├── nucleus_boundaries.parquet         # or nucleus_boundaries.csv(.gz)
├── transcripts.parquet                # or transcripts.csv or transcripts.csv.gz
├── transcripts.zarr.zip               # optional Explorer events
├── cell_feature_matrix.h5             # or cell_feature_matrix/ or cell_feature_matrix.tar.gz
├── cells.zarr.zip                     # masks; required for labels
├── morphology_focus.ome.tif
├── morphology_mip.ome.tif             # optional product
├── metrics_summary.csv                # optional
├── gene_panel.json                    # optional
└── analysis/ or analysis.tar.gz       # optional product
```

#### Polygon-set family (XOA 2.0 onwards and Xenium Ranger)

```text
outs/
├── experiment.xenium
├── cells.parquet, cell_boundaries.parquet, nucleus_boundaries.parquet, transcripts.parquet
├── cell_feature_matrix.h5
├── cells.zarr.zip
├── morphology_focus/
│   ├── morphology_focus_0000.ome.tif  # XOA 2.0–3.x: one file per channel
│   └── ch0000_dapi.ome.tif, ...       # XOA 4.0: ch<NNNN>_<marker>.ome.tif
├── protein_panel.json                 # XOA 4.0 protein assay
├── metrics_summary.csv, gene_panel.json
└── analysis.tar.gz
```

### Image and transcript files

Keep the focus channel files together. The 3D `morphology.ome.tif` stack
is skipped. For cells and boundaries, supply Parquet or, if unavailable,
one plain or gzipped CSV per file.

For transcripts with cell assignment fields, `transcripts_source="auto"` prefers Parquet,
then plain CSV, then gzipped CSV. For a legacy `transcripts.csv.gz` larger
than 128 MiB **after decompression**, extract it before reading. Run
`python -m gzip -d transcripts.csv.gz` in a staging directory and use
the resulting `transcripts.csv`.

### Count sources

The default is the first available source in this list.

1. `cell_feature_matrix.h5` (required for protein intensities)
2. `cell_feature_matrix/` with `matrix.mtx.gz`, `barcodes.tsv.gz` and `features.tsv.gz`
3. `cell_feature_matrix.tar.gz` with the same three files together

Even for a transcript-only read from Parquet or CSV, keep one of these sources
for cell barcodes and feature names. A Zarr count matrix alone is insufficient.
For [Explorer events](#explorer-archives) you can omit the count matrix.

## Import metadata

Look under `sdata.attrs["spatialdata_io"]` for the experiment `format_version`
and the following details when available.

| To check | Look under |
| --- | --- |
| Run ID, software version and pixel size | `dataset["source"]["experiment"]` |
| Cell archive | `dataset["source"]["cells"]["archive_version"]` |
| HDF5 matrix, even if used only for barcodes and features | `dataset["source"]["count_matrix"]["format_version"]` |
| Panels and run metrics | `gene_panel`, `protein_panel` and `metrics_summary` under `dataset["source"]` |
| Recovered pixel size and its source | `dataset["pixel_calibration"]` |
| [Stain registration](xenium_alignment.md#check-the-alignment) | `elements[image_key]["registration"]` |
| Protein scaling factor and metric | `elements["table"]["source"]["protein"]` |
| Explorer transcript archive | `elements["transcripts"]["source"]["archive_version"]` |

Unrecognized summary metrics stay as text. Empty metrics are missing.

## Link expression to cell polygons

Link the table to cell polygons and apply the same invalid-cell policy to
circles. Choose Python or CLI and a fresh destination.

```python
from spatialdata_io import xenium

sdata = xenium(
    "outs",
    elements=("table", "cell_boundaries", "cell_circles"),
    table_target="cell_boundaries",
    invalid_geometries="drop",
)
sdata.write("outs.zarr")
```

```bash
python -m spatialdata_io xenium --input outs --output cli.zarr \
    --elements table --elements cell_boundaries --elements cell_circles \
    --table-target cell_boundaries --invalid-geometries drop
```

## References

- [10x Genomics, Understanding Xenium outputs](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/xoa-output-understanding-outputs)
- [10x Genomics, Xenium Zarr outputs](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/advanced/xoa-output-zarr)
- [10x Genomics, Xenium Explorer image alignment](https://www.10xgenomics.com/support/software/xenium-explorer/latest/tutorials/xe-image-alignment)

```{toctree}
:hidden:

xenium_alignment
```
