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
The reader prefers `cell_feature_matrix.h5`, then `cell_feature_matrix/`,
then `cell_feature_matrix.tar.gz`. See [bundle families](#bundle-families)
for filenames or [select fewer elements](#selecting-elements) for partial exports.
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

Use `elements="all"` to discover available products, including circles and
declared maximum-intensity projections. Cells supply circles. Cells plus a
matrix also select the table. **Discovery still requires its target** and
every declared image. With only a transcript ZIP, select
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
Each requested type must exist. Filter individual genes afterward by
`var_names` or `var["gene_ids"]`. Table filters leave transcripts unchanged.

**Protein Expression** (XOA 4.0) is mean stain intensity per cell after
removal of the 100-count offset. Use HDF5 for proteins. Matrix Market lacks
the positive integer `protein_scaling_factor`. The reader divides once by
this factor, retaining fractions. The required metric is `MEAN_PER_CELL_STAIN`.
Transcript points cannot recover protein intensities.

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

To compare assigned points with **Gene Expression** counts, keep rows
meeting all three conditions.

1. `qv >= 20`.
2. The assigned `cell_id` occurs in `table.obs["cell_id"]`.
3. The `feature_name` occurs among the selected Gene Expression columns in
   `table.var_names`.

Count rows by cell and feature in table order, in batches for large data.
The default `transcripts_source="auto"` uses Parquet, then plain CSV, then
[bounded gzip CSV](#image-and-transcript-files). Points keep all decoded calls,
including low-quality, control and unassigned molecules.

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

Archives 4.2, 5.0 and 5.2 supply level-zero events in tile and stored row
order. They include float32 XYZ in `global` µm and `qv`, uint64 `transcript_id`,
text `fov_name`, uint32 `codeword_index` and categorical `feature_name` in
archive order. When selecting a table too, every name must occur in the
full matrix vocabulary.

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

If `experiment.xenium` omits `pixel_size`, select a morphology image with
complete isotropic OME spacing or a calibrated mask. A post-run registration
or polygon translation needs that pitch. Transcripts alone need none.
The reader warns on recovery and prefers OME over rounded mask gains.
Both sources must agree within float32 rounding. Invalid declarations fail.
See [how to use recovered calibration](xenium_alignment.md#register-a-separate-image).

## How invalid boundaries affect linked cells

10x simplifies boundary polygons. `invalid_geometries="keep"` retains
representable invalid polygons. `"raise"` identifies invalid elements.
`"drop"` removes an invalid cell polygon together with its circle, nucleus
polygons and table row. An invalid nucleus polygon alone removes only
that polygon. Rings with fewer than four coordinates require `"drop"`.

Without `cell_boundaries` no cell drops. **Labels and transcripts stay
unchanged.** Before filtering, owners must belong to the known population.
Cell polygons require unique owners and nucleus polygons unique labels.
A linked table requires a matching target for every surviving row.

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

The [experiment format version](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/advanced/experiment-file)
in `experiment.xenium` selects the family, including for Xenium Ranger.
XOA 1.0 and 1.1 omit it and use their software version. Other families fail.

| Family | Format version | XOA | Cell IDs | Mask label of a cell |
| --- | --- | --- | --- | --- |
| Integer IDs | absent or 1.x | 1.0–1.2 | integers | the cell ID |
| Hexadecimal IDs | 2.x–3.x | 1.3–1.9 | `aaaaaaab-1`, ... | `seg_mask_value` |
| Polygon sets | 4.x–6.x | 2.0–4.x | `aaaaaaab-1`, ... | polygon index + 1 |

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

Keep the focus channel files together. The reader skips the 3D
`morphology.ome.tif` stack. Cells and boundaries prefer Parquet, otherwise
supply exactly one corresponding plain or gzip CSV.

[XOA 3.0 removed gzip transcripts](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/release-notes/release-notes-for-xoa).
A legacy `transcripts.csv.gz` loads as one partition with a 64 KiB header
limit and a 128 MiB decompressed limit including the header. Larger streams
fail at computation. For large inputs or repeated queries run
`python -m gzip -d transcripts.csv.gz` in a staging directory to create a
seekable CSV alongside the archive.

## Import metadata

`sdata.attrs["spatialdata_io"]` records the reader, package version and
experiment `format_version` when available.

- `dataset["source"]["experiment"]` contains selected run IDs, software
  and format versions, calibration, panels, summaries and Ranger version,
  run ID and original analysis UUID. Paths, commands and arbitrary fields
  are excluded. `gene_panel`, `protein_panel` and `metrics_summary` sit
  beside `experiment` when available.
- `dataset["pixel_calibration"]` holds recovered `pixel_size_um` and
  `calibration_source` (`morphology_ome` or `mask_transform`).
- `elements[image_key]["registration"]` describes each selected post-run image.
  `elements["table"]["source"]["protein"]` gives `scaling_factor` and `metric`.
- Explorer `elements["transcripts"]["source"]` includes `encoding="explorer"`,
  `archive_version`, optional `dataset_uuid`, `coordinate_space`,
  `spatial_units` and `number_rnas`. Other archive fields are omitted.

## Input reference

### Count sources

1. `cell_feature_matrix.h5`
2. A Matrix Market directory named `cell_feature_matrix/` containing `matrix.mtx.gz`, `barcodes.tsv.gz` and `features.tsv.gz`
3. `cell_feature_matrix.tar.gz` containing those same three files under `cell_feature_matrix/`

Matrix Market archives require one regular copy of each member at the root
or under a single common top-level directory. A transcript-only read uses
unique nonempty matrix barcodes and feature names without extracting the
matrix. A Zarr count matrix alone cannot supply these axes.

:::{dropdown} Count precision, feature tags and panel annotations

[Count precision](../user-guide/spatialdata/tables.md#raw-count-precision)
applies before protein division. Integer Matrix Market records at repeated
coordinates add. Duplicate HDF5 entries fail. Protein divisors must be
exactly representable in float64.

Barcodes and feature annotations in either format must be free of NUL
characters, except for trailing padding in fixed-width HDF5 strings.
HDF5 reserves `gene_ids`, `probe_ids` and `feature_types`. Extra datasets
with those names fail before filtering. Extra text tags may be empty.
Unusable names in tags or cell annotations gain unique spellings with
a warning. Exact conflicts with reader columns fail.

`protein_panel.json` adds `long_name`, `clone` and nullable uint64
`codeword_index` for selected proteins. Version 0.1.0 `gene_panel.json`
can add nullable uint64 `gene_coverage_base` and `gene_coverage_current`
by gene ID and name. Standalone coverage goes under current. Unmatched
values stay missing. Existing columns and conflicting records fail.
[10x boosted genes](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/advanced/boosted-gene-outputs)
:::

:::{dropdown} Cell annotations and mask labels

| `obs` column | Type and meaning |
| --- | --- |
| `cell_id` | Positive uint64 in early integer-ID bundles, text otherwise. |
| `x_centroid`, `y_centroid` | Float64 XY micrometres. These values also appear in `obsm["spatial"]`. |
| `cell_area`, `nucleus_area` | Float64 square micrometres. Cells without a nucleus have NaN nucleus area. |
| `transcript_counts`, `control_probe_counts`, `control_codeword_counts`, `total_counts` | Required uint64 summaries. |
| `unassigned_codeword_counts`, `deprecated_codeword_counts`, `genomic_control_counts`, `nucleus_count` | Optional nullable uint64 summaries. |
| `label_id` | uint32 mask label, added when the cells store is used. |
| `z_level` | Optional float64 cell Z level from the native summary or cells file. Zero is a valid measurement. |
| `nucleus_centroid_x`, `nucleus_centroid_y` | Float64 XY micrometres when the cells store is used. |
| `segmentation_method` | Source cell annotation when available, including in the XOA 2.0 cells store. |
| `region` | The linked element name when a table target is selected. |

[10x documents cell Z in µm](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/1.9/tutorials/outputs/xoa-output-zarr).
Early exports keep native values without inferred units. Finite `z_level`
values must match the native summary exactly when available. Missing
entries require a native value. Zero is valid. Nullable nucleus counts
must agree with native ownership when present. A missing column can come
from the store. Existing null counts stay missing.

Mask-only reads check grids and calibration. Polygon reads also check
ownership. Native store cell IDs in the integer family and mask-linked
boundaries must fit positive uint32. Circles retain full uint64 IDs.
Use canonical decimal barcodes. Text IDs retain leading zeros.
:::

:::{dropdown} Transcript, CSV and Parquet fields

Transcript IDs use uint64 and `overlaps_nucleus` uses uint8 (0 or 1).
`codeword_index` uses zero-based uint32 with the maximum value meaning
unknown. Integer-family transcript cell IDs require decimal int64 digits
or `-1`. Dask reserves `__UNKNOWN_CATEGORIES__`.

Parquet text accepts UTF-8 strings or binary. Use integers for numeric
cell IDs, booleans for `is_gene` and numeric types for other numbers.
Additional cells CSV columns stay text.

For cell, boundary, transcript and analysis CSVs, use unique headers
and the same number of fields in every row. Each transcript needs one
physical line with balanced quotes.

- Numeric fields allow surrounding spaces and tabs. Integer fields accept
  hexadecimal values such as `0x10` (16), except for the transcript cell
  IDs described above. They reject `2.0`, `2e0`, `+2` and overflow.
- Vertices and transcript coordinates use float32. Very small numbers
  such as `1e-400` can round to zero.
- In `cells.csv(.gz)`, empty optional counts remain missing and empty
  `nucleus_area` becomes NaN. Boundary, transcript, analysis, alignment
  and selection files require every numeric value.

`metrics_summary.csv` must contain one data record and fit within 1 MiB.
Known counts such as `num_cells_detected` use uint64. Measurements and
fractions such as `region_area` and `fraction_transcripts_assigned` use
finite float64 values. Other fields, including new metrics, remain literal
text, preserving values like `007`. Empty fields become `None`. Quoted
text may contain newlines. Alignment matrices contain exactly three records.
:::

:::{dropdown} Secondary analysis files

Supply one CSV per kind and method under `analysis/`, also within archives.
Methods differing only in case conflict. A clustering name matching a
cells column fails. Report method names allow ASCII letters, digits,
underscores, hyphens and periods.

Each report must have nonempty feature IDs and names, unique IDs drawn
from the full matrix and complete groups of `Cluster N Mean Counts`,
`Cluster N Log2 fold change` and `Cluster N Adjusted p value` for positive
cluster numbers. Fields may be reordered. Unknown or repeated columns,
missing statistics and nonfinite numbers fail. Values use float64 with
nonnegative means and adjusted probabilities in [0, 1]. A valid header
alone yields an empty report. Malformed reports fail when analysis is enabled.
:::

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
