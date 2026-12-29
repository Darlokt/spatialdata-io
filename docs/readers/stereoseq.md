# Stereo-seq

{func}`spatialdata_io.stereoseq` reads transcriptomic products for one chip from a Stereo-seq Analysis Workflow (SAW) run.

## Input

Pass a [SAW run directory](#supported-layouts) or its `outs/` directory.
For [flat downloads](#flat-exports-and-source-overrides) give explicit GEF paths.
Use `dataset_id` to select one chip if several match.

- **Cells** (default) need `<sample>.cellbin.gef`. Use `adjusted_cells` for corrected counts.
- **Square bins** need a [stored bin size](#selecting-elements) in a square GEF.
- **Clustering results** need explicit [analysis H5AD files](#derived-analysis-identity).

## Quick conversion

Choose one method and a new output directory.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import stereoseq

cells = stereoseq("task")
cells.write("sample.zarr")
```
:::
:::{tab-item} Command line
:sync: cli

```bash
python -m spatialdata_io stereoseq -i task -o sample.zarr
```
:::
::::

The store links `cell_table` to the points in `cell_centroids`.
See the {option}`command options <python -m spatialdata_io stereoseq --input>`.

### Inspect the result in Python

After a CLI conversion, [reopen the store](../user-guide/spatialdata/saving.md#reopen-the-store) as `cells`.
Check the first cell’s original ID and XY position in µm.

```python
table = cells.tables["cell_table"]
print(table.obs["instance_id"].iloc[0], table.obsm["spatial"][0])
```

## Selecting elements

For bin 50, use a tissue or full GEF that stores this size. A bin-1-only
file cannot supply it. Compare the upper-left grid position with the position in µm.

```python
from spatialdata_io import stereoseq

squares = stereoseq("task", elements=("bins",), bin_sizes=(50,))
table = squares.tables["bin_50_table"]
print(table.obsm["spatial_grid"][0], table.obsm["spatial"][0])
```

Each bin covers 50 × 50 DNA nanoball (DNB) sites. At 500 nm pitch that is
25 µm per side. The point marks the stored **upper-left** position.
[SAW glossary](https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.0/getting-started/glossary) · [Bin coordinates](https://github.com/STOmics/Stereopy/issues/366)

- `elements=("bins",)` requires `bin_sizes`. Give distinct positive sizes
  or `"all"`. Bins return in numeric order. If both tissue and full GEFs exist,
  set `square_counts_file`. Raw whole-chip counts always require an explicit path.
- `elements="all"` discovers structured counts and rasters for one chip.
  Limit `bin_sizes` to avoid loading every size, including potentially millions
  of sites at bin 1. Supply `analysis_files` and flat count paths explicitly.
- An [explicit sequence](../user-guide/spatialdata/selection.md) replaces the
  defaults. Select `cells` and `adjusted_cells` together to compare populations.
  Set `cell_geometry="polygon"` for [contours](#cell-contours) instead of centroids.

### Combine counts, clustering and microscopy

For the [SAW 8 layout](#saw-8-0-8-1-and-8-2-layouts), choose the tissue
GEF explicitly when the full GEF is also present. This example reads
bin 50, original cells, clustering at resolution 0.5 and registered HE microscopy.
Use the [same selection on the command line](#combine-outputs-on-the-command-line).

```python
from spatialdata_io import stereoseq

sdata = stereoseq(
    "task",
    elements=("bins", "cells", "analyses", "registered_images"),
    bin_sizes=(50,),
    square_counts_file="outs/feature_expression/sample.tissue.gef",
    analysis_files=("outs/analysis/sample.cellbin_0.5.h5ad",),
    scale_factors=(2, 2),
)
```

## Output

Each count population and analysis has its own linked table and target.

| Selection | Target | Table |
| --- | --- | --- |
| `bins` | `points["bin_<N>_points"]` | `bin_<N>_table` |
| `cells` | `points["cell_centroids"]` or `shapes["cell_boundaries"]` | `cell_table` |
| `adjusted_cells` | `points["adjusted_cell_centroids"]` or `shapes["adjusted_cell_boundaries"]` | `adjusted_cell_table` |
| `analyses` | `points["<analysis>_points"]` | `<analysis>_table` |

For example, `sample.cellbin_0.5.h5ad` gives `cell_analysis_r0_5_points`
and `cell_analysis_r0_5_table`. The clustering resolution in the filename
is separate from the physical pitch in `uns["resolution"]`.

Raster selectors include every matching stain. Historical unstained files
omit the stain prefix. **Mask values have no inferred link to cell IDs.**

| Selection | Collection | Key |
| --- | --- | --- |
| `registered_images` | `images` | `<stain>_registered_image` |
| `cell_masks` | `labels` | `<stain>_cell_mask` |
| `tissue_masks` | `labels` | `<stain>_tissue_mask` |
| `distance_masks` | `labels` | `<stain>_distance_mask_<distance>` |
| `expression_image` | `images` | `expression_image` |
| `expression_tissue_mask` | `labels` | `expression_tissue_mask` |

### AnnData tables

- Raw `X` and optional `layers["exon"]` are CSR arrays with shared
  [raw-count precision](../user-guide/spatialdata/tables.md#raw-count-precision).
  `var_names` follow GEF order, including zero-count features. Gene IDs
  take precedence over display names when both exist.
- `obs["region"]` names the target and `obs["instance_id"]` indexes it.
  Raw `obs_names` are decimal strings of those IDs. Square rows follow
  first XY occurrence, including zero totals, with int64 IDs from zero.
  Cells keep source order and uint64 IDs, including gaps. Mixing these
  integer widths in NumPy can lose precision through float64 promotion.
- `obsm["spatial_grid"]` preserves source positions. `obsm["spatial"]` stores
  float64 XY in µm. [Analyses](#derived-analysis-identity) keep their own
  expression, row and feature order and observation names.

:::{dropdown} Look up raw GEF annotations

| AnnData field | Contents |
| --- | --- |
| Cell table `obs` | `id`, `offset`, `geneCount`, `expCount`, `dnbCount`, `area`, categorical `cellTypeID` and `clusterID`, and `cellExon` when available. |
| Square-bin `var` | Source `gene`, or `geneID` and `geneName`, plus `offset` and `count`. |
| Cell table `var` | Source `geneName` and, when available, `geneID`, plus `offset`, `cellCount` or `cellcount`, `expCount`, `maxMIDcount`, and `geneExon` when available. |
| `uns["stereoseq"]["cell_type_names"]` | Original cell type names when supplied. |

Integer summaries retain their source widths.
:::

## Supported layouts

Keep selected products in one layout. Only selected files and their
calibration sources are required. Directory names alone cannot prove a release.

### Compact numbered workflow

```text
run/
├── 02.count/          <sample>.raw.gef
├── 03.register/       <sample>_regist.tif, <sample>_mask.tif
├── 04.tissuecut/      <sample>.tissue.gef or <sample>.gef
├── 041.cellcut/       <sample>.cellbin.gef
├── 05.spatialcluster/ <sample>.spatial.cluster.h5ad
└── 051.cellcluster/   <sample>.cell.cluster.h5ad
```

The [compact workflow](https://github.com/STOmics/SAW/blob/41e70aa12bb16da8c9ddae344863cef2ca12f735/script/stereoPipeline.sh#L99-L109) covers original cells and historical square analysis.

### SAW 7.0 and 7.1 numbered layouts

```text
run/
├── 03.count/          <sample>.raw.gef
├── 04.register/       <stain>_<sample>_regist.tif, corresponding mask/cut TIFFs
├── 05.tissuecut/      <sample>.tissue.gef, <sample>.gef where exported
├── 051.cellcut/
│   ├── <sample>.cellbin.gef
│   ├── <sample>.adjusted.cellbin.gef
│   └── <stain>_<sample>_mask_edm_dis_<distance>.tif
├── 06.spatialcluster/ <sample>.bin<N>_<resolution>.spatial.cluster.h5ad
└── 061.cellcluster/
    ├── <sample>.cell.cluster.h5ad
    └── <sample>.adjusted.cell.cluster.h5ad
```

The [SAW 7.0 A8](https://github.com/STOmics/SAW/blob/0808e44619f84b67d44c063b2fd24762f6633051/Documents/UserManual/Stereo-seq_Analysis_Workflow_User_Manual_A8.pdf) and [SAW 7.1 A9](https://github.com/STOmics/SAW/blob/cebf5171105c7896539535a60ac8f293e2f62c4f/Documents/UserManual/Stereo-seq_Analysis_Workflow_User_Manual_A9.pdf) manuals agree on these paths.
Older `<sample>.spatial.cluster.h5ad` files need `uns["bin_type"]="bins"`
and `uns["bin_size"]`.

### SAW 8.0, 8.1 and 8.2 layouts

```text
task/
└── outs/
    ├── feature_expression/
    │   ├── <sample>.gef
    │   ├── <sample>.raw.gef
    │   ├── <sample>.tissue.gef
    │   ├── <sample>.cellbin.gef
    │   └── <sample>.adjusted.cellbin.gef
    ├── analysis/
    │   ├── <sample>.bin<N>_<resolution>.h5ad
    │   ├── <sample>.cellbin_<resolution>.h5ad
    │   └── <sample>.cellbin_<resolution>.adjusted.h5ad
    └── image/
        ├── <sample>_<stain>_regist.tif
        ├── <sample>_<stain>_tissue_cut.tif
        ├── <sample>_<stain>_mask.tif
        ├── <sample>_<stain>_mask_edm_dis_<distance>.tif
        └── bin1_img_tissue_cut.tif
```

The [8.0](https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.0/analysis/outputs/count-outputs), [8.1](https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.1/analysis/outputs/count-outputs) and [8.2](https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/analysis/outputs/count-outputs) output tables share this directory and filename grammar.
The reader also accepts `bin1_img.tif` as an expression image. Look for
expression rasters in `image/` or a numbered registration or tissue-cut directory.

### Flat exports and source overrides

```text
export/
├── <sample>.tissue.gef
├── <sample>.cellbin.gef
├── <sample>.adjusted.cellbin.gef
└── <sample>_HE_regist.tif
```

To read bins and original cells together, name both count files.

```python
from spatialdata_io import stereoseq

sdata = stereoseq(
    "export",
    elements=("bins", "cells"),
    bin_sizes=(1,),
    square_counts_file="sample.tissue.gef",
    cell_counts_file="sample.cellbin.gef",
)
```

Use `adjusted_cell_counts_file` for adjusted cells. Overrides also work
in structured runs. Each selected file must be distinct. [Relative paths](../user-guide/spatialdata/paths.md)
start at the supplied root. Absolute paths are allowed.

Chip serials may contain dots. For a qualified square export such as `sample.HE.gef` or `sample.region.label.gef`, supply `dataset_id="sample"` and `square_counts_file`. The file's internal `sn` must confirm that shorter serial.

## Coordinates and transformations

Points and shapes use native DNB grid coordinates. The `global` transform
multiplies by `pitch_nm / 1000` to give µm at every bin size. Raster pixel
`[y, x]` aligns to site `(x, y)` by subtracting 0.5 from both intrinsic
pixel-centre coordinates before scaling. [CellBin assignment](https://github.com/STOmics/geftools/blob/91998d84dd7a2f311304aca7f44122512bce8eae/getcellbinTask.h#L23-L39)

All selected populations must agree on pitch. Raw GEFs must also agree on
grid origin. The reader cannot align independently cropped files. Table positions are snapshots.
Refresh them after changing registration.

Image-only reads check matching structured GEF headers for pitch. Conflicting
or ambiguous companions fail. Without one, including flat image exports, the
reader warns and keeps `image_pixels`. Keep unnamed `bin1_img` rasters with
one locally identifiable chip to share calibration. `dataset_id` alone cannot
assign them among several chips.

### Cell contours

A contour needs at least three vertices relative to the centroid. A full
32-vertex contour needs no padding. Any padding must be paired and terminal.

`invalid_geometries="keep"` preserves buildable polygons. `"raise"` reports
invalid cell IDs. `"drop"` removes each affected contour and its matching
table row, layers and annotations. Each population must retain a polygon.
Original and adjusted populations are filtered independently. Analyses
retain their own rows and point targets. Masks stay unchanged.

## Import metadata

For the [default cell read](#quick-conversion), check the chip serial, XY grid
origin and pitch in nanometres per site.

```python
metadata = cells.attrs["spatialdata_io"]
grid = cells.tables["cell_table"].uns["stereoseq"]
print(metadata["dataset"]["dataset_id"], grid["origin"], grid["resolution"])
```

Each raw table keeps `uns["stereoseq"]`. Each table’s
`uns["spatialdata_io_positions"]["coordinates"]["spatial"]["calibration"]`
identifies the pitch source, even in a separately saved H5AD.

:::{dropdown} Check chip identity and calibration sources

- `dataset.dataset_id` is the selected or inferred chip serial, preserved as
  text. A standalone expression raster with no identifiable chip has no
  `dataset` record.
- `format_version` is `gef-<n>` when all selected count GEFs declare the
  same positive integer `version`. A missing declaration omits this field.
  Versions above 4 and conflicting declarations trigger warnings. Compatible
  files remain readable. Reads without counts omit `format_version`.
- When companion GEFs calibrate a raster-only read,
  `dataset.source.calibration_gefs` records their common `resolution_nm`
  in nanometres per grid site and their `populations` in the order
  `bins`, `cells`, `adjusted_cells`, omitting absent populations. Each
  population must come from a distinct physical file, even for calibration alone.
  No count tables are loaded.

Square GEF `minX, minY` or cell GEF `offsetX, offsetY` supply the origin.
:::

## Matching analyses, counts and images

### Derived analysis identity

A standalone analysis needs pitch in `uns["resolution"]` and keeps local
coordinates. The chip origin remains unknown. Add the matching GEF to
supply missing pitch and check membership against raw counts.

```python
from spatialdata_io import stereoseq

analysis = stereoseq(
    "task",
    elements=("analyses",),
    analysis_files=("outs/analysis/sample.cellbin_0.5.h5ad",),
)

paired = stereoseq(
    "task",
    elements=("cells", "analyses"),
    analysis_files=("outs/analysis/sample.cellbin_0.5.h5ad",),
)
```

Every paired feature and coordinate must occur in the corresponding GEF
before geometry filtering. Square XY pairs must be unique. For coincident
centroids supply distinct cell IDs. Otherwise each analysed centre must match
exactly one raw cell.

:::{dropdown} Check native H5AD identifiers, annotations and output keys

**Observation identity.** Analysis point IDs are the preserved observation
names. Native names encode `(x << 32) | y` as decimal text. Reindexed names
must follow `<prefix>:<x>_<y>`. The XY positions in `obsm["spatial"]` must
be exact nonnegative uint32-range grid coordinates. If present, `obs["x"]`
and `obs["y"]` must agree and `obs["id"]` must hold unique nonnegative
integer source cell IDs. The filename must agree with the population, bin
size and `uns["sn"]` sample identifier when provided. `obs["orig.ident"]`
remains an arbitrary annotation.

The reader preserves annotations, embeddings, layers and `raw`. `X` and
`counts`, `log1p` and `exon` layers use CSR arrays. Duplicate entries are
summed with a warning and exact promotion when needed. Unrepresentable
totals and malformed sparse storage fail.

Unsupported or conflicting top-level `obs`, `var` and `uns` names are repaired
with a warning. A rename that breaks a categorical palette fails.
If an annotation column shares the index name, its values and dtype must
match the index so AnnData can store both under the same key.

Keys start with `cell_analysis`, `adjusted_cell_analysis` or `bin_<N>_analysis`.
A clustering resolution appends `_r<resolution>` with dots replaced by
underscores, plus signs removed and exponent markers lowercased. `0.50`
gives `_r0_50`. Collisions fail. Historical names without a resolution omit
the suffix.
:::

### GEF fields and exact counts

Repeated square counts for one coordinate and feature sum exactly.
Repeated feature records for one cell fail. Totals above 2⁵³ fail even on
dropped rows. Every linked table needs at least one observation.

### GEF storage

:::{dropdown} Check GEF field types and storage

| Profile | Square feature fields | Cell feature fields | Feature identity |
| --- | --- | --- | --- |
| `name_only` | `gene`, `offset`, `count` | `geneName`, `offset`, `cellCount` or `cellcount`, `expCount`, `maxMIDcount` | Source `gene` or `geneName`. |
| `id_and_name` | `geneID`, `geneName`, `offset`, `count` | `geneID`, `geneName`, `offset`, `cellCount` or `cellcount`, `expCount`, `maxMIDcount` | Source `geneID`. `geneName` is a display annotation. |

Feature identities must be unique, nonempty UTF-8 strings. Display names
can repeat when stable IDs distinguish the features. Cell expression uses
uint16 or uint32 feature indices. Counts are unsigned integers and grid XY
values are signed or unsigned 32-bit integers. Either byte order is accepted
per field or vector. Integer summaries retain their width and signedness.

Expression spans must cover the source without gaps or overlaps. Exon data
come from `exon` for squares and `cellExpExon` for cells.

Each GEF stores its groups and datasets in the selected file. HDF5 soft and external links, virtual datasets, and external dataset storage are rejected.
Square-bin names identify a unique positive numeric size. Two names for the
same size, such as `bin1` and `bin01`, are ambiguous in both count reading and
image-only calibration.

Different selected sizes must refer to distinct HDF5 groups. When present, `bin_type` must be `Bin` for square files or `CellBin` for cell files. Selected grids must have compatible origins and pitches.

Protein, H5MU/OMNI and microorganism products are outside this reader's scope.
The reader treats a `.protein` token immediately before a GEF or analysis
product suffix as a protein qualifier. Earlier tokens remain part of the
chip serial.

When a GEF declares its `omics` attribute, it must be the UTF-8 text `Transcriptomics`. Historical GEFs without that attribute remain supported through their validated transcriptomic field contract.
:::

### Images and labels

Images retain source dtype and channel order on CYX axes. Grayscale gains
one channel. RGB and JPEG YCbCr use `r,g,b` and optional `a`. Other channel
names are positional. Masks are single-channel boolean or integer YX. Measure
on the [base grid](../user-guide/spatialdata/rasters.md#select-the-base-array).

:::{dropdown} Check TIFF names and dimensions

Compact filenames keep the full chip stem. Numbered stained names put the
stain before the first underscore. In `outs` and flat exports it follows
the last underscore. A distance mask requires both a chip serial and a
stain. Empty serial or stain fields fail. Invalid characters in stain names
are sanitized with a warning
(`sample_H&E_regist.tif` gives `H_E_registered_image`). Resulting names
must remain unique even ignoring letter case.

Each TIFF must have one supported series. The first full-resolution level
provides the base grid. Unsupported non-singleton dimensions fail.
:::

## Performance and memory

Counts, coordinates and H5ADs load into memory. Limit `bin_sizes` and
`analysis_files`. Keep TIFFs available through computation or writing.
Crops read the tiles or strips needed by their [chunks](../user-guide/spatialdata/rasters.md),
potentially a full plane for a single compressed strip.

## Combine outputs on the command line

Reproduce the [mixed selection](#combine-counts-clustering-and-microscopy) from a staged task.

```bash
python -m spatialdata_io stereoseq -i task -o result.zarr \
    --elements bins --elements cells --elements analyses --elements registered_images \
    --square-counts-file outs/feature_expression/sample.tissue.gef \
    --bin-sizes 50 --analysis-files outs/analysis/sample.cellbin_0.5.h5ad \
    --scale-factors 2 --scale-factors 2
```

Repeat `--elements`, `--bin-sizes`, `--analysis-files` and `--scale-factors`
for multiple values. Use `--bin-sizes all` alone with `--elements bins` for
every stored resolution.

## References

The [SAW count outputs](https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/analysis/outputs/count-outputs) describe the available artifacts. The [STOmics gene expression format](https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/advanced/expression-matrix-format) describes GEF structure and fields.
