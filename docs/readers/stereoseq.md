# Stereo-seq

{func}`spatialdata_io.stereoseq` reads transcriptomic products for one chip from a Stereo-seq Analysis Workflow (SAW) run.

## Input

For original cell counts, pass a [supported run directory](#supported-layouts)
containing `<sample>.cellbin.gef`. The default read pairs a table with centroid
points. Inspect the first cell's source ID and its XY position in micrometres.

## Quick conversion

Choose one method and a new output directory. Keep the input available
until writing finishes.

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
[Reopen the store](../user-guide/spatialdata/saving.md) or check the
{option}`command options <python -m spatialdata_io stereoseq --input>`.

### Inspect the result in Python

Continue with `cells` from the Python tab.

```python
table = cells.tables["cell_table"]
print(table.obs["instance_id"].iloc[0], table.obsm["spatial"][0])
```

To read square bins instead, choose a size stored in a tissue or full GEF.
The example requires one such file with bin 50. If both files exist, set
`square_counts_file` to the one you want. A bin of size 50 spans 50 × 50 DNA
nanoball (DNB) grid sites. Its point marks the stored upper-left position.

```python
squares = stereoseq("task", elements=("bins",), bin_sizes=(50,))
table = squares.tables["bin_50_table"]
print(table.obsm["spatial_grid"][0], table.obsm["spatial"][0])
```

## Output

An explicit `elements` selection replaces the default and requires every
requested product. Each count population and each analysis has its own
target and linked table.

| Selection | Target | Table |
| --- | --- | --- |
| `bins` | `points["bin_<N>_points"]` | `bin_<N>_table` |
| `cells` | `points["cell_centroids"]` or `shapes["cell_boundaries"]` | `cell_table` |
| `adjusted_cells` | `points["adjusted_cell_centroids"]` or `shapes["adjusted_cell_boundaries"]` | `adjusted_cell_table` |
| `analyses` | `points["<analysis>_points"]` | `<analysis>_table` |

Raster selections include all matching stains for the chip. Historical unstained files omit the stain prefix. Labels preserve mask values and have no inferred cell linkage.

| Selection | Collection | Key |
| --- | --- | --- |
| `registered_images` | `images` | `<stain>_registered_image` |
| `cell_masks` | `labels` | `<stain>_cell_mask` |
| `tissue_masks` | `labels` | `<stain>_tissue_mask` |
| `distance_masks` | `labels` | `<stain>_distance_mask_<distance>` |
| `expression_image` | `images` | `expression_image` |
| `expression_tissue_mask` | `labels` | `expression_tissue_mask` |

### AnnData tables

| AnnData field | Contents |
| --- | --- |
| `X`, `layers["exon"]` | Raw GEF counts in CSR form. The exon layer is present when the GEF provides exon counts. Derived analysis keeps the expression values from its H5AD. |
| `obs_names` | Raw tables use decimal strings of the instance IDs. Square rows follow the first occurrence of each XY pair, including zero totals. Cell rows follow source cell order. Derived analysis keeps source names. |
| `obs["region"]`, `obs["instance_id"]` | Categorical target name and matching point or shape index. Square bins use consecutive int64 IDs from zero. Cells retain source uint64 IDs, including gaps. Derived analysis uses its source observation names. |
| Cell table `obs` | `id`, `offset`, `geneCount`, `expCount`, `dnbCount`, `area`, categorical `cellTypeID` and `clusterID`, and `cellExon` when available. |
| `var_names` | For raw counts, source gene identities in GEF order, including features with zero counts. |
| Square-bin `var` | Source `gene`, or `geneID` and `geneName`, plus `offset` and `count`. |
| Cell table `var` | Source `geneName` and, when available, `geneID`, plus `offset`, `cellCount` or `cellcount`, `expCount`, `maxMIDcount`, and `geneExon` when available. |
| `obsm["spatial_grid"]`, `obsm["spatial"]` | Exact source grid positions and float64 XY micrometres. Points carry native int64 `x` and `y`. |
| `uns["stereoseq"]["cell_type_names"]` | Original cell type names when supplied. |

Retained integer summaries keep their source widths. Derived-analysis
tables also keep the annotations from their H5AD. See
[Derived analysis identity](#derived-analysis-identity).

To combine the uint64 cell instance IDs with int64 IDs from square bins or
other tables, choose a common integer dtype that represents both populations
exactly. NumPy promotes an implicit mix of uint64 and int64 to float64.

A selected table with no observations fails because each declared region
must occur in the linked table.

## Supported layouts

The trees list possible products. You only need the files for your
selection and their calibration sources. Use `dataset_id` to identify a
chip if multiple chips match. Selected sources must agree on layout.
[Flat exports](#flat-exports-and-source-overrides) require explicit count paths.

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

This tree follows the [pinned compact workflow](https://github.com/STOmics/SAW/blob/41e70aa12bb16da8c9ddae344863cef2ca12f735/script/stereoPipeline.sh#L99-L109), without assigning a release to an input from its directory names. That workflow establishes unadjusted cells and historical square analysis. It does not establish adjusted-cell or modern analysis outputs. Separately exported products can use the explicit source options.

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

The [SAW 7.0 A8](https://github.com/STOmics/SAW/blob/0808e44619f84b67d44c063b2fd24762f6633051/Documents/UserManual/Stereo-seq_Analysis_Workflow_User_Manual_A8.pdf) and [SAW 7.1 A9](https://github.com/STOmics/SAW/blob/cebf5171105c7896539535a60ac8f293e2f62c4f/Documents/UserManual/Stereo-seq_Analysis_Workflow_User_Manual_A9.pdf) manuals agree on these paths. Expanded distance masks are cell-correction outputs under `051.cellcut`, while registered microscopy and its mask/cut images are under `04.register`.

Older numbered exports may instead use `<sample>.spatial.cluster.h5ad`. Those files require native `uns["bin_type"]="bins"` and `uns["bin_size"]` metadata. Missing clustering resolution remains unknown. This is separate from the bin/resolution filename documented for SAW 7.0/7.1.

### SAW 8.0, 8.1 and 8.2 layouts

Pass either the task root or its direct `outs` directory.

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

The [8.0](https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.0/analysis/outputs/count-outputs), [8.1](https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.1/analysis/outputs/count-outputs) and [8.2](https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/analysis/outputs/count-outputs) output tables share this directory and filename grammar. Their Matrices pages additionally list the plain `<sample>.gef`. The adjusted H5AD suffix follows the clustering resolution, unlike the numbered-layout spelling.

The documented no-image tissue mask is `bin1_img_tissue_cut.tif`. The reader also accepts `bin1_img.tif` as an additional expression-image export, without attributing that file to every SAW 8 final-output inventory. Expression exports are recognized in the image directory for `outs` layouts and in registration/tissue-cut directories for numbered layouts.

### Flat exports and source overrides

Individually downloaded GEF/TIFF files can remain in a flat directory. Count files then require explicit source paths. They do not need to be moved into a native SAW output tree.

```text
export/
├── <sample>.tissue.gef
├── <sample>.cellbin.gef
├── <sample>.adjusted.cellbin.gef
└── <sample>_HE_regist.tif
```

```python
sdata = stereoseq(
    "export",
    elements=("bins", "cells"),
    bin_sizes=(1,),
    square_counts_file="sample.tissue.gef",
    cell_counts_file="sample.cellbin.gef",
)
```

`adjusted_cell_counts_file` selects the source for adjusted cells. Overrides are also available in structured layouts. They resolve relative to the supplied dataset root. Absolute caller paths are permitted. An override does not select a product by itself. Paths discovered from a dataset must remain inside that dataset root unless `path_policy="relaxed"` ([Dataset paths and symlinks](../user-guide/spatialdata/paths.md)).

Chip serials may contain dots. For a qualified square export such as `sample.HE.gef` or `sample.region.label.gef`, supply `dataset_id="sample"` and `square_counts_file`. The file's internal `sn` must confirm that shorter serial.

The default square source is the unique tissue/full GEF. Raw whole-chip counts require `square_counts_file="...raw.gef"`. Raw, tissue and full GEFs represent distinct populations. If multiple tissue/full candidates exist, choose one explicitly. The reader does not decide which population you intended.

## Selecting elements

With `elements="all"`, discover structured count populations and supported rasters
for one chip. Read all stored bin sizes unless `bin_sizes` narrows them. Bin 1 can
require substantial memory. Supply flat count overrides and `analysis_files`
explicitly.

This SAW 8 example assumes one tissue or full GEF, original cell counts, a cell clustering result at resolution 0.5 and registered HE microscopy. It yields `bin_50_table`, `cell_table` and `cell_analysis_r0_5_table`, their three point targets and `HE_registered_image`.

```python
from spatialdata_io import stereoseq

sdata = stereoseq(
    "task",
    elements=("bins", "cells", "analyses", "registered_images"),
    bin_sizes=(50,),
    analysis_files=("outs/analysis/sample.cellbin_0.5.h5ad",),
    scale_factors=(2, 2),
)
```

- Supply `dataset_id` to select an exact chip serial when the names are ambiguous. It never prefixes output keys.
- An explicit `bins` selection requires `bin_sizes`. Pass distinct positive stored sizes or `"all"`. The reader sorts sizes numerically. A bin-1-only file cannot supply bin 50.
- `analyses` requires distinct native H5AD paths in `analysis_files`. Relative paths start at the supplied root, including when a task directory contains `outs`.
- Choose `cell_geometry="polygon"` to return literal contours for each selected cell population. The default is `"centroid"`. Policies `invalid_geometries="drop"` and `"raise"` apply only to polygons.
- Choose a raster to customize `scale_factors` or `chunks`. Select the expression tissue mask separately from stain-derived tissue masks.
- Each count file override requires the corresponding count population. Each selected source file must be distinct. One square GEF supplies all selected bin sizes.

Invalid options raise `TypeError` or `ValueError`. Missing paths and wrong
filesystem kinds retain their standard path exceptions. Malformed, ambiguous
or inconsistent GEF data raise [`ReaderFormatError`](../reference/api.md#format-errors).
Check the traceback for the affected file and its GEF version when known.

## Coordinates and transformations

Points and shapes store native DNB grid coordinates. Their `global` transform scales by the common source pitch in micrometres (`pitch_nm / 1000`). SAW registers images and masks to the same grid, with array pixel `[y, x]` corresponding to DNB site `(x, y)`. Their `global` transform subtracts 0.5 along X and Y before scaling, placing SpatialData's half-integer pixel centres at the corresponding DNB positions. [STOmics CellBin assignment](https://github.com/STOmics/geftools/blob/91998d84dd7a2f311304aca7f44122512bce8eae/getcellbinTask.h#L23-L39)

`obsm["spatial_grid"]` retains exact native grid values, including the original dtype of imported analysis embeddings. `obsm["spatial"]` holds those same reference positions in micrometres. `uns["spatialdata_io_positions"]` describes the units, position meaning, frame and calibration. These table arrays are snapshots. Later element registration requires explicit coordinate refresh. Square coordinates are used as stored, with the same pitch for all bin sizes.

Analysis-only inputs require `uns["resolution"]`. For image-only reads the reader checks the pitch of matching GEF companions in producer directories using metadata alone. Ambiguous companions and conflicting pitches fail. Without a companion, including for flat image exports, the reader warns and keeps images and masks in the `image_pixels` frame.

An unnamed `bin1_img.tif` or `bin1_img_tissue_cut.tif` can share a chip calibration only when local names independently identify one chip. With multiple local chips, even `dataset_id` cannot establish which one produced the raster. Keep each run in a separate directory.

Each DNA nanoball forms a round capture spot. A square bin groups those spots by grid position. For example, bin50 sums counts across 50 rows × 50 columns. At a pitch of 500 nm between neighbouring spot centres, the bin spans 25 µm per side, including the gaps between spots. The reader returns a point at the bin’s stored upper-left grid position. [SAW glossary](https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.0/getting-started/glossary), [STOmics bin coordinates](https://github.com/STOmics/Stereopy/issues/366)

All selected count and analysis products must agree on physical pitch.
Selected raw products with conflicting origins fail. Corresponding analysis
must agree with its GEF. Analysis-only input preserves local coordinates
without establishing a chip origin. The reader applies no offset to align
separately cropped or recentered artifacts.

### Cell contours

The default centroid read skips borders. For `cell_geometry="polygon"`,
the reader adds signed offsets to each centroid after removing paired
terminal padding. Missing, mismatched or interior padding and short contours
always fail. Choose how to handle invalid topology with `invalid_geometries`.

- `"keep"` preserves buildable polygons without repair (default).
- `"raise"` reports the affected cell IDs.
- `"drop"` removes each affected contour and its matching row, layers and
  annotations. Each requested cell population must retain at least one polygon.

Original and adjusted cell populations are filtered independently. Analyses
are checked against the original population and keep their own rows and
point targets. Masks stay unchanged. The source area remains an independent
measurement and imposes no extra area threshold.

## Import metadata

For the [default cell read](#quick-conversion), inspect the chip serial
and the grid used to convert positions to micrometres.

```python
metadata = cells.attrs["spatialdata_io"]
grid = cells.tables["cell_table"].uns["stereoseq"]
print(metadata["dataset"]["dataset_id"], grid["origin"], grid["resolution"])
```

The [import record](../user-guide/spatialdata/saving.md#inspect-import-metadata)
contains `reader` and `package_version`. Other fields depend on the selection.

- `dataset.dataset_id` is the selected or inferred chip serial, preserved as
  text. A standalone expression raster with no identifiable chip has no
  `dataset` record.
- `format_version` is `gef-<n>` when all selected count GEFs declare the
  same positive integer `version`. A missing declaration omits this field.
  Conflicting declarations also produce a warning. A GEF version does not
  identify a SAW release. Reads without counts omit `format_version`.
- When companion GEFs calibrate a raster-only read,
  `dataset.source.calibration_gefs` records their common `resolution_nm`
  in nanometres per grid site and their `populations` in the order
  `bins`, `cells`, `adjusted_cells`, omitting absent populations. Each
  population must come from a distinct physical file, even for calibration alone.
  No count tables are loaded.

Each raw table keeps its own `uns["stereoseq"]`. The [GEF fields](https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/advanced/expression-matrix-format)
`minX` and `minY` on square expression datasets or `offsetX` and `offsetY`
on cell files supply the XY grid `origin`. The corresponding `resolution`
is the pitch in nanometres per site. Imported analyses retain their own
H5AD annotations. Each table's
`uns["spatialdata_io_positions"]["coordinates"]["spatial"]["calibration"]`
identifies the pitch source, including a matching GEF for a paired analysis.
These table fields travel with a separately saved H5AD.

## Format-specific behavior

### GEF fields and exact counts

Feature fields are interpreted by name, independently of their column order. Supported physical profiles follow.

| Profile | Square feature fields | Cell feature fields | Feature identity |
| --- | --- | --- | --- |
| `name_only` | `gene`, `offset`, `count` | `geneName`, `offset`, `cellCount` or `cellcount`, `expCount`, `maxMIDcount` | Source `gene` or `geneName`. |
| `id_and_name` | `geneID`, `geneName`, `offset`, `count` | `geneID`, `geneName`, `offset`, `cellCount` or `cellcount`, `expCount`, `maxMIDcount` | Source `geneID`. `geneName` is a display annotation. |

Feature identities must be unique, nonempty UTF-8 strings. Display names
can repeat when stable IDs distinguish the features. Cell expression uses
uint16 or uint32 feature indices. Counts are unsigned integers and grid XY
values are signed or unsigned 32-bit integers. Either byte order is accepted
per field or vector. Integer summaries retain their width and signedness.

Raw `X` is an eager `scipy.sparse.csr_array`. Aligned `exon` (square) or
`cellExpExon` (cell) counts become `layers["exon"]` with the same shape,
order and precision. The largest retained count across both determines the
dtype, float32 through 2²⁴ and float64 through 2⁵³.

- Repeated square counts at one coordinate for one feature are summed exactly.
- Repeated feature records for one cell fail.
- Totals above 2⁵³ fail even on rows excluded by geometry filtering.
- Square feature spans and cell expression spans must cover the source
  records without gaps or overlaps.

See [AnnData tables](#anndata-tables) for the retained summaries.

### GEF storage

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

### Derived analysis identity

Each H5AD keeps its own expression, observation and feature order,
annotations, embeddings, layers and `raw` snapshot. Select `analyses` alone
to inspect a clustering result, or add the matching GEF population to check
membership against raw counts.

```python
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

**Pairing with raw counts.** Filtered or reordered analyses keep their
own order and point target. Every analysis feature and coordinate must
belong to the matching selected GEF. Square XY pairs must be unique.
Coincident cell centroids require distinct source IDs. Without IDs, each
analysis centre must match exactly one raw cell. Coincidences outside the
analysis do not affect matching. Analysis-only input needs physical pitch
in `uns["resolution"]`. A matching selected GEF can supply it otherwise.

**Observation identity.** Analysis point IDs are the preserved observation
names. Native names encode `(x << 32) | y` as decimal text. Reindexed names
must follow `<prefix>:<x>_<y>`. The XY positions in `obsm["spatial"]` must
be exact nonnegative uint32-range grid coordinates. If present, `obs["x"]`
and `obs["y"]` must agree and `obs["id"]` must hold unique nonnegative
integer source cell IDs. The filename must agree with the population, bin
size and `uns["sn"]` sample identifier when provided. `obs["orig.ident"]`
remains an arbitrary annotation.

**Expression.** The reader returns CSR sparse arrays for `X`, `counts`,
`log1p` and `exon`. Other layers keep their imported representation.
Duplicate entries are summed with lossless promotion when necessary.
One warning per affected H5AD identifies merged entries and dtype changes
by slot. Malformed sparse storage or totals with no exact supported dtype
raise `ValueError` with the file and slot.

**Annotation names.** Unsupported or conflicting `obs`, `var` and top-level
`uns` names are renamed with a warning per affected frame or mapping.
For example, `my note` becomes `my_note` and `Region` beside `region`
becomes `Region_1`. Reader fields (`x`, `y`, `id`, `region`, `instance_id`)
and metadata keys (`bin_type`, `bin_size`, `resolution`, `sn`,
`spatialdata_io_positions`, `spatialdata_attrs`) keep their spelling.
Values, order and nested keys remain unchanged. The reader rejects changes
that detach a categorical `uns["<column>_colors"]` palette or assign it to
another column, including a generated `region`.

The analysis base name is `cell_analysis`, `adjusted_cell_analysis` or `bin_<N>_analysis`. A filename clustering resolution appends its filename spelling as the suffix `_r<resolution>`, with `.` replaced by `_`, `+` dropped and the exponent marker lowercased. For example, `0.5` gives `_r0_5`, `0.50` gives `_r0_50`, `10.0` gives `_r10_0` and `1E+3` gives `_r1e3`. Two selected files of one population whose suffixes coincide (`1e3` and `1E+3`) fail. Historical filenames without clustering resolution omit that suffix. This clustering value is separate from the physical pitch in `uns["resolution"]`.

### Images and labels

Compact filenames keep the full chip stem. Numbered stained names put the
stain before the first underscore. In `outs` and flat exports it follows
the last underscore. A distance mask requires both a chip serial and a
stain. Empty serial or stain fields fail. Invalid characters in stain names
are sanitized with a warning
(`sample_H&E_regist.tif` gives `H_E_registered_image`). Resulting names
must remain unique even ignoring letter case.

Each TIFF must have one supported series. The first full-resolution level
provides the base grid. Unsupported non-singleton dimensions fail.

- Images retain source dtype and channel order on `(c, y, x)` axes.
  Grayscale gains one channel. Photometric RGB and JPEG-compressed YCbCr
  use `r`, `g`, `b` and, for declared alpha, `a`. Other channels use positional
  names `0, 1, ...`.
- Masks retain source values on `(y, x)` axes and must be single-channel,
  boolean or integer. Use the [base array](../user-guide/spatialdata/rasters.md#select-the-base-array)
  to measure a mask. Small objects can disappear at coarser levels.
  Mask values have no inferred link to cell IDs.

The shared [raster options](../user-guide/spatialdata/rasters.md) apply to all selected
images and masks. Default chunks are `(1, 1024, 1024)` for images and
`(1024, 1024)` for labels. A product of scale factors that exceeds an image
extent raises `ValueError`.

## Performance and memory

Raster pixels remain lazy. A crop reads the TIFF tiles or strips needed by its chunks, which can include full-width strips. Keep the TIFFs available through computation or writing.

Counts, coordinates and H5AD tables load into memory. Bin 1 can contain
millions of sites. Limit `bin_sizes` and `analysis_files` to the data
you need.

## CLI examples

Reproduce the [mixed selection](#selecting-elements) from a staged task.

```bash
python -m spatialdata_io stereoseq -i task -o result.zarr \
    --elements bins --elements cells --elements analyses --elements registered_images \
    --bin-sizes 50 --analysis-files outs/analysis/sample.cellbin_0.5.h5ad \
    --scale-factors 2 --scale-factors 2
```

Repeat `--elements`, `--bin-sizes`, `--analysis-files` and `--scale-factors` for multiple values. Use `--bin-sizes all` on its own with `--elements bins` to read every stored resolution. `--chunks` accepts one value or three CYX values. Relative source paths resolve under `--input` regardless of the working directory.

## References

The [SAW count outputs](https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/analysis/outputs/count-outputs) describe the available artifacts. The [STOmics gene expression format](https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/advanced/expression-matrix-format) describes GEF structure and fields.
