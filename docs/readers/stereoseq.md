# Stereo-seq

{func}`spatialdata_io.stereoseq` reads transcriptomic products for one chip from a Stereo-seq Analysis Workflow (SAW) run.

## Input

Pass a [supported run directory](#supported-layouts). A plain call requires the original cell GEF. It returns the cell count table and centroid points. Use `elements` to replace that selection. Every requested product must be present.

```python
from spatialdata_io import stereoseq

cells = stereoseq("task")
table = cells.tables["cell_table"]
first_cell_xy_um = table.obsm["spatial"][0]
```

For a square-only run, choose the stored bin sizes explicitly. A bin size is a side length in DNA nanoball (DNB) grid units.

```python
squares = stereoseq("task", elements=("bins",), bin_sizes=(50,))
table = squares.tables["bin_50_table"]
```

## Output

Each count population and each analysis has one independent target and one linked table.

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

The trees show candidate products. Discovery lists the directories needed for selected counts and rasters, including candidate GEF companions for image-only calibration. Explicit paths and the requested count populations identify the chip. Otherwise the reader uses requested raster names. Conflicting participating layouts and ambiguous selections fail.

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

`adjusted_cell_counts_file` selects the source for adjusted cells. Overrides are also available in structured layouts. They resolve relative to the supplied dataset root. Absolute caller paths are permitted. An override does not select a product by itself. Paths discovered from a dataset must remain inside that dataset root unless `path_policy="relaxed"` ([Dataset paths and symlinks](../user/paths.md)).

Chip serials may contain dots. For a qualified square export such as `sample.HE.gef` or `sample.region.label.gef`, supply `dataset_id="sample"` and `square_counts_file`. The file's internal `sn` must confirm that shorter serial.

The default square source is the unique tissue/full GEF. Raw whole-chip counts require `square_counts_file="...raw.gef"`. Raw, tissue and full GEFs represent distinct populations. If multiple tissue/full candidates exist, choose one explicitly. The reader does not decide which population you intended.

## Selecting elements

The following example reads bin 50, original cells, a clustering result and registered microscopy. For a run with one HE stain it yields `bin_50_table`, `cell_table` and `cell_analysis_r0_5_table`, their three point targets and `HE_registered_image`.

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
- `bins` requires `bin_sizes`. Pass distinct positive stored sizes or `"all"`. The reader sorts sizes numerically. A bin-1-only file cannot supply bin 50.
- `analyses` requires distinct native H5AD paths in `analysis_files`. Relative paths start at the supplied root, including when a task directory contains `outs`.
- Choose `cell_geometry="polygon"` to return literal contours for each selected cell population. The default is `"centroid"`. Policies `invalid_geometries="drop"` and `"raise"` apply only to polygons.
- Choose a raster to customize `scale_factors` or `chunks`. Select the expression tissue mask separately from stain-derived tissue masks.
- Each count file override requires the corresponding count population. Each selected source file must be distinct. One square GEF supplies all selected bin sizes.

Invalid options raise `TypeError` or `ValueError`. Missing paths and wrong filesystem kinds retain their standard path exceptions. Malformed, ambiguous or inconsistent artifacts raise a contextual `ReaderFormatError`.

## Coordinates and transformations

Points and shapes store native DNB grid coordinates. Their `global` transform scales by the common source pitch in micrometres (`pitch_nm / 1000`). SAW registers images and masks to the same grid, with array pixel `[y, x]` corresponding to DNB site `(x, y)`. Their `global` transform subtracts 0.5 along X and Y before scaling, placing SpatialData's half-integer pixel centres at the corresponding DNB positions. [STOmics CellBin assignment](https://github.com/STOmics/geftools/blob/91998d84dd7a2f311304aca7f44122512bce8eae/getcellbinTask.h#L23-L39)

`obsm["spatial_grid"]` retains exact native grid values, including the original dtype of imported analysis embeddings. `obsm["spatial"]` holds those same reference positions in micrometres. `uns["spatialdata_io_positions"]` describes the units, position meaning, frame and calibration. These table arrays are snapshots. Later element registration requires explicit coordinate refresh. Square coordinates are used as stored, with the same pitch for all bin sizes.

Analysis-only inputs require `uns["resolution"]`. For image-only reads the reader checks the pitch of matching GEF companions in producer directories using metadata alone. Ambiguous companions and conflicting pitches fail. Without a companion, including for flat image exports, images and masks keep the `image_pixels` frame.

An unnamed `bin1_img.tif` or `bin1_img_tissue_cut.tif` can share a chip calibration only when local names independently identify one chip. With multiple local chips, even `dataset_id` cannot establish which one produced the raster. Keep each run in a separate directory.

Each DNA nanoball forms a round capture spot. A square bin groups those spots by grid position. For example, bin50 sums counts across 50 rows × 50 columns. At a pitch of 500 nm between neighbouring spot centres, the bin spans 25 µm per side, including the gaps between spots. The reader returns a point at the bin’s stored upper-left grid position. [SAW glossary](https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.0/getting-started/glossary), [STOmics bin coordinates](https://github.com/STOmics/Stereopy/issues/366)

Raw tables retain `uns["stereoseq"]["origin"]` and `["resolution"]`. All elements retain their local grid origin. All selected count and analysis products must agree on physical pitch. Selected raw products with conflicting origins fail. Corresponding analysis must agree with its GEF. Analysis-only input does not establish a chip origin and preserves its local coordinates. Separately cropped or recentered artifacts require an established common-frame contract rather than an assumed offset.

Centroid mode skips borders entirely. Polygon mode widens signed centroid-relative offsets before addition and removes only paired terminal padding. `invalid_geometries="keep"` preserves buildable invalid topology by default. `"raise"` reports invalid cell IDs, while `"drop"` removes each affected contour and its matching count-table row, layers and annotations. Adjusted and unadjusted populations are filtered independently. Analysis products are validated against the original raw population and retain their independent rows and point targets. Masks remain unchanged. Missing/mismatched/interior padding and short contours fail in every policy. A requested all-dropped polygon element fails. No topology repair or extra area threshold is applied. Source area remains an independent source measurement.

## Format-specific behavior

### GEF fields and exact counts

Feature fields are interpreted by name, independently of their column order. Supported physical profiles follow.

| Profile | Square feature fields | Cell feature fields | Feature identity |
| --- | --- | --- | --- |
| `name_only` | `gene`, `offset`, `count` | `geneName`, `offset`, `cellCount` or `cellcount`, `expCount`, `maxMIDcount` | Source `gene` or `geneName`. |
| `id_and_name` | `geneID`, `geneName`, `offset`, `count` | `geneID`, `geneName`, `offset`, `cellCount` or `cellcount`, `expCount`, `maxMIDcount` | Source `geneID`. `geneName` is a display annotation. |

These descriptions describe the fields used for decoding. Feature identities must be unique, nonempty UTF-8 text. Duplicate display names are retained when stable feature IDs distinguish them. Cell-expression feature indices may be uint16 or uint32 independently of the feature profile. Counts accept supported unsigned integer widths. XY coordinates are exact signed or unsigned 32-bit grid values, widened without changing their values. Compound integer fields and count/exon vectors accept either byte order, independently for each field or vector. Count destinations and categorical annotations use native byte order without changing integer width, signedness or values. Expression never passes through floating storage before exact accumulation is established.

Raw `X` is an eager canonical `scipy.sparse.csr_array`. The maximum retained count across `X` and exons determines the common precision, float32 through 2²⁴ and float64 through 2⁵³. Square records with the same coordinate and feature are summed. Completed values above 2⁵³ fail even on rows excluded by geometry filtering. Repeated feature records within a native cell span are malformed and fail. Square feature spans and native cell-expression spans must cover their source expression records contiguously, without gaps or overlaps.

Aligned square `exon` and cell `cellExpExon` payloads become a separate canonical `layers["exon"]` with the same selected float32/float64 dtype as X, with the same feature/observation order and permitted square aggregation. Per-cell `cellExon`, per-feature `geneExon`, source summary columns and cell-type names are retained when present. The alternate `geneExp` traversal and NNZ-sized internal exon payloads are not duplicated into `uns`.

### GEF storage and provenance

Each GEF stores its groups and datasets in the selected file. HDF5 soft and external links, virtual datasets, and external dataset storage are rejected.
Square-bin names identify a unique positive numeric size. Two names for the
same size, such as `bin1` and `bin01`, are ambiguous in both count reading and
image-only calibration.

Different selected sizes must refer to distinct HDF5 groups. When present, `bin_type` must be `Bin` for square files or `CellBin` for cell files. The reader checks the selected schemas, origins and pitches before decoding count records.

Provenance includes the reader and package version. The inferred or selected chip appears in `sdata.attrs["stereoseq"]["dataset_id"]` when known. A common positive integer `version` on all selected count GEFs supplies the file-format version `gef-<n>`. Directory names do not establish the SAW release. Missing or conflicting versions omit the format version, and conflicting declared versions warn. Image-only and analysis-only reads omit it even if a companion GEF calibrates images.

Protein, H5MU/OMNI and microorganism products are outside this reader's scope. Protein-qualified files cannot stand in for transcriptomic inputs.

When a GEF declares its `omics` attribute, it must be the UTF-8 text `Transcriptomics`. Historical GEFs without that attribute remain supported through their validated transcriptomic field contract.

### Derived analysis identity

Analysis preserves H5AD values, observation and feature order, additional annotations, embeddings, layers and imported `raw`. It does not replace raw GEF counts or rerun vendor analysis. Returned `X` is a canonical CSR sparse array retaining sufficient source dtype, with direct exact float32/f64 promotion when duplicate totals exceed source storage. Documented expression layers `counts`, `log1p` and `exon` are normalized to sparse arrays. Other layers retain their imported representation. Imported `raw` remains the source analysis snapshot rather than the reader's canonical raw GEF product.

Imported sparse storage must be structurally valid, malformed storage raises a `ValueError` during expression normalization, noting the slot, reader and H5AD path. Duplicate entries in `X` and documented expression layers are combined, preserving sufficient source dtype and promoting integers losslessly only when needed. Float64 fallback requires exact completed values. Absence of a supported exact result raises with file/slot context. After a successful read, one `UserWarning` per affected analysis file, `stereoseq <file name>: ...`, lists the combined entries and dtype changes of each slot. Summing repeated raw GEF records does not warn.

Analysis `obs` and `var` column names that a SpatialData table does not accept (for example `my note`, or `Region` beside the reader's `region`) are renamed with one warning per frame and file, as `my_note` and `Region_1`. The reader-owned and validated columns `x`, `y`, `id`, `region` and `instance_id` keep their names. Top-level analysis `uns` keys follow the same rule with one warning per file (`uns["my key"]` becomes `uns["my_key"]`). The keys the reader reads or adds, `bin_type`, `bin_size`, `resolution`, `sn`, `spatialdata_io_positions` and `spatialdata_attrs`, keep their spelling, so `Resolution` beside `resolution` becomes `Resolution_1`. Values, their order and nested keys stay as stored because SpatialData checks only top-level `uns` keys. Raw GEF annotation columns have fixed, valid names.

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

Native observation names encode `(x << 32) | y` as decimal text. The supported reindexed form is `<prefix>:<x>_<y>`. `obsm["spatial"]` must contain exact nonnegative uint32-range grid coordinates, and redundant `obs["x"]`/`obs["y"]` must agree. Optional `obs["id"]` contains unique nonnegative integer source cell IDs. Native `uns["sn"]` identifies the sample when present and must agree with the filename. `obs["orig.ident"]` remains an arbitrary imported annotation. Filename population/bin identity and native metadata must agree when both are present.

Square analysis observations have unique XY coordinates. When corresponding raw GEF counts are selected, every analysis coordinate and feature must belong to that source. Coincident cell centroids require distinct source cell IDs. When matching counts without IDs, every selected analysis centre must match exactly one raw cell. Coincidences at sites absent from the analysis do not affect it. Analysis point IDs are its preserved observation names. A filtered or reordered analysis is valid and keeps its own order and point target. Rows and features are never joined by position or silently intersected. Analysis-only input requires physical pitch metadata in `uns["resolution"]`. A matching selected GEF may provide it otherwise.

The analysis base name is `cell_analysis`, `adjusted_cell_analysis` or `bin_<N>_analysis`. A filename clustering resolution appends its filename spelling as the suffix `_r<resolution>`, with `.` replaced by `_`, `+` dropped and the exponent marker lowercased. For example, `0.5` gives `_r0_5`, `0.50` gives `_r0_50`, `10.0` gives `_r10_0` and `1E+3` gives `_r1e3`. Two selected files of one population whose suffixes coincide (`1e3` and `1E+3`) fail. Historical filenames without clustering resolution omit that suffix. This clustering value is separate from the physical pitch in `uns["resolution"]`.

### Images and labels

Compact filenames keep the full chip stem. Numbered stained names put the stain before the first underscore. In `outs` and flat stained exports the stain follows the last underscore. A stain that makes the element name invalid in SpatialData is sanitized with a warning (`sample_H&E_regist.tif` gives `H_E_registered_image`). Names that then coincide, also ignoring letter case, fail. The expression-distribution TIFF and its derived tissue mask remain distinct products. Each TIFF must contain one supported image series. The reader uses its first full-resolution level as the base for its output. Images have axes `(c, y, x)`, source dtype and source channel order. Grayscale gains one channel. Channels are named `r`, `g`, `b` (and `a`) only when the TIFF declares an RGB colour model for its samples (photometric RGB, with `ExtraSamples` alpha for a fourth sample, or JPEG-compressed YCbCr). Other multi-sample or multi-channel images keep positional channel names `0, 1, ...`. Scale factors whose product exceeds the image extent raise `ValueError`. Masks are labels with axes `(y, x)` and their source boolean or integer dtype and values. Multichannel or floating-point masks fail. Unsupported non-singleton dimensions fail with a contextual `ReaderFormatError` naming the TIFF.

`scale_factors` and `chunks` follow the shared [raster options](../user/rasters.md). Images default to `(1, 1024, 1024)` chunks and labels to `(1024, 1024)` chunks. The same factors apply to every selected image and mask. Generated label levels are downsampled by nearest neighbour, so every level of a mask contains only source mask values.

## Performance and memory

Raster pixels remain lazy. A crop reads the TIFF tiles or strips needed by its chunks, which can include full-width strips. Keep the TIFFs available through computation or writing.

GEF counts, coordinates and H5AD tables are eager. GEF expression reads target 8 MiB slices. The complete sparse arrays, coordinates and annotations still grow with the selected populations. A bin 1 read can materialize millions of sites. Choose just the required sizes and analysis files to bound the job's memory demand.

## CLI examples

Write the default cell pair or reproduce the [mixed selection](#selecting-elements) from a staged task.

```bash
python -m spatialdata_io stereoseq -i task -o cells.zarr

python -m spatialdata_io stereoseq -i task -o result.zarr \
    --elements bins --elements cells --elements analyses --elements registered_images \
    --bin-sizes 50 --analysis-files outs/analysis/sample.cellbin_0.5.h5ad \
    --scale-factors 2 --scale-factors 2
```

Repeat `--elements`, `--bin-sizes`, `--analysis-files` and `--scale-factors` for multiple values. Use `--bin-sizes all` on its own with `--elements bins` to read every stored resolution. `--chunks` accepts one value or three CYX values. Relative source paths resolve under `--input` regardless of the working directory.

## References

The [SAW count outputs](https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/analysis/outputs/count-outputs) describe the available artifacts. The [STOmics gene expression format](https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/advanced/expression-matrix-format) describes GEF structure and fields.
