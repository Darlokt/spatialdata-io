# Xenium

{func}`spatialdata_io.xenium` reads 10x Genomics Xenium Onboard Analysis (XOA)
1.0 to 4.x bundles and Xenium Ranger outputs with the same layouts.

## Input

Pass the extracted directory containing `experiment.xenium`. Leave
`cells.zarr.zip` intact. For a native Atera ROI with `experiment.spatial`,
use [Atera](atera.md).

For the default read, keep the [count matrix](#count-sources), cells, cell
and nucleus boundaries, transcripts, `cells.zarr.zip` and focus TIFFs together.
See [bundle families](#bundle-families) for the filenames in each release.
For a small public dataset, follow [Convert your first dataset](../user/first-conversion.md).

The following example opens a complete bundle and looks up the mask value
for each vendor cell ID.

```python
from spatialdata_io import xenium

sdata = xenium("outs")
table = sdata.tables["table"]
cell_and_mask_ids = table.obs[["cell_id", "label_id"]]
```

Use `cell_id` to match cells with transcripts and `label_id` to look them up
in the [native mask](../user/rasters.md#select-the-base-array). These IDs
can differ. To work with fewer files, [select elements](#selecting-elements)
or see [stripped deposits](#xenium-ranger-and-stripped-deposits). For
spatial queries, [register an H&E image](#aligned-images-and-selections)
or [select cells inside an Explorer ROI](#query-cell-expression-in-a-named-explorer-roi).

## Output

| Element | Selection and contents |
| --- | --- |
| `images["morphology_focus"]` | Default. Lazy `c, y, x` image with source dtype and OME channel names such as `DAPI`, `18S` and protein markers. |
| `images["morphology_mip"]` | Explicit selection on XOA 1.x. |
| `images["he_image"]`, `images["if_image"]` | Default when present. Registered images use `global`. Others use separate native pixel frames. |
| `labels["cell_labels"]`, `labels["nucleus_labels"]` | Default. Exact uint32 masks from `cells.zarr.zip`. |
| `shapes["cell_boundaries"]` | Default. Simplified polygons indexed by `cell_id`. |
| `shapes["cell_circles"]` | Explicit selection. Centroids indexed by `cell_id` with a `radius` column. |
| `shapes["nucleus_boundaries"]` | Default. Indexed by nucleus mask label `label_id` with parent `cell_id`. |
| `points["transcripts"]` | Default. Every decoded transcript, loaded lazily. |
| `tables["table"]` | Default. Counts and cell annotations. |

Labels always come from native masks. Circles have radius `sqrt(cell_area / pi)`,
so each circle has the area 10x measured on the mask. A circle-only read
projects the cell ID, centroids and area. In the integer and hexadecimal
families a nucleus carries the cell's actual mask label, even if labels differ
from row numbers. Polygon sets index nuclei separately, so a cell can have
several nuclei or none.

### AnnData tables

`tables["table"].X` contains sparse cell-by-feature measurements in count
matrix order. Gene Expression counts and Protein Expression intensities are
selected by default when available. `obs_names` are matrix barcodes, and
`var_names` are the source feature names.

`obs` holds the `cells` columns in source order. Cell IDs must agree in exact
order across the cells file, count matrix and native store when used.

| `obs` column | Type and meaning |
| --- | --- |
| `cell_id` | Positive uint64 in early integer-ID bundles, text otherwise. |
| `x_centroid`, `y_centroid` | Float64 XY micrometres. These values also appear in `obsm["spatial"]`. |
| `cell_area`, `nucleus_area` | Float64 square micrometres. Cells without a nucleus have NaN nucleus area. |
| `transcript_counts`, `control_probe_counts`, `control_codeword_counts`, `total_counts` | Required uint64 summaries. |
| `unassigned_codeword_counts`, `deprecated_codeword_counts`, `genomic_control_counts`, `nucleus_count` | Optional nullable uint64 summaries. |
| `label_id` | uint32 mask label, added when the cells store is used. |
| `nucleus_centroid_x`, `nucleus_centroid_y` | Float64 XY micrometres when the cells store is used. |
| `segmentation_method` | Source cell annotation when available, including in the XOA 2.0 cells store. |
| `region` | The linked element name when a table target is selected. |

CSV inputs keep additional undocumented source columns as text. XOA 2.0
also supplies `nucleus_count` from the cells store.

| Other AnnData fields | Contents |
| --- | --- |
| `var["gene_ids"]`, `var["feature_types"]`, `var["genome"]` | Source feature metadata, where available from the matrix. |
| `var["long_name"]`, `var["clone"]`, `var["codeword_index"]` | Protein panel annotations when available for selected protein features. |
| `var["gene_coverage_base"]`, `var["gene_coverage_current"]` | Optional gene coverage from the gene panel. |
| `obsm["spatial"]` | XY vendor cell centroids in `global` micrometres. |
| `obs["<method>"]`, `obsm["pca_<method>"]`, `obsm["umap_<method>"]` | Optional secondary analysis with `analysis=True`. Available clustering columns use their method names, for example `gene_expression_graphclust`. |

Use `table_target` to choose which element the table annotates.

| `table_target` | Instance column | Requires |
| --- | --- | --- |
| `"cell_labels"` (default) | `label_id` | `cell_labels` |
| `"cell_boundaries"` | `cell_id` | `cell_boundaries` |
| `"cell_circles"` | `cell_id` | `cell_circles` |
| `None` | none | an unlinked table |

Include the target alongside `table` in any explicit selection. A missing
target fails before any file is read. Without `table`, leave `table_target` at
its default or use `None`. Feature selection and `analysis=True` require `table`.

The reader checks all available complete cell populations before filtering.
Each cell polygon must have a unique owner and each nucleus polygon a
unique label. Owners must belong to the known population even when the
table is unlinked or omitted. Missing cell rings are allowed unless the
table links to them. The surviving target and table must match exactly.

See [Table details](#table-details) for feature selection, normalization and
version-specific annotations.

## Supported layouts

Start with the format version in `experiment.xenium` to identify the expected files.

### Bundle families

The [experiment file format version](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/advanced/experiment-file) (`major_version`, `minor_version`, `patch_version`) selects one of three families. XOA 1.0 and 1.1 omit the version; their software version (`Xenium-1.0.x`, `xenium-1.1.x`) identifies them. Other versions fail.

| Family | Format version | XOA | Cell IDs | Mask label of a cell |
| --- | --- | --- | --- | --- |
| Integer IDs | absent or 1.x | 1.0–1.2 | integers | the cell ID |
| Hexadecimal IDs | 2.x–3.x | 1.3–1.9 | `aaaaaaab-1`, ... | `seg_mask_value` |
| Polygon sets | 4.x–6.x | 2.0–4.x | `aaaaaaab-1`, ... | polygon index + 1 |

The provenance attribute `spatialdata_io_format_version` records the format version; it is absent for XOA 1.0 and 1.1. The same fields identify the output layout of a Xenium Ranger run. The `xenium_ranger` block only contributes provenance.

Integer and hexadecimal families (XOA 1.0–1.9):

```text
outs/
├── experiment.xenium
├── cells.parquet                      # or cells.csv(.gz)
├── cell_boundaries.parquet            # or cell_boundaries.csv(.gz)
├── nucleus_boundaries.parquet         # or nucleus_boundaries.csv(.gz)
├── transcripts.parquet                # or transcripts.csv
├── transcripts.zarr.zip               # optional Explorer events
├── cell_feature_matrix.h5             # or cell_feature_matrix/ or cell_feature_matrix.tar.gz
├── cells.zarr.zip                     # masks; required for labels
├── morphology_focus.ome.tif
├── morphology_mip.ome.tif             # optional product
├── metrics_summary.csv                # optional
├── gene_panel.json                    # optional
└── analysis/ or analysis.tar.gz       # optional product
```

Polygon-set family (XOA 2.0 onwards and Xenium Ranger):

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

For cells and boundaries, the reader prefers Parquet. Without it, supply
exactly one corresponding CSV, plain or compressed. For transcripts with assignments,
supply `transcripts.parquet` or `transcripts.csv`. If you only have
`transcripts.csv.gz`, run `python -m gzip -d transcripts.csv.gz` in the
staged bundle directory. Python writes `transcripts.csv` and keeps the archive.
This lets workers seek directly to each block. A single gzip member would
require decompressing all events to return even the first partition.
For events without assignments, see [Explorer archives](#explorer-archives).

Keep all `.ome.tif` files beside the focus entry named in `experiment.xenium`.
The reader skips the 3D `morphology.ome.tif` stack.

## Selecting elements

Use `elements="all"` to include every available product, including cell circles
and any declared maximum-intensity projection. These Python and CLI examples
read the same products.

```python
from spatialdata_io import xenium

sdata = xenium("outs", elements="all")
```

```bash
python -m spatialdata_io xenium -i outs -o available.zarr --elements all
```

Cells supply circles. Together with a count matrix they also supply the
table. A matrix alone can supply axes for transcript points. Explorer-only
events require `transcripts_source="explorer"` because they lack cell
assignments. A declared image must exist.

Ranger transcript-assignment imports can contain placeholder masks.
Choose `table_target="cell_boundaries"` when those polygons exist or
`table_target=None` for an unlinked table. In cells-only imports with
zero nuclei, discovery keeps both valid masks and omits the verified
empty nucleus boundaries. Contradictory records still fail.

Omit `elements` to read the standard bundle and any post-run H&E or IF image
present. An explicit selection replaces the defaults. Supply each required
name once in a nonempty sequence. Every named product must exist. Selection
order leaves the source row, feature and channel order unchanged.

```python
masks = xenium("outs", elements=("cell_labels",))
points = xenium("outs", elements=("transcripts",))
counts = xenium("outs", elements=("table",), table_target=None)
```

- **Masks only** need the experiment file and native segmentation archive.
  This checks the mask grids, dtypes, polygon sets and calibration without
  validating unused cell IDs and summary arrays.
- **Parquet and CSV transcripts** need the matrix barcodes and feature names
  to identify assignments. See [how to compare counts](#transcripts).
- **Expression only** needs the cells file and count matrix.
  With `table_target=None`, the table has no region link. For a linked table,
  include the [selected target](#anndata-tables) in `elements`.

## Coordinates and transformations

For an overlay, transform the elements to their shared frame before comparing positions.

### Coordinates

Xenium measurements share the `global` coordinate system in micrometres, with its origin at the top-left corner of the morphology image. A post-Xenium H&E or IF image joins this frame when its registration is known.

| Element | Transformation to `global` |
| --- | --- |
| morphology images | `Scale([pixel_size, pixel_size])` |
| `cell_labels`, `nucleus_labels` | `Scale([1 / gain_x, 1 / gain_y], axes=("x", "y"))` |
| `cell_boundaries`, `nucleus_boundaries` | `Translation([pixel_size / 2, pixel_size / 2])` |
| `cell_circles`, `transcripts` | `Identity()` |
| `he_image`, `if_image` | `Affine(diag(pixel_size, pixel_size, 1) @ M)` with a matrix or H&E keypoint fit. Without registration, the image has only an identity transform to `he_image_pixels` or `if_image_pixels`. |
| Explorer selections | `Identity()` for CSV, the selected image's transform for GeoJSON |

`pixel_size` comes from `experiment.xenium` (0.2125 µm in the public bundles).

When the manifest omits `pixel_size`, the reader can recover the native
XY pitch from a selected morphology image with complete isotropic OME
spacing or from the inverse XY gains of a validated mask transform.
When both are available, they must agree within float32 rounding.
Morphology and post-run alignment use the native OME pitch in preference
to rounded mask gains. Masks retain their exact inverse gains. The reader
warns and records `source` (`morphology_ome` or `mask_transform`) and
`pixel_size_um` in `attrs["xenium"]["pixel_calibration"]`. An invalid declared
pitch or conflicting evidence still fails validation. A post-run matrix
or keypoint fit needs the native pitch from the manifest or another
selected product. Transcript coordinates already in µm need no pitch.

The [mask transform](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/advanced/xoa-output-zarr)
in `cells.zarr.zip` stores the X and Y gains in pixels per micrometre.
Rounding can put an event near a cell edge on a different pixel if you
divide by the nominal morphology pixel size.

To sample a native mask, apply the inverse of its `global` transform to
the transcript XY coordinates in float64. Round each result down and index
the mask in YX order. For a pyramid, use `scale0`. Use the transcript's
supplied `cell_id` for assignment.

10x traces polygon vertices through boundary pixel centres, half a pixel up
and left of the corner frame shared by masks, centroids and transcripts.
The translation registers the unchanged vertices. Transcript Z is also in µm.

## Format-specific behavior

### Table details

Choose `feature_types` according to the measurement you need.

- `None` selects Gene Expression and any Protein Expression.
- `"all"` also keeps negative controls, unassigned and deprecated codewords
  and genomic controls.
- A sequence selects exactly the named types. Each must exist.

For example, `feature_types=("Gene Expression",)` in Python and
`--feature-types "Gene Expression"` on the CLI select the same matrix type.
Select individual genes after reading, using `table.var_names` for names or
`table.var["gene_ids"]` for source IDs. The type filter leaves the transcript
vocabulary intact.

The sparse CSR array `X` retains matrix order. Feature names must be unique.
`var` keeps all selected source annotations. Matrix Market inputs have fewer
annotations than HDF5. Invalid column names are renamed with a warning.

Selected protein features add `long_name`, `clone` and `codeword_index` from `protein_panel.json`. The panel codeword annotation is nullable uint64, with missing values for nonprotein features; present values are nonnegative integers. If any of those columns already exists in the source, panel enrichment raises rather than overwriting it. Without panel enrichment, those source columns are retained unchanged.

A version 0.1.0 `gene_panel.json` with coverage records adds nullable uint64
`gene_coverage_base` and `gene_coverage_current` to `var`. A gene must match by
ID and name. Unmatched genes, missing entries and non-gene features have
missing values. A boosted gene can have both values. A standalone panel
reports its own coverage under `current`. Conflicting records in one category
or existing columns of those names raise an error. Panel coverage can differ
from the number of codewords. [10x boosted-gene outputs](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/advanced/boosted-gene-outputs)

Integer source counts use float32 through 2²⁴ and float64 through 2⁵³. Duplicate HDF5 entries for one barcode and feature fail. Matrix Market records are validated before repeated coordinates are summed. These checks precede feature selection. Protein division follows this conversion and retains fractional measurement values.

Additional `cells` columns whose names a SpatialData table does not accept are renamed once with a warning: invalid characters become `_` (`CD45 RO` becomes `CD45_RO`), `_index` becomes `index`, and a name equal to another column ignoring letter case gets a `_1`, `_2`, ... suffix. The documented columns and the reader's own `label_id`, nucleus centroids and `region` keep their names; a `cells` column named exactly like a reader column raises.

Table `uns["spatialdata_io_positions"]` describes unchanged canonical float64 XY as vendor cell centroids in `global` micrometres using the vendor cells schema. Nullable nucleus summaries are separate annotations.

**Protein Expression** (XOA 4.0) measures mean stain intensity per cell after
removal of the 100-count offset. Use HDF5 for protein features. The Matrix
Market files lack the required `protein_scaling_factor`. The reader divides
once by this positive integer (10 in the public protein bundle), widening to
float64 if needed. The divisor must be exactly representable in float64 and
`protein_metric` must be `MEAN_PER_CELL_STAIN`. Inspect `scaling_factor` and
`metric` in `attrs["xenium"]["protein"]`.

**Secondary analysis** requires `analysis=True`, a table and `analysis/` or
`analysis.tar.gz`. See [AnnData tables](#anndata-tables) for the output keys.
Cluster labels are categorical text in numeric order. PCA and UMAP use
float64. Cells excluded by 10x retain missing values. Supply one CSV per
analysis kind and method, including inside archives with an `analysis/` prefix.
Methods differing only in case conflict. A clustering name matching a
`cells` column exactly raises an error. Other unusable names are renamed
with a warning. Malformed or truncated archives fail.

When present, `diffexp/<method>/differential_expression.csv` is stored in
`table.uns["diffexp"][method]`. Each DataFrame is indexed by the original
`Feature ID`. The report retains its source rows and column order even
when the returned expression table is filtered. A protein-based clustering
can have a report of gene statistics. Missing genes stay absent. Report
method names use ASCII letters, digits, underscores, hyphens and periods.

Each report must have nonempty feature IDs and names, unique IDs drawn
from the full matrix and complete groups of `Cluster N Mean Counts`,
`Cluster N Log2 fold change` and `Cluster N Adjusted p value` for positive
cluster numbers. Fields may be reordered. Unknown or repeated columns,
missing statistics and nonfinite numbers fail. Values use float64 with
nonnegative means and adjusted probabilities in [0, 1]. A valid header
alone yields an empty report. Malformed reports fail when analysis is enabled.

```python
from spatialdata_io import xenium

cells = xenium("outs", elements=("table",), table_target=None, analysis=True)
reports = cells.tables["table"].uns.get("diffexp", {})
```

```bash
python -m spatialdata_io xenium -i outs -o reports.zarr --elements table --table-target none --analysis
```

(xenium-transcripts)=
### Transcripts

With `transcripts_source="auto"` the reader uses Parquet or plain CSV.
It keeps every decoded transcript, including unassigned molecules,
controls and low-quality calls. To compare points with **Gene Expression**
counts, keep only rows that meet all three conditions.

1. `qv >= 20`.
2. The assigned `cell_id` occurs in `table.obs["cell_id"]`.
3. The `feature_name` occurs among the selected Gene Expression columns in
   `table.var_names`.

Count those rows by cell and feature in table order. For large experiments,
aggregate by partition to avoid loading all molecules into memory.
Protein Expression measures stain intensity and cannot be reconstructed
from transcript points.

Points store float32 XYZ in µm and categorical `feature_name` with the full
matrix vocabulary in source order. Unassigned `cell_id` is `UNASSIGNED` or
`-1` for integer IDs. Other columns include `transcript_id`, `overlaps_nucleus`,
`qv` and, when available, `fov_name`, `nucleus_distance`, `codeword_index`,
`codeword_category` and `is_gene`. These annotations use Arrow storage.

Transcript rows keep file order and have unique integer index labels. Parquet has known divisions from its row groups. CSV has unknown divisions and its labels depend on the partitioning (64 MiB target). To match transcripts across files from the same bundle, join on the source `transcript_id` column and check its uniqueness.

Construction reads only the Parquet footer or the CSV header. Unknown features or cells, missing values and nonfinite coordinates, `qv` or `nucleus_distance` fail when their partition is computed. A CSV has no spelling for a missing value. Every numeric field must hold a number, so an empty or `NA` field is a malformed record, and `NaN` is a nonfinite value. Each block is parsed directly into the documented types, with the grammar described under [CSV twins](#csv-twins).

### Invalid geometry

10x simplifies boundary polygons, and some are not valid geometries (`shapely.is_valid`). `invalid_geometries` applies to the returned polygons:

- `"keep"` (default) returns them unchanged;
- `"drop"` removes a cell whose polygon is invalid together with its circle, nucleus polygons and table row, and an invalid nucleus polygon alone;
- `"raise"` fails and names the invalid elements.

Without `cell_boundaries` no cell is dropped. Rings with fewer than four coordinates, which Xenium Ranger imports can write, cannot be represented and require `"drop"`. Labels and transcripts are never modified.

## Xenium Ranger and stripped deposits

`relabel`, `rename` and `resegment` outputs read like XOA bundles. Segmentation imports differ:

- For a transcript-assignment import, select cell polygons as the table target.
  It has one polygon set and no masks or nuclei.
- For a cells-only import, omit `nucleus_boundaries`. The nucleus set is empty.

The same selection works for deposits with only a cells file, cell polygons
and a Matrix Market count source alongside `experiment.xenium`.

```python
sdata = xenium(
    "outs",
    elements=("table", "cell_boundaries"),
    table_target="cell_boundaries",
)
```

Without `cells.zarr.zip`, masks are unavailable. Hexadecimal-ID nuclei
also need that store to resolve `seg_mask_value`. Use `table_target=None`
for an unlinked table. With only `transcripts.zarr.zip`, explicitly select
[Explorer events](#explorer-archives) or omit transcripts.

### Explorer archives

To read events from just `experiment.xenium` and `transcripts.zarr.zip`,
choose the Explorer source explicitly. This ignores Parquet and CSV files.

```python
from spatialdata_io import xenium

events = xenium("outs", elements=("transcripts",), transcripts_source="explorer")
archive = events.attrs["xenium"]["transcripts"]
```

```bash
python -m spatialdata_io xenium -i outs -o explorer.zarr --elements transcripts --transcripts-source explorer
```

Archives 4.2, 5.0 and 5.2 store level-zero events in global micrometres.
The reader keeps float32 XYZ and `qv`, the uint64 `transcript_id` from both
UUID words, the string `fov_name`, the first codeword column as uint32
`codeword_index` and categorical `feature_name` in archive vocabulary order.
The ZIP lacks `cell_id` and `overlaps_nucleus`. These points have no instance
key and cannot be used for the assigned-event recount above. If you also
request a table, the archive names must occur in the full matrix vocabulary.
Table filters leave the events unchanged.

The archive record contains `source`, `archive_version`, `dataset_uuid` when
present, `coordinate_space`, `spatial_units` and `number_rnas`. The top-level
format version still describes the experiment. Other archive fields are omitted.

The reader checks the final ZIP declaration of `grids/.zattrs`, positive
tile counts against `number_rnas`, array shapes, types and chunk presence.
Duplicate payloads fail. Row labels start at zero and follow declared tile
order and then stored row order. Lazy partitions target 16 MiB of decoded
array values, splitting large tiles at common row chunk boundaries. A single
aligned chunk group can exceed this target. Each task checks finite positions
and quality scores, FOV and gene indices and the codeword-to-gene mapping.
Check ID uniqueness over the full dataset before joining other sources.

## Aligned images and selections

{func}`spatialdata_io.xenium_aligned_image` imports registered H&E or
immunofluorescence images. {func}`spatialdata_io.xenium_explorer_selection`
imports Xenium Explorer selections.

At the bundle root, `*he_image.ome.tif` and `*if_image.ome.tif` become `he_image` and `if_image`, each with its optional `*imagealignment.csv`. For other names and locations use {func}`~spatialdata_io.xenium_aligned_image` with the bundle's pixel size:

```python
from spatialdata_io import xenium, xenium_aligned_image

sdata = xenium("outs")
sdata["he_image"] = xenium_aligned_image(
    "Xenium_V1_he_image.ome.tif",
    "Xenium_V1_he_imagealignment.csv",
    pixel_size=sdata.attrs["xenium"]["experiment"]["pixel_size"],
)
```

The alignment matrix `M` maps image pixels to morphology pixels. For `<sample>_he_image.ome.tif`, the reader matches registration files by the same sample name.

| File | H&E registration input |
| --- | --- |
| `<sample>_he_imagealignment.csv` | A headerless 3 × 3 matrix or a keypoint CSV with named landmark columns, as in the Xenium ccRCC release. |
| `<sample>_he_alignment.csv` | A headerless 3 × 3 matrix, as in 10x preview exports. |
| `<sample>_keypoints.csv` | A keypoint CSV with named landmark columns. |

With `he_alignment="auto"`, the reader uses the supplied matrix when present
and fits an Explorer-style similarity when only keypoints are available. Competing matrices
or competing keypoint files raise a `ReaderFormatError`. The float64 landmark
columns `alignmentX`, `alignmentY`, `fixedX` and `fixedY` may appear in any order.
At least three finite, noncollinear pairs must constrain an invertible fit.

In `"auto"` mode with both H&E sidecars present, `xenium()` checks the supplied matrix against the landmarks. A median residual above 10 full-resolution morphology pixels warns with the median and maximum distances in pixels and micrometres and the landmark count. Unreadable or malformed paired keypoints also warn. The check uses only the CSVs.

The reader warns for each selected post-run image that remains in its own
pixel frame. It also warns when automatic registration fits a similarity
transform from landmarks because the matrix is absent. An explicit
`he_alignment="similarity"` or `"affine"` requests a fit directly.


For each selected post-run image, `sdata.attrs["xenium"]["image_registration"][image_key]`
records the effective `source` (`matrix`, `keypoints` or `unregistered`),
`coordinate_system`, `units` and, for fitted transforms, `fit_model`.
The `landmark_check` field distinguishes `passed` and `high_residual` from
`unavailable` (the check failed), `not_supplied` (matrix alone) and
`not_applicable` (fitted or unregistered). A completed matrix check also stores
`landmark_count`, `median_residual_px` and `max_residual_px` in full-resolution
morphology pixels. The image retains its actual transform.

Use `he_alignment="similarity"` for the [10x Explorer model](https://www.10xgenomics.com/support/software/xenium-explorer/latest/tutorials/xe-image-alignment#image-alignment-algorithm), which uses one scale and permits reflection. Use `he_alignment="affine"` to allow unequal scales and shear. Either choice fits the landmarks even when a matrix exists, and requires the `he_image` element, an H&E TIFF and usable keypoints. Missing or unusable landmarks in an explicit fit raise `ReaderFormatError`.

```bash
python -m spatialdata_io xenium -i outs -o xenium.zarr --he-alignment similarity
```

An explicit fit prefers the named `<sample>_keypoints.csv` and checks
`<sample>_he_imagealignment.csv` for landmarks if the first file is absent.

The alignment and morphology pixel size together must give a finite, invertible image-to-micrometre transform. In `"auto"`, images without registration sidecars use separate full-resolution pixel frames with an identity transform. OME pixel spacing describes the image's sampling. Registration establishes the mapping to the Xenium morphology grid.

To fit your own registration from landmarks, pass `keypoints_file` to the
standalone reader, including for a landmark CSV named `*_he_imagealignment.csv`.
The default fits a 10x Explorer-style similarity.
Use `keypoint_model="affine"` for unequal scales and shear. The fit becomes
the image's `global` transform and the pixels stay on their original grid.

```python
sdata["he_image"] = xenium_aligned_image(
    "Xenium_V1_he_image.ome.tif",
    keypoints_file="Xenium_V1_keypoints.csv",
    keypoint_model="affine",
    pixel_size=sdata.attrs["xenium"]["experiment"]["pixel_size"],
)
```

```{warning}
If you have verified that an image already shares the Xenium morphology grid's
pixel origin, spacing and orientation, pass `already_registered=True` to
`xenium_aligned_image()`. The reader then uses the
Xenium pixel size to map the image to `global`.
```

The standalone reader requires exactly one of `alignment_file`,
`keypoints_file`, and `already_registered=True`.

Axes come from the TIFF metadata, including `YXS` interleaved samples and `SYX` planar samples. `data_axes` overrides them with one string of distinct letters including `X` and `Y`, such as `"YXS"` (any letter case, with either `S` or `C` for channels). Declared axes that cannot become `c, y, x` raise a contextual `ReaderFormatError`. A `data_axes` value that does not fit the image raises `ValueError` naming it. Channel names follow the file metadata.

- interleaved samples of a TIFF that declares an RGB colour model (photometric RGB, or JPEG-compressed YCbCr as in typical H&E scans) become `r, g, b`, with `a` for declared alpha;
- other channels keep their OME channel names, or their OME channel IDs when names are missing or repeated, when the channel axis is the declared OME channel or samples axis; samples without a colour model are named `<name or ID>:sample:<index>`;
- without OME metadata, or when `data_axes` reads another declared axis (for example Z) as the channels, channels are numbered `0, 1, ...`.

Three channels are never assumed to be RGB from their count: the Breast IDC H&E, stored as Hematoxylin, Eosin and Residual channels, keeps those names. An OME channel count that does not match a corresponding channel axis raises.

{func}`~spatialdata_io.xenium_explorer_selection` reads Xenium Explorer coordinates exports as eager polygons indexed by selection name in file order. The export format determines the source coordinates and registration.

| Export | Polygon coordinates | Transform to `global` |
| --- | --- | --- |
| CSV | Xenium morphology positions in µm | `Identity()` |
| GeoJSON | Full-resolution XY pixels of the image chosen at export | Required `image_to_global` |

CSV reads `Selection,X,Y,Class,Color`, `Selection,X,Y`, or `X,Y` with the name in the first comment line. The first form retains `annotation_class` and `color` as text. Clicked cells are named `Cell <id>`.

For GeoJSON, use the `global` transform of the same image chosen in Explorer. A morphology-relative export uses the morphology pixel calibration. A post-instrument export requires registration of the post-instrument image to Xenium morphology. The reader keeps the export's polygon coordinates, stores its RGB color as `#rrggbb` in `color`, and keeps a class name and class color in `annotation_class` and `annotation_class_color` when present. An exported `geometry.plane.z` is retained as a `z_plane` annotation for the 2D polygon.

GeoJSON files are decoded in memory. Each annotation must have a unique name and one closed 2D ring.

```python
from spatialdata.transformations import get_transformation

from spatialdata_io import xenium_explorer_selection

he_to_global = get_transformation(sdata.images["he_image"], to_coordinate_system="global")
sdata["annotated_regions"] = xenium_explorer_selection("he_annotations.geojson", image_to_global=he_to_global)
```

The returned shapes represent the annotation regions. Cell membership is a separate spatial query. Explorer's reported cell count uses fully contained cells. [10x annotation export and selection statistics](https://www.10xgenomics.com/support/software/xenium-explorer/latest/tutorials/xe-selecting-multiple-regions-of-interest)

### Query cell expression in a named Explorer ROI

With `annotated_regions` registered as above and `cell_boundaries` loaded, select an ROI by its exported name. Transform both sets of polygons to `global` before testing containment. A cell can touch the ROI edge, but its entire polygon must lie within the ROI.

```python
from spatialdata import transform

regions = transform(sdata.shapes["annotated_regions"], to_coordinate_system="global")
roi = regions.geometry.loc["Selection 1"]
cells = transform(sdata.shapes["cell_boundaries"], to_coordinate_system="global")
cell_ids = cells.index[cells.geometry.covered_by(roi)]

table = sdata.tables["table"]
selected = table[table.obs["cell_id"].isin(cell_ids), :]
```

The shape index and `obs["cell_id"]` share the vendor cell IDs. The default table uses `label_id` for its separate link to the mask. `selected.X` keeps complete sparse expression rows in table order. Use valid polygons and restrict the query to one sample, since cell IDs can recur across bundles.

### Locate a cell in the H&E image

To locate a cell centroid in a verified, full-resolution H&E alignment, invert the image transform. It already includes the morphology pixel size.

```python
import numpy as np
from spatialdata.transformations import get_transformation

table = sdata.tables["table"]
cell_id = table.obs_names[0]  # replace with the cell of interest
x_um, y_um = table[cell_id, :].obsm["spatial"][0]
image_to_global = get_transformation(sdata.images["he_image"], to_coordinate_system="global")
matrix = image_to_global.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y"))
column, row, _ = np.linalg.solve(matrix, [x_um, y_um, 1.0])
```

The result is a fractional pixel position. Check the image bounds before indexing the array as `[row, column]`.

## Metadata

`attrs["xenium"]` contains JSON-serializable metadata. The `experiment`
entry retains selected run identifiers, software and format versions,
calibration, panel information and summary measurements. Ranger contributes
its version, run ID and original analysis UUID. Image paths, command lines,
arbitrary producer fields and absolute path values are excluded. When
available, `gene_panel` and `protein_panel` describe the panels,
`metrics_summary` holds the run metrics, and `protein` records the scaling
applied to the selected protein features.

## Performance and memory

`scale_factors` and `chunks` follow the shared [raster options](../user/rasters.md): images default to `(1, 1024, 1024)` chunks and labels to `(1024, 1024)` chunks; `xenium_aligned_image` takes the same options. Scale factors whose product exceeds the smaller side of an image or mask raise a `ValueError` before any pixel is read.

Tables, secondary analysis and shapes are read into memory. Images, masks
and transcripts are lazy. Keep the bundle available until computation or
writing finishes. A malformed transcript can first raise an error during
writing. A `ReaderFormatError` identifies the artifact, path and detected
format version when known.

### Options and execution

Use `path_policy="relaxed"` for git-annex or DVC symlinks to external files.
For a multi-file focus series, the channel files must stay together at their
real location. Missing companions raise `RasterFormatError`.
See [dataset paths and symlinks](../user/paths.md#keep-multi-file-ome-tiff-images-together).

## Input reference

### Count sources

The reader looks for gene counts in this order:

1. `cell_feature_matrix.h5`
2. A Matrix Market directory named `cell_feature_matrix/` containing `matrix.mtx.gz`, `barcodes.tsv.gz` and `features.tsv.gz`
3. `cell_feature_matrix.tar.gz` containing those same three files under `cell_feature_matrix/`

Matrix barcodes and feature names must be nonempty and unique even for a points-only read. Each required archive member must occur exactly once. A transcript-only read can use the barcodes and feature names without extracting the matrix. For a deposit with only a Zarr count matrix, obtain one of the count sources above. The separate `cells.zarr.zip` supplies segmentation and cell-ID mappings.

### Identifier types

Cell-ID indexes on cell polygons and circles, and owning `cell_id` annotations on nucleus polygons, also retain Arrow storage (`uint64[pyarrow]` or `string[pyarrow]`). Nucleus indexes derived from mask labels retain their NumPy integer type. Identifier values and order are unchanged.

Integer domains are declared per artifact, so an unassigned transcript does not change a cells-table identifier type:

| Artifact / field | Parsed type and domain | Returned representation |
| --- | --- | --- |
| Integer-family cells and boundaries / `cell_id` | uint64, positive | Arrow-backed shapes; NumPy uint64 in final table annotations |
| Integer-family transcript / `cell_id` | int64, known cell ID or `-1` | Arrow-backed int64 |
| Cells / documented count columns | uint64, zero allowed; optional counts may be missing | NumPy uint64, nullable pandas UInt64 when missing |
| Boundaries / `label_id` | uint32, positive | NumPy uint32 mask labels |
| Transcript / `transcript_id`, `overlaps_nucleus` | uint64 and uint8 (0 or 1) | Arrow-backed unsigned integers |
| Transcript / `codeword_index` | uint32, zero-based | Arrow-backed uint32; 2³²−1 is preserved verbatim |
| Secondary analysis / `Cluster` | uint64, positive | Categorical decimal text, sorted numerically |
| Protein panel / `codeword_index` | uint64, zero allowed | Nullable pandas UInt64 in `var` |

The [10x output descriptions](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/xoa-output-understanding-outputs)
and [native Zarr specification](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/advanced/xoa-output-zarr)
define nonzero mask labels and zero-based codeword indexes. The maximum
uint32 codeword means unknown. Integer-family native store IDs and mask-linked
boundaries must fit positive uint32 labels. Cells and circle links retain
the full uint64 range. Matrix barcodes must match canonical decimal text
exactly. Unsigned fields reject negative numbers and overflow, including
hexadecimal overflow. Integer-family cell assignments in the transcript `cell_id` field
must be decimal digits or `-1` to avoid confusing a hexadecimal value with
the unassigned sentinel.

### Native segmentation and Parquet fields

A mask-only read inspects the native mask metadata and calibration.
Polygon reads also check identities and label ownership. Table reads add
segmentation methods and summary data. When available, native nucleus counts
must agree with the number of native nuclei per owner and each nonmissing
`cells` count. A missing column is filled from the native summary. Null values
in an existing column stay missing. Filtering simplified polygons never
changes these measurements.

Polygon-set cell and segmentation-method indexes must be nonnegative and below their respective population bounds, including unsigned source values. Native `cell_summary` storage must be float64, with one unique nonempty string name per column and the required nucleus centroid columns; unsupported storage types fail before conversion. NaN nucleus centroids mark cells without a nucleus; infinite centroids fail. Stored nucleus counts must be finite nonnegative integers below 2⁶⁴; they become uint64 after validating the float64 summary. Malformed values raise a contextual `ValueError` before conversion or indexing.

For cells, boundaries, and transcripts, the reader validates the names and
types of documented Parquet fields from the footer. Text fields support UTF-8
string and binary storage, including their large-width variants. Integer cell
IDs use integer storage. Other numeric fields use native integer or floating
storage and are converted with checked Arrow casts. Transcript `is_gene`
uses boolean storage. Additional cell annotations retain their source order
and are preserved for table construction.

### CSV twins

Compressed cell and boundary CSVs are read sequentially. They may contain concatenated gzip members and zero padding. Corrupt gzip data raises `ReaderFormatError` with the artifact path.

Arrow parses CSV twins, a plain `transcripts.csv`, the secondary-analysis CSVs, `metrics_summary.csv`, alignment matrices and Explorer selection CSVs directly into declared types. CSV twins and Parquet columns normalize to the same declared types; integer-family `cell_id` is positive uint64 in cells and boundaries, and signed int64 in transcripts to preserve `-1`; other families use text IDs. Arrow's CSV grammar is the contract:

- spaces and tabs around a number are trimmed, and integers may be hexadecimal (`0x10` reads as 16);
- an integer field rejects `2.0`, `2e0`, `+2` and values outside its type, except that the integer-family transcript `cell_id` accepts only decimal digits or `-1` (see above);
- floats are correctly rounded directly to their type (float32 for vertices and transcript coordinates), so `1e-400` reads as 0;
- every record has the header's width, also for columns that are not read; some malformed quoting is accepted, but every `transcripts.csv` record occupies one physical line, and a line with an odd number of double quotes fails when its partition is computed;
- in `cells.csv(.gz)` an empty field of a typed column is a missing value (nullable optional counts, NaN `nucleus_area`) and `NaN` reads as NaN; boundary, transcript, analysis, alignment and selection CSVs have no numeric missing values, so an empty numeric field is malformed;
- header names must be unique.

`metrics_summary.csv` must contain one data record and fit within 1 MiB.
Known counts such as `num_cells_detected` use uint64. Measurements and
fractions such as `region_area` and `fraction_transcripts_assigned` use
finite float64 values. Other fields, including new metrics, remain literal
text, preserving values like `007`. Empty fields become `None`. Quoted
text may contain newlines. Alignment matrices contain exactly three records.

## CLI examples

Use `python -m spatialdata_io xenium --help` for all available options.

### Python and command line

Select polygons and circles independently. Here the table links to polygons,
and both shapes follow the same invalid-cell policy. Use either Python or
the CLI with a fresh destination. Both write a table, cell boundaries and
cell circles, without images, masks or transcript points.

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

Repeat `--elements` for each required output. Use `--table-target none` for an
unlinked table, `--analysis` for secondary analysis and `--feature-types all`
or repeated exact type names to choose expression columns.

```bash
python -m spatialdata_io xenium --input outs --output cli.zarr \
    --elements table --elements cell_boundaries --elements cell_circles \
    --table-target cell_boundaries --invalid-geometries drop
```

## References

- [10x Genomics, Understanding Xenium outputs](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/xoa-output-understanding-outputs)
- [10x Genomics, Xenium Zarr outputs](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/advanced/xoa-output-zarr)
- [10x Genomics, Xenium Explorer image alignment](https://www.10xgenomics.com/support/software/xenium-explorer/latest/tutorials/xe-image-alignment)
