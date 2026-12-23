# Visium HD

```{index} !binned_outputs
```

{func}`spatialdata_io.visium_hd` reads one Space Ranger HD output directory.
Use `elements` to choose the products for a workflow. Calibrated products share the `global` slide frame in micrometres.
[Source points](#source-points) use the supplied full-resolution pixel frame. For a classic library
with spot positions in a CSV file, use [Visium](visium.md).

## Input

Pass the directory containing `binned_outputs/`. Keep the native
`square_002um/spatial/` positions and scale factors for images, segmentation
and reproducible placement across bin selections. The native count matrix
is optional when reading only larger bins. See [supported layouts](#supported-layouts)
for the Space Ranger 3.0, 3.1, 4.0 and 4.1 file trees.

To start with 8 and 16 µm bins, supply `filtered_feature_bc_matrix.h5`,
`spatial/tissue_positions.parquet` and `spatial/scalefactors_json.json`
in both `square_008um/` and `square_016um/`.

## Quick conversion

Choose one method and a new output directory. Keep the input available
until writing finishes.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import visium_hd

sdata = visium_hd("outs", elements=("bins",), bin_sizes=(8, 16))
sdata.write("sample.zarr")
```
:::
:::{tab-item} Command line
:sync: cli

```bash
python -m spatialdata_io visium-hd -i outs -o sample.zarr \
    --elements bins --bin-sizes 8 --bin-sizes 16
```
:::
::::

This writes the 8 and 16 µm label grids and their count tables.
[Reopen the store](../user-guide/spatialdata/saving.md) or check the
{option}`command options <python -m spatialdata_io visium-hd --input>`.

### Inspect the result in Python

Continue with `sdata` from the Python tab.

```python
table = sdata.tables["square_008um_table"]
print(table.obs[["region", "instance_id"]].head())
```

The printed rows refer to `square_008um`. Their positive `instance_id` values identify bins
in that grid. Zero means background.

For other workflows, [choose products](#selecting-elements),
[derive nucleus counts](#derived-nucleus-counts) or
[query bins with a QuPath annotation](#query-bins-with-a-qupath-annotation).

## Reduced deposits

The default `bin_geometry="auto"` returns labels. Without a native bin
directory the reader warns and fits registration from the finest selected
grid. This reads **bins and their tables only**. Requests for images or
segmentation, a missing requested size, an incomplete native directory
or inconsistent grid evidence raise an error.

A deposit can contain one or more coarse resolutions. The default Python
call `visium_hd("outs")` and the following command both read all stored
sizes. Each grid needs the three files listed below.

```bash
python -m spatialdata_io visium-hd -i outs -o bins.zarr
```

The finest selected resolution sets the reference. The reader fits the
map from array indices to full-resolution pixels, verifies **every** stored
site including background, and removes the fixed Space Ranger bin offset
to check the other grids. All grids must admit a common native extent.
Nominal centre spacing and square side lengths use the bin size in µm.
No native barcodes or counts are reconstructed.

A partial edge bin hides the precise native extent. The fit uses the
observed grid to orient `global` and place its origin. These can differ
slightly from a full import or a different choice of reference. Keep
the same reference when comparing separate imports. The
[registration record](#import-metadata) gives `transform_source="coarse_positions"`
and the reference size in `reference_bin_size_um`. The affine residuals
measure approximation error on the selected grid. The uncertainty of the
missing native edge remains unknown.

Fitting requires at least two rows, two columns and more than four sites.
For a smaller grid `auto` warns and returns pixel points. Explicit
`labels` and `squares` require a verified fit. A singular or inconsistent
fit fails. Choose `source_points` to read stored positions directly.

## Source points

For a reduced deposit supply these files for each stored positive even
size under `outs/binned_outputs/square_XXXum/`. Stage prefixed or compressed
GEO files under their unprefixed, decompressed names first.

- `filtered_feature_bc_matrix.h5` by default, or the selected raw matrix
- `spatial/tissue_positions.parquet`
- `spatial/scalefactors_json.json` with positive preview scales and consistent
  bin size, diameter and microns per pixel

```python
from spatialdata_io import visium_hd

sdata = visium_hd("outs", elements=("bins",), bin_sizes=(8,), bin_geometry="source_points")
```

```bash
python -m spatialdata_io visium-hd -i outs -o points.zarr \
    --elements bins --bin-sizes 8 --bin-geometry source_points
```

The example explicitly reads one size. Omit `bin_sizes` to read all
stored sizes as points, even on a complete export. This explicit choice
skips registration and the automatic fallback warning. Each size returns
`points["square_XXXum"]` linked to `tables["square_XXXum_table"]` by
one-based uint32 `instance_id` in matrix order. Barcodes remain observation
names. XY in `fullres_pixels` and `obsm["spatial_pixels"]` come directly
from `pxl_col_in_fullres` and `pxl_row_in_fullres`. The table retains those
columns, grid indices and tissue flags. There is no physical `spatial`
embedding or `global` transform. The [registration record](#import-metadata)
gives `transform_source="unregistered"`, `frame="fullres_pixels"` and `units="pixel"`.
It omits fit diagnostics for both explicit source points and automatic
fallback. The reader checks the declared `microns_per_pixel` against bin
size divided by the full-resolution diameter. This scalar alone cannot
describe rotation or projective distortion.

Every observed site in the zero-origin rectangle must occur once, including
off-tissue rows. Each filtered barcode must be in tissue. The observed bounds
cannot prove whether a complete outer row was omitted. Source points skip the
feature slice, images, segmentation and unselected grids.

## Output

| `elements` entry | Spatial element | Linked table |
| --- | --- | --- |
| `bins` | `labels["square_XXXum"]`, `shapes["square_XXXum"]` or source points | `tables["square_XXXum_table"]` |
| `cell_table` | `shapes["cell_boundaries"]` | `tables["cell_table"]` |
| `nucleus_boundaries` | `shapes["nucleus_boundaries"]` | — |
| `nucleus_table` | `shapes["nucleus_boundaries"]` | `tables["nucleus_table"]` |
| `fullres_image`, `hires_image`, `lowres_image`, `cytassist_image` | One entry in `images` with the requested name | — |

Bin sizes are returned in ascending order. `XXX` is the size in micrometres,
padded to at least three digits. For example, `square_008um_table` refers to
`square_008um` for labels, squares or source points.

### AnnData tables

`X` is a canonical SciPy CSR sparse array of UMI counts in float32 or float64. `bin_counts` and `cell_counts`
default to `"filtered"` and can independently select `"raw"`. `obs_names`
are the source barcodes in matrix order, including spatially unsorted filtered
barcodes. `var_names` gives the feature names in source order. Duplicate names
are made unique unless `make_var_names_unique=False`. `var` retains `gene_ids`,
`feature_types` and other available fields such as `genome`.

The count reader removes trailing NUL padding from fixed-width HDF5 strings.
Embedded NUL characters in barcodes, feature names, gene and probe IDs,
feature types or extra text tags raise an error before table construction.
Extra text tags can contain empty strings.

The reader rejects additional HDF5 datasets named `gene_ids`, `probe_ids`
or `feature_types`.
Other unusable or conflicting tag names receive a unique spelling and a
warning. A tag named `Genome` becomes `Genome_1` in cell and raw feature
matrices. Only the original `genome` field participates in nucleus aggregation.

Cell and nucleus polygon indexes and their linked table `instance_id` columns
use uint32 IDs from 1 through 999999999. These equal the positive nine-digit
ID in the canonical `cellid_<id:09d>-1` barcodes. Linked shapes follow the matrix order. Standalone nuclei retain GeoJSON order.
Zero, alternate barcode spellings, duplicate polygon IDs and IDs outside that
range raise before conversion.

| AnnData field | Contents |
| --- | --- |
| `obs["region"]`, `obs["instance_id"]` | In every table, the categorical target name and uint32 shape index or label value. |
| Bin table `obs["in_tissue"]` | uint8 tissue flag for each bin. |
| Bin table `obs["array_row"]`, `obs["array_col"]` | uint32 barcode-grid row and column. |
| Bin table `obs["pxl_row_in_fullres"]`, `obs["pxl_col_in_fullres"]` | Float64 position on the full-resolution image, in pixel row and column order. |
| `obsm["spatial"]` | XY micrometres in `global`. Bin tables use nominal bin centres. Cell and nucleus tables use vendor centroids when available. |

See [Coordinates and transformations](#coordinates-and-transformations) for the positional
conventions. Concatenation with tables using int64 instance identifiers
retains an integer dtype.

## Supported layouts

Space Ranger 3.0 and 3.1 produce binned outputs.

```text
outs/
├── hd_feature_slice.h5                 # or feature_slice.h5; required for CytAssist or no selected counts
├── binned_outputs/
│   ├── square_002um/
│   │   ├── filtered_feature_bc_matrix.h5
│   │   ├── raw_feature_bc_matrix.h5
│   │   ├── raw_probe_bc_matrix.h5      # probe-based assays, 2 µm only
│   │   └── spatial/
│   │       ├── tissue_positions.parquet
│   │       ├── scalefactors_json.json
│   │       ├── tissue_hires_image.png   # optional
│   │       ├── tissue_lowres_image.png  # optional
│   │       └── cytassist_image.tiff     # optional
│   ├── square_008um/                   # same structure
│   └── square_016um/                   # same structure
└── spatial/                           # optional; each image takes precedence over its 2 µm copy
```

Space Ranger 4.0 and 4.1 also support segmentation.

```text
outs/
├── feature_slice.h5                    # required for CytAssist or no selected counts; otherwise optional
├── binned_outputs/                    # as above
├── barcode_mappings.parquet            # alternative: inside segmented_outputs/
├── segmented_outputs/
│   ├── filtered_feature_cell_matrix.h5
│   ├── raw_feature_cell_matrix.h5
│   ├── cell_segmentations.geojson
│   ├── nucleus_segmentations.geojson
│   └── spatial/scalefactors_json.json
└── spatial/                           # optional; each image takes precedence over its 2 µm copy
```

Stored custom even sizes such as `square_006um/` use the same bin structure.
Loose downloads may prefix `feature_slice.h5`, `hd_feature_slice.h5` and
`barcode_mappings.parquet` with a dataset name. Discovery checks the root
and the indicated directories. Multiple candidates for a required file raise.
See the [dataset path policy](../user-guide/spatialdata/paths.md) for staging and symlinks.

### Extracted downloads

You can also read a single run assembled from extracted downloads.
For example, point the reader at the parent of these entries.

```text
dataset/
├── slide_feature_slice.h5
├── slide_binned_outputs/
│   └── binned_outputs/
│       ├── square_002um/
│       └── square_008um/
└── slide_spatial/
    └── spatial/
        ├── tissue_hires_image.png
        ├── tissue_lowres_image.png
        └── cytassist_image.tiff
```

Use exactly one bin layout. The reader accepts the usual `binned_outputs/`,
a single `<prefix>_binned_outputs/binned_outputs/`, or the square directories
directly under the input root. It never combines grids from separate layouts.

One root image directory may supply selected images, either `spatial/` or
`<prefix>_spatial/spatial/`. Each missing image falls back independently
to the native 2 µm spatial directory. Selecting only `elements=("bins",)`
skips image discovery. Images still require native calibration.

Nonempty download prefixes on selected bins, root images, feature slices
and barcode mappings must agree. The reader uses staged names before
following symlinks. A wrapped image directory requires a matching prefix on
another consumed source. For anonymous bins, verify that the images belong
to the run and stage them directly under `spatial/` if necessary.
Prefixes describe packaging only. Library IDs and software versions are
checked independently inside the selected HDF5 files.

### Files to keep for each selection

- Images and segmentation require native 2 µm positions and scale factors. The grid
  must be complete. Its dimensions come from the feature slice if available,
  otherwise from the position columns.
- Keep the chosen bin directories. With `bin_sizes="all"`, all bin
  directories must be valid. For `elements="all"` with default bin options,
  the native 2 µm directory can provide calibration alone when the filtered
  matrix is absent. Naming that bin size requires its matrix.
  If you skip cell and nucleus products, the
  segmentation directory is ignored.
- Keep a feature slice when selecting CytAssist or when selecting no counts,
  including images alone or nucleus boundaries alone. Other workflows may
  omit it. The reader uses `nrows`, `ncols`, `spot_pitch` and
  `transform_matrices` from its JSON metadata. Other keys such as `sample_id`
  and `hd_layout_json` are ignored.

## Import metadata

Read the same record from a Python result or a reopened Zarr store.

```python
record = sdata.attrs["spatialdata_io"]
dataset = record["dataset"]
source = dataset["source"]
registration = dataset["registration"]
print(registration["transform_source"], registration["frame"], registration["units"])
print(source["microns_per_pixel"])
```

`dataset["library_id"]` holds the common library ID when declared.
When bins are present, `dataset["bin_geometry"]` gives the actual output
(`labels`, `squares` or `source_points`). For reduced deposits and source
points, `dataset["bin_counts"]` records the selected count population.

`registration` describes the shared microscope mapping. Calibrated reads
use `frame="global"` and `units="micrometer"`. The record includes the
reference grid size in `reference_bin_size_um` and the maximum and RMS
[affine errors](#coordinates-and-transformations) in micrometres.

| `registration["transform_source"]` | Evidence |
| --- | --- |
| `feature_slice` | Declared microscope transform checked against the native 2 µm positions. |
| `positions` | Microscope transform fitted from native 2 µm positions. |
| `coarse_positions` | Fit from the finest selected grid in a reduced deposit. |
| `unregistered` | Stored full-resolution pixel positions without a fit or reference grid. |

CytAssist uses a separate camera transform. Only a result containing
`cytassist_image` has `record["elements"]["cytassist_image"]["interpolation"]`,
which is `"bilinear"`.

### Source declarations

All selected matrices and any feature slice in use must agree on their
declared software version and library ID. This includes raw 2 µm counts
for nucleus tables. Probe matrices can omit both values. Missing values
are ignored. Text attributes must be nonempty UTF-8. Unselected matrices
do not supply missing metadata.

The reader omits unavailable declarations. These file and producer versions
leave the dataset-level `record["format_version"]` unset.

| Lookup | Meaning |
| --- | --- |
| `source["spaceranger_version"]` | Common producer label after removing a leading `spaceranger-`. Any prerelease or vendor suffix must agree. |
| `source["spaceranger_version_labels"]` | Distinct HDF5 `software_version` labels in sorted order. For example, `"4.1.0"` and `"spaceranger-4.1.0"` identify the same release. |
| `source["count_matrix"]["format_versions"]` | Sorted distinct positive integer HDF5 format versions of selected matrices. |
| `source["feature_slice"]["format_version"]` | Text version declared by the feature slice. |
| `source["microns_per_pixel"]` | Nominal size of one full-resolution microscope pixel in µm. |
| `source["bins"]["square_XXXum"]` | For reduced deposits and source points, each selected grid's `bin_size_um`, `tissue_hires_scalef` and `tissue_lowres_scalef`. |

The reader identifies the layout from filenames and fields. The two HDF5
format versions have distinct meanings. See the [10x HDF5 matrix writer](https://github.com/10XGenomics/spaceranger/blob/0bc95c49e1c4db6247a97ed57998f7fe3719e2fa/lib/python/cellranger/matrix.py#L506-L518)
and [10x feature-slice writer](https://github.com/10XGenomics/spaceranger/blob/0bc95c49e1c4db6247a97ed57998f7fe3719e2fa/lib/rust/hd_feature_slice/src/io.rs#L121-L137).

CytAssist placement requires the feature slice and its non-null CytAssist
matrix pair, even when the reader fits the microscope transform. Analysis,
molecule information and 4.1 cell-type annotations are outside this reader's
contract.

## Selecting elements

With `elements="all"`, include available bin sizes, cell tables, nucleus
boundaries, previews and CytAssist. Derive a nucleus table when the selected cell
matrix, nucleus polygons, barcode mappings and raw native counts are present. A
supplied original is included. Images and segmentation require native calibration.
In a reduced deposit, select `elements=("bins",)` to ignore those products and use
the coarse grid alone.

With a native grid, omit `elements` to read all stored bin sizes, the cell table when cell
boundaries exist, available nucleus boundaries and PNG previews, and a
supplied original. Use `bin_sizes` to narrow the bin selection. Present
products must have their required inputs. The default excludes nucleus counts and
CytAssist. Use `"all"` or name them explicitly to include them.

An explicit sequence replaces the defaults. Every product listed is required.
Use distinct names and at least one product. To skip bins, omit `"bins"` from
the sequence. With bins selected, use `bin_sizes="all"` or a sequence of
distinct positive even sizes. The reader uses stored resolutions only.

Choose one example for your assay. The first requires a probe matrix.
The others require segmentation outputs and [nucleus inputs](#nucleus-matrix-validation).

```python
# A native probe matrix with linked 2 µm labels.
probes = visium_hd("outs", elements=("bins",), bin_sizes=(2,), bin_counts="raw_probe")

# Nucleus counts and polygons for the raw cell population.
nuclei = visium_hd("outs", elements=("nucleus_table",), cell_counts="raw")

# Read the native raw feature matrix once for both products.
joint = visium_hd("outs", elements=("bins", "nucleus_table"), bin_sizes=(2,), bin_counts="raw")
```

`cell_counts` selects the population for both tables. A nucleus table requires
the selected cell matrix, nucleus polygons, raw 2 µm feature counts and barcode
mappings. Add `"cell_table"` to read cell polygons and return the cell table too.
Selecting `"nucleus_boundaries"` alone reads the source polygons without a matrix.

With the default elements, `visium_hd("outs", cell_counts="raw")` requires
cell polygons and `raw_feature_cell_matrix.h5`. On a bins-only native export
or one with only unlinked nuclei, this raises `ValueError`. Omit `cell_counts`
to read those products, or select `"nucleus_table"` when its inputs are
available. If cell polygons are present and the requested raw matrix is
missing, the reader raises `FileNotFoundError` with the matrix path.

### Original microscope image

Supply the exact image used for registration with `fullres_image_file`.
Relative paths start at `outs/` even when the process runs from another
directory. Absolute paths can identify a separately staged image. With
explicit `elements`, include `"fullres_image"` and supply the file together.

```python
# Include a bundled original with the default products.
slide = visium_hd("outs", fullres_image_file="tissue_image.tif")

# Read only the original from a staged subdirectory.
image = visium_hd(
    "outs",
    elements=("fullres_image",),
    fullres_image_file="microscope_image/slide.tif",
)
```

## Coordinates and transformations

`global` uses micrometres on the manufactured 2 µm grid, rigidly oriented like
the microscope image. Its origin is the fitted affine position of full-resolution pixel `(0, 0)`;
the exact projective position can differ by the reported registration residual.
The polar decomposition of the fitted image-to-slide affine determines the
orientation, including reflection. Bin squares, segmentation vertices and
`obsm["spatial"]` are stored in this frame; vectors carry identity transforms.
The bin source `pxl_col_in_fullres` and `pxl_row_in_fullres` columns remain in
`obs` for traceability.

For calibrated products, every selected positions file must agree with the common registration, including
rows absent from filtered counts. For bin factor `k = size_um / 2`, Space Ranger
writes the source pixel position as `H(k * col, k * row) + offset`, where
`offset = (H(k - 1, k - 1) - H(0, 0)) / 2` and `H` is the 2 µm homography.
The offset also applies to partial edge bins. This is the producer's image-space
convention, which differs from projecting each nominal centre when registration
is projective. The reader checks it with the same maximum 1e-9 pixel residual
used to validate the base registration; inconsistent selected-bin artifacts raise.
See the [Space Ranger bin-position implementation](https://github.com/10XGenomics/spaceranger/blob/0bc95c49e1c4db6247a97ed57998f7fe3719e2fa/lib/rust/spatial/src/stages/bin_count_matrix.rs#L99-L124).
The source pixel columns are preserved; physical geometry uses nominal grid
centres and extents.

[Space Ranger scales the bin size and diameter by the same factor](https://github.com/10XGenomics/spaceranger/blob/0bc95c49e1c4db6247a97ed57998f7fe3719e2fa/lib/rust/spatial/src/stages/bin_count_matrix.rs#L308-L319).
The reader checks that `microns_per_pixel` agrees across selected grids
to a relative tolerance of `1e-12`. For example, `--bin-sizes 16` raises
`ReaderFormatError` if the 16 µm grid disagrees with the 2 µm grid used
for calibration, even when the 2 µm table is omitted. Unselected coarse
grids are ignored. Reduced deposits and explicit `source_points` use the
finest selected grid as the reference.

Squares have the exact nominal physical side length, including the last partial
row or column. They can extend beyond the captured barcodes (for example 4 µm
at the 16 µm edge of a 3350-square grid). Labels encode the same nominal squares:
zero is background and table-order instance IDs start at one. Their lazy
uint32 grids carry exact scale and rigid orientation transforms, without a
half-bin shift. Use the labels for large grids and select `bin_geometry="squares"`
when you need polygon operations.

On native exports, when the feature slice is absent or its microscope matrix
pair is null, the reader warns that it fitted a homography using native grid landmarks.
The [registration record](#import-metadata) distinguishes this fit from a
supplied transform. Malformed or inconsistent matrices fail validation.

Segmentation vertices and vendor centroids are reprojected through the inverse
microscope homography. The reader checks the declared or fitted homography
against every native bin position at a maximum error of 1e-9 pixels.
Pre-4.1 boundaries can lack vendor centroids. Calibration needs at least
two rows and two columns. A projective horizon anywhere in the slide footprint,
including the outer half-pitch, makes the registration invalid.

Microscope pixels retain their source values and carry a least-squares affine
into the physical frame. For projective registration this mapping is approximate.
The [registration record](#import-metadata) reports `image_affine_max_residual_um`
and `image_affine_rms_residual_um` over the complete native grid.
For reduced exports, these residuals cover the finest selected bin grid.
For positions and measurements in the calibrated slide frame, use the image's
transformation to `global`.
Hires and lowres transforms compose the affine with the supplied inverse scale
factor; padded short dimensions do not change that scale.

Each calibrated table describes float64 XY micrometres in `uns["spatialdata_io_positions"]`, distinguishing nominal bin centres, vendor cell centroids and vendor nucleus centroids in the calibrated `global` slide frame. Missing centroid properties yield no canonical array or declaration for that product. Nucleus tables never inherit cell positions; polygon centroids are not substituted.

### Query bins with a QuPath annotation

For polygons exported in full-resolution pixels of the same microscope image as `fullres_image`, apply that image's transform to the annotation. This example selects every returned 8 µm bin whose square intersects an annotation, including edge touches. Each selected bin contributes its complete expression row once, even where annotations overlap.

```python
from spatialdata import transform
from spatialdata.transformations import get_transformation, set_transformation

from spatialdata_io import geojson, visium_hd

sdata = visium_hd(
    "outs",
    elements=("bins", "fullres_image"),
    bin_sizes=(8,),
    bin_geometry="squares",
    fullres_image_file="tissue_image.tif",
)
annotations = geojson("annotations.geojson", coordinate_system="microscope_pixels", invalid_geometries="raise")
image_to_slide = get_transformation(sdata.images["fullres_image"], to_coordinate_system="global")
set_transformation(annotations, image_to_slide, to_coordinate_system="global")
roi = transform(annotations, to_coordinate_system="global").geometry.union_all()

bins = sdata.shapes["square_008um"]
hits = bins.sindex.query(roi, predicate="intersects")
table = sdata.tables["square_008um_table"]
selected = table[table.obs["instance_id"].isin(bins.index.take(hits)), :]
registration = sdata.attrs["spatialdata_io"]["dataset"]["registration"]
max_residual_um = registration["image_affine_max_residual_um"]
```

`selected.X` contains per-bin expression in the table's original row and feature order. For a hires or lowres annotation, use that image's transform. For a crop, include its offset and any change in pixel size. With projective registration, `max_residual_um` gives the maximum affine-fit error over the capture grid. Compare it with the precision you need near the annotation boundary.

## Format-specific behavior

### Bin identities

Each position must have the canonical `s_002um_00000_00000-1` spelling for
its size, row and column. The reader checks the entire positions grid, including
sites absent from the matrix. Every selected matrix barcode must identify a
unique site within that grid. Filtered feature matrices must contain only
in-tissue bins. Raw matrices may include background. A raw matrix with only
in-tissue entries cannot be distinguished from a filtered subset by this
check alone. A matrix carrying probe IDs cannot serve as a feature matrix.

### Probe counts

For a probe-based assay, `bin_counts="raw_probe"` and `bin_sizes=(2,)`
select `binned_outputs/square_002um/raw_probe_bc_matrix.h5`.
`square_002um_table` contains one column per probe and one row per observed
barcode in the matrix, including barcodes outside tissue. Its shapes or labels
cover those same barcodes. Probe IDs are unique and index `var`. The table
preserves `probe_ids`, `probe_name`, `gene_ids`, `gene_name`, `genome`,
`probe_region` and the vendor's boolean `filtered_probes` annotations.
The reader takes probe IDs from `matrix/features/id`, target gene IDs from
`matrix/features/gene_id` and probe names from `matrix/features/name`.
An extra `probe_name` dataset raises an error. Tags such as `Probe_Name` and
`Filtered_Probes` receive suffixes so the original names and flags stay intact.

`obs["filtered_barcodes"]` preserves the matrix's boolean barcode flags, while
`in_tissue` comes from the positions file. Counts retain probes and barcodes
with either flag value. Nucleus reconstruction still uses the raw 2 µm
feature matrix. The nested target-set membership is available in the source file.
[Space Ranger output guide](https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/output-overview)

### Derived nucleus counts

10x supplies cell matrices but no nucleus matrix. The nucleus table sums **raw
2 µm counts** over bins with `in_nucleus=True`, including bins outside the tissue
mask, in the selected cell population's order. Returned counts follow the
[completed-count dtype policy](../user-guide/spatialdata/tables.md#raw-count-precision).
The raw 2 µm matrix and its barcode annotations stay in memory until
aggregation finishes. Check [matrix compatibility and precision](#nucleus-matrix-validation)
before combining raw bin and cell counts.

`invalid_geometries="keep"` preserves source topology. `"drop"` removes an invalid
returned cell polygon with its cell table row and associated nucleus. An invalid
nucleus removes only its nucleus polygon and nucleus table row. `"raise"` rejects
invalid geometry. Missing or malformed geometries, holes, MultiPolygons, duplicate
IDs and nonfinite coordinates raise in every mode. When both polygon files
are selected, each nucleus must have a source cell owner before filtering.
An owner can be absent from the filtered cell matrix. An empty linked
population raises an error.

### Nucleus matrix validation

The cell and raw 2 µm feature matrices must have matching `gene_ids`,
`genome` and `feature_types` in the same order. Counts must be finite,
nonnegative integers. Duplicate barcode-feature entries fail.

```{note}
To keep integer sums exact, the maximum decoded count times the maximum
number of contributing bins must be at most 2⁵³. The reader rejects larger
bounds even when the final sums would fit. Completed counts use float32
through 2²⁴ and float64 above that threshold.
```

Every raw barcode must occur once in the mapping. Reordered mapping rows are
matched by barcode. Missing cell assignments are allowed. Unassigned bins and
bins assigned to cells outside the selected population contribute to no returned
nucleus.

### Image selection and registration

A file whose first bytes are a
TIFF or BigTIFF signature is read as TIFF whatever its suffix (including
`.btf`). For PNG and JPEG, the suffix of the supplied name
selects the decoder, including when that name is a symlink. A TIFF
must have one series unless `tiff_series` selects one; several series without
a selection raise `ReaderFormatError`. `data_axes` overrides the
TIFF's declared axes as one case-insensitive string such as `"CYX"`;
`data_axes` and `tiff_series` raise for a PNG or JPEG image. Declared axes
that cannot become `c, y, x` raise `ReaderFormatError`, and
`data_axes` that do not fit the file raise a `ValueError` naming the image.
The reader checks each selected preview's width and height against the
original image, or compares lowres against hires when only previews are
available. The check uses the declared scale factors and allows one pixel of
rounding or padding per preview axis. For example, Space Ranger 4.0.1 can
repeat the final lowres row without changing its declared scale factor.
Even for a single preview, the extent in full-resolution pixels and the
global coordinates of all four corners must be finite. Otherwise the reader
raises a `ReaderFormatError` identifying the preview file.

Hires, lowres and requested CytAssist images are resolved independently. For
each artifact, `spatial/` at the dataset root takes precedence over
`binned_outputs/square_002um/spatial/`; an absent root copy falls back to its
2 µm copy. An empty or partially populated root directory therefore preserves
available bin-level images. A malformed higher-priority entry raises instead
of falling back. Explicitly selected images are required.

All images use `(c, y, x)`, preserve source channel order and dtype, and use the
shared [raster options](../user-guide/spatialdata/rasters.md). `scale_factors` applies only to the
full-resolution image and must not reduce it below one pixel. `chunks` controls
image chunks and the spatial chunks of labels. TIFF crops can read whole
tiles or strips. PNG and JPEG decode the whole frame. Keep the original
files available until computation or writing finishes.

Channel coordinates follow one rule for every image:

| Source | Channel coordinates |
| --- | --- |
| Samples the file declares RGB: TIFF `PhotometricInterpretation` RGB (alpha through `ExtraSamples`) or JPEG-compressed YCbCr, PNG colour types 2, 3 and 6, three-component JPEG | `r, g, b` or `r, g, b, a` |
| OME-TIFF whose channel axis is the OME channel (or samples) axis, or a single-channel OME-TIFF | OME channel names when all are nonempty and unique, else OME channel IDs; `<name or ID>:sample:<k>` for an OME channel with several samples |
| Anything else, including an axis reinterpreted as channels with `data_axes` | positions `0, 1, ...` |

The channel count and dtype never make an image RGB: a four-channel
fluorescence TIFF keeps its OME names (for example `DAPI, CD3, CD8, PanCK`) or
positions. A CytAssist TIFF with fluorescence channels follows the same rule.

The `cytassist_image` is resampled onto a regular physical grid on demand.
Bilinear interpolation preserves the source channels and dtype, so integer
values are rounded. Pixels outside the projected image are zero. Pixel
dimensions and pitch must be finite and positive.

## Performance and memory

Bin labels are lazy uint32 grids with zero background. Tables and selected
polygons are eager. A complete 6.5 mm grid contains 11.2 million native bins,
about 45 MB as uncompressed uint32 pixels alone. The 11 mm grid has about
30.5 million bins. Exact square polygons can require several GiB.
Choose only the resolutions you need. The native grid still supplies
positions for calibration.

A registered CytAssist image can have at most 16,384 tiles. If you hit
this limit, check the registration and increase the spatial chunk sizes.
Keep all image inputs available until computation or writing finishes.

## CLI examples

This conversion requires segmentation outputs, the raw cell matrix, raw 2 µm
feature counts and barcode mappings. It writes the cell and nucleus tables
with their polygons. Use a new destination.

Repeat `--elements` once per product and `--bin-sizes` once per resolution.
Omit `--bin-sizes` or pass `all` on its own for all stored sizes.

```bash
python -m spatialdata_io visium-hd --input "outs" --output "segmentation.zarr" \
    --elements cell_table --elements nucleus_table --cell-counts raw
```

For multiple samples, use `spatialdata.concatenate({"sample_a": a, "sample_b": b})`
to suffix element names and update table regions and observation names together.
Separate coordinate systems are needed if samples are not physically aligned.

Malformed layouts and inconsistent identity or calibration raise
[`ReaderFormatError`](../reference/api.md#format-errors). For bin alignment
failures, check the source in the traceback. An out-of-grid matrix barcode
points to the count matrix. An invalid position in the exported grid
points to `tissue_positions.parquet`, even for a bin absent from the matrix.

## References

- [10x Genomics, Space Ranger spatial outputs](https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs)
- [10x Genomics, Space Ranger feature-barcode matrices](https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/space-ranger-feature-barcode-matrices)
- [10x Genomics, Space Ranger segmented outputs](https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/segmented-outputs)
