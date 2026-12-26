# Visium HD

```{index} !binned_outputs
```

{func}`spatialdata_io.visium_hd` reads one Space Ranger HD output directory.
Calibrated products share the `global` slide frame in micrometres.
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

sdata = visium_hd(
    "outs",
    elements=("bins",),
    bin_sizes=(8, 16),
)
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

On a complete export this writes `square_008um` and `square_016um` label
grids linked to `square_008um_table` and `square_016um_table`. It skips other sizes,
images and segmentation. [Reopen the store](../user-guide/spatialdata/saving.md#reopen-the-store)
or check the {option}`command options <python -m spatialdata_io visium-hd --input>`.

### Inspect the result in Python

Use `sdata` from the Python tab or set `sdata = stored` after reopening.

```python
dataset = sdata.attrs["spatialdata_io"]["dataset"]
print(dataset["bin_geometry"], dataset["registration"]["units"])
table = sdata.tables["square_008um_table"]
print(table.obs[["region", "instance_id"]].head())
```

Expect `labels micrometer` on a complete export. Positive IDs refer to
bins in `square_008um`. Zero marks background. Without the native 2 µm
grid, `auto` can return [source points](#source-points) in **full-resolution pixels**.
Use `bin_geometry="labels"` to require calibrated grids.

## Output

| `elements` entry | Spatial element | Linked table |
| --- | --- | --- |
| `bins` | `labels["square_XXXum"]`, `shapes["square_XXXum"]` or `points["square_XXXum"]` | `tables["square_XXXum_table"]` |
| `cell_table` | `shapes["cell_boundaries"]` | `tables["cell_table"]` |
| `nucleus_boundaries` | `shapes["nucleus_boundaries"]` | — |
| `nucleus_table` | `shapes["nucleus_boundaries"]` | `tables["nucleus_table"]` |
| `fullres_image`, `hires_image`, `lowres_image`, `cytassist_image` | One entry in `images` with the requested name | — |

`XXX` is the bin size in µm, padded to at least three digits.
Sizes appear in ascending order.

### AnnData tables

`X` holds [sparse CSR counts](../user-guide/spatialdata/tables.md#raw-count-precision)
in float32 or float64. `obs_names` are source barcodes in matrix order.
`var_names` are feature names in source order, made unique unless
`make_var_names_unique=False`. **Raw probe matrices use probe IDs instead.**

| Field | Contents |
| --- | --- |
| `var` | `gene_ids`, `feature_types` and other available annotations such as `genome` for feature matrices |
| `obs["region"]`, `obs["instance_id"]` | Categorical target name and uint32 label, shape or point ID |
| Bin `obs` | uint8 `in_tissue`, uint32 `array_row` and `array_col`, float64 `pxl_row_in_fullres` and `pxl_col_in_fullres` |
| `obsm["spatial"]` | Calibrated XY in `global` µm for nominal bin centres or available vendor cell and nucleus centroids |
| `obsm["spatial_pixels"]` | Source points only. XY in `fullres_pixels` with no `spatial` embedding or `global` transform. |

See `uns["spatialdata_io_positions"]` for the frame of each float64 array.
Missing vendor centroids leave no position array. Nuclei never inherit cell
centres.

## Selecting elements

On a native export the default includes all stored bins, a cell table when
cell boundaries exist, available nucleus boundaries and PNG previews, and a
supplied original. `elements="all"` also discovers CytAssist and derives a
nucleus table when its inputs are available. An
[explicit sequence](../user-guide/spatialdata/selection.md) requires exactly
the named products. Omit `"bins"` from it to skip all bin tables.

| Task | Selection | Required inputs |
| --- | --- | --- |
| Limit resolutions | `elements=("bins",), bin_sizes=(8, 16)` | Each selected matrix, positions and scale factors. Sizes must be distinct, positive, even and stored. |
| Load one image | For example `elements=("hires_image",)` | Image, native grid and feature slice for image-only reads |
| Load cells | `elements=("cell_table",)` | Cell polygons and cell matrix |
| Load nucleus outlines | `elements=("nucleus_boundaries",)` | Nucleus polygons and a feature slice when no counts are selected |
| [Derive nucleus counts](#derived-nucleus-counts) | `elements=("nucleus_table",)` | Cell matrix, nucleus polygons, barcode mappings and raw 2 µm feature counts |

To keep both tables, [save cell and nucleus counts with polygons](#save-cell-and-nucleus-counts-with-polygons).

**Images and segmentation require native 2 µm positions and scale factors.**
Keep the feature slice for CytAssist or when selecting no counts.
A native grid used only for calibration needs no matrix. With
`elements="all"` and default bin options, a missing filtered native matrix
leaves that grid available for calibration. Requesting the 2 µm table
explicitly requires its matrix.

### Choose counts

`bin_counts` and `cell_counts` default to `"filtered"` and independently
accept `"raw"`. Filtered bins must be in tissue. Raw bins may include
background. `cell_counts` sets the population for both segmentation tables.
With default elements, `cell_counts="raw"` requires cell polygons and
`raw_feature_cell_matrix.h5`. Select `"nucleus_table"` alone to read
nucleus counts without cell polygons.

For a probe-based assay, use `bin_counts="raw_probe"` with `bin_sizes=(2,)`.

```python
from spatialdata_io import visium_hd

probes = visium_hd(
    "outs",
    elements=("bins",),
    bin_sizes=(2,),
    bin_counts="raw_probe",
)
```

This reads `raw_probe_bc_matrix.h5`, including off-tissue barcodes and
all probes regardless of `obs["filtered_barcodes"]` and
`var["filtered_probes"]`. Several probes can target one gene.
`var` retains `probe_ids`, `probe_name`, `gene_ids`, `gene_name`,
`genome` and `probe_region`. Nucleus counts still use raw features.

### Original microscope image

Use the exact original from Space Ranger registration. Relative paths
start at the input directory. Absolute paths can point elsewhere.
For an explicit selection supply both the file and `"fullres_image"`.

```python
from spatialdata_io import visium_hd

# Include a bundled original with the default products.
slide = visium_hd("outs", fullres_image_file="tissue_image.tif")

# Read only the original from a staged subdirectory.
image = visium_hd(
    "outs",
    elements=("fullres_image",),
    fullres_image_file="microscope_image/slide.tif",
)
```

## Reduced deposits

Without a native grid the default reads **bins and their tables only**.
Use `elements=("bins",)` to ignore images and segmentation even when
present. Stage prefixed or compressed GEO files under their unprefixed,
decompressed names. Keep the matrix, positions and scale factors together
in each `square_XXXum/`.

`bin_geometry="auto"` warns and fits the finest selected grid. The result
uses nominal bin sizes in µm. A partial edge bin hides the native extent,
so origin and orientation can differ across imports. **Keep the same
reference resolution when comparing imports.** No native barcodes or
counts are reconstructed.

A verified fit requires two or more rows and columns and more than four
sites. With fewer sites, `auto` warns and returns pixel points. Explicit
`"labels"` and `"squares"` require a verified fit. Singular or conflicting
fits and incomplete native directories fail.

## Source points

To use exported pixels directly on either a reduced or a complete export,
select bins alone with `bin_geometry="source_points"`. This skips
registration and its fallback warning.

```python
from spatialdata_io import visium_hd

sdata = visium_hd(
    "outs",
    elements=("bins",),
    bin_sizes=(8,),
    bin_geometry="source_points",
)
```

```bash
python -m spatialdata_io visium-hd -i outs -o points.zarr \
    --elements bins --bin-sizes 8 --bin-geometry source_points
```

Omit `bin_sizes` for all stored sizes. One-based `instance_id` links
points to table rows in matrix order. XY comes from `pxl_col_in_fullres`
and `pxl_row_in_fullres`. The declared `microns_per_pixel` must agree with
bin size divided by the full-resolution diameter. This scalar alone cannot
describe rotation or projective distortion.

## Coordinates and transformations

Calibrated `global` coordinates use µm on the slide, oriented like the
microscope image, including reflection. The origin comes from the fitted
position of full-resolution pixel `(0, 0)`. Bin squares, segmentation
vertices and `obsm["spatial"]` already use this frame.

Use lazy `labels` for large grids or `bin_geometry="squares"` for
[polygon queries](#query-bins-with-a-qupath-annotation). Both represent nominal physical squares, including partial edge
bins that can extend beyond captured barcodes. IDs start at one in matrix
order. Labels have no half-bin shift.

The reader checks the feature slice's microscope mapping against native
positions. If the slice is absent or its microscope matrix pair is null,
the reader warns and fits a projective mapping from native landmarks.
Its inverse maps segmentation vertices and vendor centroids into slide
coordinates. Inconsistent matrices fail.

Microscope images preserve source pixels. The image transform to `global`
approximates projective registration with an affine fit. Hires and lowres
previews also use the inverse Space Ranger scale. Check the
[registration residuals](#import-metadata) before interpreting small distances.

### Query bins with a QuPath annotation

For annotations in the original microscope image's full-resolution pixels,
apply its transform. This query includes edge touches and counts each
intersecting 8 µm bin once, even where annotations overlap.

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
annotations = geojson(
    "annotations.geojson",
    coordinate_system="microscope_pixels",
    invalid_geometries="raise",
)
image_to_slide = get_transformation(
    sdata.images["fullres_image"],
    to_coordinate_system="global",
)
set_transformation(annotations, image_to_slide, to_coordinate_system="global")
roi = transform(annotations, to_coordinate_system="global").geometry.union_all()

bins = sdata.shapes["square_008um"]
hits = bins.sindex.query(roi, predicate="intersects")
table = sdata.tables["square_008um_table"]
selected = table[table.obs["instance_id"].isin(bins.index.take(hits)), :]
registration = sdata.attrs["spatialdata_io"]["dataset"]["registration"]
max_residual_um = registration["image_affine_max_residual_um"]
```

`selected.X` keeps complete rows in source order. Compare `max_residual_um`
with the precision you need near annotation edges. For a preview annotation
use the preview transform. For a crop include its offset and any scale change.

## Nucleus counts, segmentation and images

### Derived nucleus counts

10x supplies cell matrices. The reader derives nucleus counts by summing
**raw 2 µm feature counts** over bins with `in_nucleus=True`, including
off-tissue bins. The chosen cell matrix sets population and order.
Unassigned bins and bins owned by other cells contribute nothing.
Keep the raw matrix and barcode annotations in memory during aggregation.

Each raw barcode must occur once in the mapping. Row order can differ.
The two matrices must match on `gene_ids`, `genome` and `feature_types`
in order. Counts must be finite nonnegative integers. Duplicate entries
fail. For exact sums, the maximum decoded count times the maximum number
of contributing bins cannot exceed 2⁵³.

### Segmentation and dropped rows

Cell and nucleus shapes use the positive numeric ID from `cellid_<id:09d>-1`
(1–999999999). Linked shapes follow matrix order. Standalone nuclei keep
GeoJSON order. With both sources selected, every nucleus must have a
source cell before filtering, even outside the filtered population.

`invalid_geometries="keep"` retains source topology. `"raise"` rejects invalid
polygons. `"drop"` removes an invalid cell with its linked row and nucleus.
Dropping a nucleus removes only its polygon and linked row. Missing or
malformed geometry, holes, MultiPolygons, duplicate IDs, nonfinite
coordinates and empty linked populations fail in every mode.

### Images

The original accepts TIFF, BigTIFF (including BTF), PNG and JPEG.
TIFF signatures take priority over suffixes. For PNG and JPEG use the
correct suffix on the supplied path. Only TIFF supports `data_axes`
(for example `"CYX"`) and `tiff_series`, required for multiple series.

Images preserve dtype and channel order in `c, y, x`. Declared colour
samples use colour names. Scientific channels use OME names, IDs or
positions. See [channel and preview checks](visium.md#images-and-channels).
A preview may differ by one pixel per axis through rounding or padding.

CytAssist requires its own matrix pair in the feature slice. Bilinear
resampling onto a regular physical grid rounds integer values and fills
pixels outside the projected image with zero.

## Performance and memory

Bin labels are lazy uint32 grids with zero background. Tables and selected
polygons are eager. A complete 6.5 mm grid contains 11.2 million native bins,
about 45 MB as uncompressed uint32 pixels alone. The 11 mm grid has about
30.5 million bins. Exact square polygons can require several GiB.
Choose only the resolutions you need. The native grid still supplies
positions for calibration.

[Raster options](../user-guide/spatialdata/rasters.md) apply `scale_factors`
only to the original and `chunks` to images and spatial label axes.
TIFF crops may read whole tiles or strips. PNG and JPEG decode whole frames.
Keep sources available through computation or writing. If CytAssist exceeds
16,384 tiles, check registration and increase spatial chunk sizes.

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

One root directory (`spatial/` or `<prefix>_spatial/spatial/`) supplies
images. Each missing image falls back independently to the native 2 µm
directory. Malformed preferred files fail. Selecting only bins skips images.

Selected download prefixes must agree before following symlinks.
Wrapped image directories need a matching prefix on another selected
source. For anonymous bins, verify the run and stage images under `spatial/`.

## Import metadata

```python
record = sdata.attrs["spatialdata_io"]
dataset = record["dataset"]
source = dataset["source"]
registration = dataset["registration"]
print(
    registration["transform_source"],
    registration["frame"],
    registration["units"],
)
print(source["microns_per_pixel"])
```

`dataset["library_id"]` identifies the library when declared.
`dataset["bin_geometry"]` gives the emitted representation for bins.
Reduced deposits and source points also record `dataset["bin_counts"]`.

| `registration["transform_source"]` | Evidence |
| --- | --- |
| `feature_slice` | Declared microscope transform checked against the native 2 µm positions. |
| `positions` | Microscope transform fitted from native 2 µm positions. |
| `coarse_positions` | Fit from the finest selected grid in a reduced deposit. |
| `unregistered` | Stored full-resolution pixel positions without a fit or reference grid. |

For calibrated reads, `reference_bin_size_um` identifies the reference.
`image_affine_max_residual_um` and `image_affine_rms_residual_um` measure
affine error over that grid in µm. Only CytAssist records
`record["elements"]["cytassist_image"]["interpolation"]` (`"bilinear"`).

:::{dropdown} Software versions and HDF5 fields

Selected matrices and the feature slice must agree on any declared
software version and library ID, including raw counts used for nuclei.
Declarations can be absent. Text attributes require nonempty UTF-8.
The dataset format version remains unset.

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

Fixed-width HDF5 text loses trailing NUL padding. Embedded NULs fail.
Extra text tags may be empty. Extra datasets named `gene_ids`, `probe_ids`,
`feature_types` or, for probes, `probe_name` fail. Other invalid names and
conflicts gain unique spellings with a warning.
:::

:::{dropdown} Position and registration checks

Each site in the zero-origin rectangle must occur once, including
off-tissue sites. Use canonical barcodes such as `s_002um_00000_00000-1`
matching size, row and column. Each matrix barcode must have a unique
site. Observed bounds alone cannot reveal an omitted outer row.

All selected positions must agree with the common registration to within
1e-9 pixels, including rows absent from filtered counts.
For bin factor `k = size_um / 2`, Space Ranger
writes the source pixel position as `H(k * col, k * row) + offset`, where
`offset = (H(k - 1, k - 1) - H(0, 0)) / 2` and `H` is the 2 µm homography.
The offset also applies to partial edge bins. This is the producer's image-space
convention, which differs from projecting each nominal centre when registration
is projective.
See the [Space Ranger bin-position implementation](https://github.com/10XGenomics/spaceranger/blob/0bc95c49e1c4db6247a97ed57998f7fe3719e2fa/lib/rust/spatial/src/stages/bin_count_matrix.rs#L99-L124).

[Space Ranger scales the bin size and diameter by the same factor](https://github.com/10XGenomics/spaceranger/blob/0bc95c49e1c4db6247a97ed57998f7fe3719e2fa/lib/rust/spatial/src/stages/bin_count_matrix.rs#L308-L319).
The reader checks that `microns_per_pixel` agrees across selected grids
to a relative tolerance of `1e-12`. Selected grids include
the 2 µm reference when used only for calibration. Reduced grids require
a common possible native extent. A projective horizon in the slide footprint,
including the outer half-pitch, invalidates a fit.
:::

## Save cell and nucleus counts with polygons

To write both raw cell and derived nucleus tables with polygons, keep
segmentation outputs, the raw cell matrix, raw 2 µm feature counts and
barcode mappings. Choose one method and a new destination.

```python
from spatialdata_io import visium_hd

segmented = visium_hd(
    "outs",
    elements=("cell_table", "nucleus_table"),
    cell_counts="raw",
)
segmented.write("segmentation.zarr")
```

```bash
python -m spatialdata_io visium-hd --input "outs" --output "segmentation.zarr" \
    --elements cell_table --elements nucleus_table --cell-counts raw
```

## References

- [10x Genomics, Space Ranger spatial outputs](https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs)
- [10x Genomics, Space Ranger feature-barcode matrices](https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/space-ranger-feature-barcode-matrices)
- [10x Genomics, Space Ranger segmented outputs](https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/segmented-outputs)
