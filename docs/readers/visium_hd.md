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
for examples with and without segmentation.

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

**Keep the native 2 µm positions and scale factors for images and
segmentation.** The 2 µm matrix is optional for calibration. Requesting
2 µm counts requires the matrix. Keep the feature slice for CytAssist
or any read without counts.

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

Calibration requires more than four sites spanning at least two rows
and two columns. With fewer sites, `"auto"` warns and returns pixel points.
Choose `"labels"` or `"squares"` to require calibration. Conflicting grid
positions always raise an error.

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

Registration uses the feature slice and native positions. If the slice
or its microscope transforms are missing, the native positions alone
determine the mapping. The inverse mapping places segmentation outlines
and centroids in slide coordinates.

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

Each raw barcode needs one mapping. The raw and cell matrices must list
the same features in the same order. Aggregation fails if exact sums
cannot be guaranteed.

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

For the original image, use TIFF, BigTIFF, PNG or JPEG. See
[Visium image and channel options](visium.md#images-and-channels) for
TIFF series, axes and channel names.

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

Use files from one run. The Space Ranger releases below illustrate the
two layouts. Other releases can work with the same files and fields.

**Binned outputs** are available in Space Ranger 3.0 and 3.1.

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

**Segmentation** is also available in Space Ranger 4.0 and 4.1.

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

Custom even sizes such as `square_006um/` use the same layout.
Downloads may prefix `feature_slice.h5`, `hd_feature_slice.h5` and
`barcode_mappings.parquet` with a dataset name. Keep one copy of each
required file. See [staging and symlinks](../user-guide/spatialdata/paths.md).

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

Keep all bin sizes together under `binned_outputs/`, under one
`<prefix>_binned_outputs/binned_outputs/` directory, or directly in the
input directory. Use only one of these layouts.

Place images in `spatial/` or `<prefix>_spatial/spatial/`. Missing images
come from the native 2 µm directory when available. Use the same sample
prefix across downloads. If your bins have no prefix, verify that the
images come from the same run and place them in `spatial/`.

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

When declared, `source["count_matrix"]["format_versions"]` lists the
distinct file versions of the selected matrices. The feature slice has
its own `source["feature_slice"]["format_version"]`.
Unfamiliar HDF5 matrix versions trigger a warning if the layout is readable.

Check `registration["units"]` before measuring distances. For calibrated
bins, `reference_bin_size_um` identifies the grid used for registration.

| `registration["transform_source"]` | How the bins were positioned |
| --- | --- |
| `feature_slice` | Space Ranger transform verified against the native 2 µm positions |
| `positions` | Fit from native 2 µm positions |
| `coarse_positions` | Fit from the finest selected grid in a reduced deposit |
| `unregistered` | Full-resolution pixels without calibration |

For image overlays, compare `registration["image_affine_max_residual_um"]`
and `registration["image_affine_rms_residual_um"]` with the distances you
plan to measure. These give the largest and root mean square errors of
the affine approximation across the reference grid, in µm.

:::{dropdown} If the grids or run details disagree

Use files from a single Space Ranger run. Check `dataset["library_id"]`
and `source["spaceranger_version"]` when available. The matrices and feature
slice must agree wherever they declare these values.

Keep the complete position grid at each resolution, including off-tissue
sites. Each barcode identifies a bin size, row and column, for example
`s_002um_00000_00000-1`. All selected grids must share a pixel size and
registration. With projective registration, the exported pixel positions
of larger bins can differ from the projected centres of their physical
squares. Use [source points](#source-points) for the exported positions.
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
