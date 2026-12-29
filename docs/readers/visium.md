# Visium

{func}`spatialdata_io.visium` reads one classic Visium library processed with
10x Genomics Space Ranger. For binned and segmented data, see
[Visium HD](visium_hd.md).

## Input

Pass the Space Ranger `outs/` directory. Keep the filtered count matrix beside
`spatial/`, with the [positions file](#supported-layouts) and `scalefactors_json.json`
inside `spatial/`. Extract a separately downloaded spatial archive first.

Replace `slide` with your [library identifier](#library-identity).

## Quick conversion

Choose one method and a new output directory. Keep the input available
until writing finishes.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import visium

sdata = visium(
    "outs",
    dataset_id="slide",
)
sdata.write("sample.zarr")
```
:::
:::{tab-item} Command line
:sync: cli

```bash
python -m spatialdata_io visium -i outs -o sample.zarr \
    --dataset-id slide
```
:::
::::

This writes `table`, `spot_circles` and available tissue previews.
[Reopen the store](../user-guide/spatialdata/saving.md#reopen-the-store) or check the
{option}`command options <python -m spatialdata_io visium --input>`.

### Inspect the result in Python

Use `sdata` from the Python tab or set `sdata = stored` after reopening.
Look up the first matrix barcode and its circle centre in full-resolution pixels.

```python
table = sdata.tables["table"]
first_spot = sdata.shapes["spot_circles"].loc[table.obs["spot_id"].iloc[0]]
print(table.obs_names[0], first_spot.geometry.x, first_spot.geometry.y)
```

Spots follow matrix order. Every spot in a `filtered_feature_bc_matrix`
must have `in_tissue=1`. Raw and custom matrices can include off-tissue
spots. Use `table.obs["in_tissue"]` to identify them.

Even with only a preview, the printed XY coordinates use **full-resolution
pixels**. Check [calibration](#coordinates-and-transformations) before measuring
physical distances.

## Output

| Element | Contents |
| --- | --- |
| `tables["table"]` | AnnData counts linked to `spot_circles` by barcode |
| `shapes["spot_circles"]` | One circle per matrix row, indexed by `spot_id`, with radius `spot_diameter_fullres / 2` in full-resolution pixels |
| `images["fullres_image"]` | Caller-supplied original with optional pyramid |
| `images["hires_image"]`, `images["lowres_image"]` | Single-scale Space Ranger PNG previews |

### AnnData tables

| Field | Contents |
| --- | --- |
| `X`, `obs_names` | [Sparse CSR counts](../user-guide/spatialdata/tables.md#raw-count-precision) and matrix barcodes in source order |
| `var_names` | Feature names in matrix order, all types retained. Repeats gain suffixes unless `make_var_names_unique=False`. |
| `var` | `gene_ids` and available annotations including `feature_types`, `genome` and `probe_ids` for probes |
| `obs` | Barcode `spot_id`, categorical `region` (`spot_circles`), uint8 `in_tissue`, uint64 `array_row` and `array_col`, optional HDF5 `filtered_barcodes` |
| `obsm["spatial_pixels"]` | Float64 XY centres in full-resolution pixels |
| `obsm["spatial"]` | Float64 XY in µm when calibrated. See `uns["spatialdata_io_positions"]` for the frame of each array. |
| `uns["spatial"][dataset_id]` | `scalefactors` and library `metadata`, including HDF5 chemistry and software version when present |

## Selecting elements

By default you get spots, available previews and any original image you
supply. Use `elements="all"` to read whatever is available, even if you
only have images. A matrix still requires spot positions. An
[explicit selection](../user-guide/spatialdata/selection.md) replaces the defaults.

| Product | Required inputs | Returned keys |
| --- | --- | --- |
| `spots` | Count matrix, positions, scale factors and a resolvable library ID | `table` and `spot_circles` |
| `fullres_image` | `fullres_image_file` alone | `fullres_image` |
| `hires_image` | `spatial/tissue_hires_image.png` and scale factors | `hires_image` |
| `lowres_image` | `spatial/tissue_lowres_image.png` and scale factors | `lowres_image` |

```python
from spatialdata_io import visium

selected = visium("outs", elements=("spots", "hires_image"), dataset_id="slide")
spots = selected.shapes["spot_circles"]
```

For a preview alone, use `elements=("hires_image",)`. For raw spots, set
`counts_source="raw_feature_bc_matrix.h5"`. Both `counts_source` and
`make_var_names_unique=False` require spots. With an explicit selection,
include `"fullres_image"` whenever you supply `fullres_image_file`.

Both file overrides resolve from the input directory. Absolute paths can
point elsewhere. See [staged files and symlinks](../user-guide/spatialdata/paths.md).

### Library identity

Set `dataset_id` to name the library and its pixel coordinate systems.
If omitted, the name comes from a single HDF5 `library_ids` entry or
the matrix filename prefix. For an unprefixed MEX directory, supply
`dataset_id` yourself. Use letters, digits, underscores, dots or hyphens.
Avoid `.`, `..`, `_` and names beginning with `__`.

## Coordinates and transformations

Spot centres and radii use **full-resolution pixels**. To overlay a preview,
use its coordinate system or multiply full-resolution XY by the corresponding
Space Ranger scale factor.

| Coordinate system | How to convert full-resolution XY |
| --- | --- |
| `<dataset_id>_pixels` | Use the original coordinates. |
| `<dataset_id>_hires_pixels` | Multiply by `tissue_hires_scalef`. |
| `<dataset_id>_lowres_pixels` | Multiply by `tissue_lowres_scalef`. |
| `global` (when calibrated) | Multiply by the pixel size in µm. |

Circles have all three pixel transforms even without the previews.
Image-only reads without `dataset_id` use `pixels`, `hires_pixels` and
`lowres_pixels`.

For automatic calibration, supply the original OME-TIFF with the same
orientation and full-resolution grid used by Space Ranger. X and Y must
have equal physical spacing to preserve circular spots. Missing or unequal
spacing leaves the result in pixels.

### Apply a known calibration

Replace `0.7` with your measured isotropic pitch. The example uses
`slide_pixels` from the quick conversion. It updates the in-memory image
and shape transforms. Table coordinates and the saved store stay unchanged.

```python
from spatialdata.transformations import (
    Scale,
    get_transformation,
    set_transformation,
)

microns_per_pixel = 0.7  # your calibration
calibration = Scale([microns_per_pixel, microns_per_pixel], axes=("x", "y"))
for element in [*sdata.images.values(), *sdata.shapes.values()]:
    to_pixels = get_transformation(element, to_coordinate_system="slide_pixels")
    set_transformation(
        element,
        to_pixels.compose_with(calibration),
        to_coordinate_system="global",
    )
```

## Supported layouts

Use the position filename to identify your layout. The Space Ranger
versions below are examples. Other releases can use the same layouts.

Space Ranger 2.0 introduced named fields in `tissue_positions.csv`.

```text
outs/
├── filtered_feature_bc_matrix.h5       # preferred count source
├── filtered_feature_bc_matrix/         # MEX alternative
│   ├── matrix.mtx.gz                   # each member may be plain or gzipped
│   ├── barcodes.tsv.gz
│   └── features.tsv.gz
├── raw_feature_bc_matrix.h5            # read only with counts_source
└── spatial/
    ├── tissue_positions.csv            # headered
    ├── scalefactors_json.json
    ├── tissue_hires_image.png          # optional
    └── tissue_lowres_image.png         # optional
```

Space Ranger 1.x normally writes a headerless position file.

```text
outs/
├── filtered_feature_bc_matrix.h5
└── spatial/
    ├── tissue_positions_list.csv
    ├── scalefactors_json.json
    ├── tissue_hires_image.png
    └── tissue_lowres_image.png
```

Both layouts accept the same matrix and image choices. A header is optional
in `tissue_positions_list.csv`. If both files exist, `tissue_positions.csv` wins.

10x sample downloads can name the matrix after the dataset and ship `spatial/` as a separate archive.

```text
V1_Adult_Mouse_Brain/
├── V1_Adult_Mouse_Brain_filtered_feature_bc_matrix.h5   # or ..._filtered_feature_bc_matrix/
└── spatial/                                            # extracted V1_Adult_Mouse_Brain_spatial.tar.gz
```

The default count source is the standard filtered HDF5 file, followed
by the standard MEX directory, then a single prefixed source. To choose
among several matrices, set `counts_source` to the HDF5 file or MEX
directory. QC images, CytAssist images and enrichment tables are skipped.

For Matrix Market (MEX), keep one set of `matrix.mtx`, `barcodes.tsv` and
`features.tsv` together. They can share a sample prefix and each can be
gzipped. Repeated counts for the same spot and feature are summed in MEX
and rejected in HDF5.

### Import metadata

The [import record](../user-guide/spatialdata/saving.md#inspect-import-metadata)
includes the resolved `dataset_id` and, when available from HDF5, the
Space Ranger version under `dataset["source"]["spaceranger_version"]`.
The matrix file's own version appears under
`dataset["source"]["count_matrix"]["format_version"]` when declared.
Unfamiliar HDF5 matrix versions trigger a warning if the layout is readable.

### Spot positions and scale factors

Check that the matrix, positions and images come from the same slide.
Barcodes can recur across slides. Each matrix barcode needs a unique
position, and the positions file also includes spots outside the tissue.

```text
barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres
ACGCCTGACACGCGCT-1,0,0,0,1234.5,2345.6
```

Headerless files use this order. With a header, columns may be reordered.
The example gives **X = 2345.6, Y = 1234.5**. [Negative coordinates](https://www.10xgenomics.com/support/software/space-ranger/3.1/analysis/spatial-outputs)
can be valid when the microscope image covers only part of the capture area.

`scalefactors_json.json` must give positive values for `tissue_hires_scalef`,
`tissue_lowres_scalef` and `spot_diameter_fullres`. If a preview has the
wrong dimensions, check for cropping or resizing after Space Ranger ran.

### Images and channels

Use TIFF, OME-TIFF, BigTIFF (including BTF), PNG or JPEG for the original.
For a TIFF with multiple series, choose `tiff_series`. Use `data_axes="CYX"`
for a channel stack if the TIFF axes are ambiguous.

Images keep their original dtype and channel order in `c, y, x`. Colour
images use `r, g, b` and, when present, `a`. Fluorescence channels use OME
names, IDs or numbered positions.

## Performance and memory

Positions and sparse counts load into memory. Images load on demand, so keep the input files available until
computation finishes. TIFF crops read the intersecting storage tiles or
strips. PNG and JPEG decode a whole frame. `chunks` applies to all images
in C, Y, X order. `scale_factors` controls only the original pyramid.
Use `"auto"` for chunk-based levels or `()` for a single scale.
[Raster options](../user-guide/spatialdata/rasters.md)

## Include the high-resolution image on the command line

Use this command when `spatial/tissue_hires_image.png` is available. It
writes `table`, `spot_circles` and `hires_image` to a new store, matching
the [explicit Python selection](#selecting-elements).

```bash
python -m spatialdata_io visium --input "outs" --output "slide.zarr" \
    --elements spots --elements hires_image --dataset-id slide
```

## References

- [10x Genomics, Space Ranger spatial outputs](https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs)
- [10x Genomics, Space Ranger feature-barcode matrices](https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/space-ranger-feature-barcode-matrices)
- [10x Genomics, HDF5 matrix writer](https://github.com/10XGenomics/spaceranger/blob/0bc95c49e1c4db6247a97ed57998f7fe3719e2fa/lib/python/cellranger/matrix.py#L506-L518)
