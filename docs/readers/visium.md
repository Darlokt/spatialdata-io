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

The matrix determines spot membership and order. The reader checks that
every spot in a known filtered matrix has `in_tissue=1`. Raw and custom
matrices can include spots outside tissue. The flag never removes rows.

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

The default requires `spots` and includes available previews and any supplied
original. Use `elements="all"` to discover each product independently. A matrix
still requires positions even if you have both previews. An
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

Spot reads use `dataset_id`, then a single HDF5 `library_ids` entry, then
the matrix filename prefix. If none applies, supply `dataset_id`.
Use letters, digits, underscores, dots or hyphens. Avoid `.`, `..`, `_` and
names beginning with `__`. The reader repairs derived names with a warning.
Image-only reads use local frames unless you supply a name.

## Coordinates and transformations

Use the original Space Ranger image with the same level-zero grid and
orientation. A matching OME-TIFF with equal XY spacing adds `global` in µm.
Ordinary Space Ranger outputs use only pixel frames.

| Coordinate system | Unit | Elements by identity | Other elements |
| --- | --- | --- | --- |
| `<dataset_id>_pixels` | full-resolution pixel | circles, full-resolution image | PNGs by `Scale(1 / tissue_*_scalef)` |
| `<dataset_id>_hires_pixels` | hires pixel | hires image | circles by `Scale(tissue_hires_scalef)` |
| `<dataset_id>_lowres_pixels` | lowres pixel | lowres image | circles by `Scale(tissue_lowres_scalef)` |
| `global` with calibration | micrometre | | Circles and full-resolution image by the OME pixel size, PNGs by that size divided by their Space Ranger scale factors |

Circles carry all three pixel transforms even when both previews are omitted. For an image-only read without a `dataset_id`, omit the prefix and its separator from the frame names.

Missing or unequal OME spacing, or reassigning a spatial axis, leaves the
result in pixels with a warning. A malformed length or unit on a retained
XY grid raises an error. Anisotropic spacing would stretch circles into ellipses.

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

Space Ranger 2.0 and later use named fields in `tissue_positions.csv`.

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

The reader prefers standard filtered HDF5, then standard MEX, then a
single prefixed source. Resolve ambiguity with `counts_source` pointing
to an HDF5 file (`.h5` or `.hdf5`) or MEX directory. An invalid preferred
source fails. QC images, CytAssist images and enrichment tables are ignored.

### Import metadata

The [import record](../user-guide/spatialdata/saving.md#inspect-import-metadata)
stores the resolved `dataset_id` under `dataset`. A changed HDF5 library
name survives as `library_id` unless it was a rooted path or URL.
An unnamed image-only read omits `dataset`.

For HDF5, `dataset["source"]` can include `spaceranger_version` (the nonblank
suffix after `spaceranger-`) and `count_matrix["format_version"]` (the file's
positive integer version). Neither identifies the dataset format.
MEX and image-only reads omit `source`.

## Spot positions and image inputs

### Spot positions and scale factors

The position file covers all capture spots, including those outside tissue.

```text
barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres
ACGCCTGACACGCGCT-1,0,0,0,1234.5,2345.6
```

Headerless rows require these six fields in order. Named fields can be
reordered with extras. Use unique, nonempty names, barcodes and grid
positions. Every matrix barcode needs a position. A mismatch can indicate
different slides. Matching barcodes alone cannot verify the pairing.

Spots can lie outside the microscope image and have negative coordinates
when the microscope covers less of the capture area than the CytAssist image.
The reader preserves those centres. [10x Genomics spatial outputs](https://www.10xgenomics.com/support/software/space-ranger/3.1/analysis/spatial-outputs)

:::{dropdown} Position CSV and scale-factor requirements

- Barcodes preserve leading zeros, spaces, `NA` and `NULL`. NUL is invalid.
  A lone header name in field one of six counts as a barcode.
- Require `in_tissue` of 0 or 1 and uint64 array indices. Integers allow
  hexadecimal, excluding signs, decimals, exponents, separators and overflow.
  Numeric fields allow surrounding spaces and tabs but cannot be empty.
- Pixel row (Y) and column (X) must be finite float64. Fractions and negative
  zero survive. `9007199254740993` rounds to `9007199254740992` and `1e-400` to zero.
- Quoted fields can contain commas or newlines. The first record needs strict
  quoting within Python's CSV field limit. Later rows must match its width.
  Malformed quotes can silently change values.
- `scalefactors_json.json` requires positive `tissue_hires_scalef`,
  `tissue_lowres_scalef` and `spot_diameter_fullres`. Use flat UTF-8 JSON
  up to 64 KiB with string, boolean, signed 64-bit integer or finite float
  values. Avoid NUL and empty keys, `/` in keys, and keys `.` or `..`.
  Inverse scales, radii and transformed extents must be representable.
:::

:::{dropdown} Matrix naming and validation

The tissue check uses the directory name or HDF5 stem
`filtered_feature_bc_matrix`, optionally prefixed by `<sample>_`.
MEX requires one `matrix.mtx`, `barcodes.tsv` and `features.tsv` triplet
with a common optional prefix. Each member can be plain or gzipped.
`genes.tsv` cannot replace `features.tsv`. Strict mode confines members
to the dataset for relative overrides or to the chosen directory for absolute ones.

MEX requires an integer coordinate matrix and sums repeated entries. Duplicate
HDF5 barcode-feature pairs fail. Additional HDF5 tags appear in `var`.
Extra datasets named `gene_ids`, `probe_ids` or `feature_types` fail.
Other conflicting or invalid names gain unique spellings with a warning.
Trailing fixed-width NUL padding is stripped. Embedded NULs fail.
Extra text tags can be empty.
:::

### Images and channels

Use TIFF, OME-TIFF, BigTIFF (`.tif`, `.tiff`, `.btf`), PNG or JPEG
(`.jpg`, `.jpeg`) for the original. For multiple TIFF series, select
`tiff_series`. Use `data_axes="CYX"` to identify a channel stack when needed.
These options apply to TIFF only.

Images keep source dtype and channel order in `c, y, x`. Colour samples
use colour names. Scientific channels use OME names, IDs or positions.
A four-channel fluorescence TIFF can therefore retain its four marker names.

:::{dropdown} Preview checks and channel naming

The preview dimensions must match the declared scales within one pixel
per axis for rounding or padding. Without an original, the tolerance is
`1 + lowres_scale / hires_scale` lowres pixels. Even a single preview
requires finite full-resolution extents. OME XY spacing must agree to a
relative tolerance of `1e-12` in µm.

TIFF axes use distinct letters including X and Y, case-insensitive.
S or C denotes channels. Extra axes must be singletons.

| Source | Channels |
| --- | --- |
| TIFF `PhotometricInterpretation` RGB or JPEG-compressed YCbCr, PNG colour types 2, 3 and 6, or three-component JPEG | `r, g, b`, or `r, g, b, a` with declared alpha |
| OME-TIFF whose channel axis is the OME channel axis, or with a single channel | OME channel names when all are nonempty and unique, else OME IDs. Use `<name or ID>:sample:<k>` for an OME channel with several non-RGB samples |
| anything else, including a `data_axes` reinterpretation of another axis | positions `0, 1, ...` |
:::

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
