# Visium

{func}`spatialdata_io.visium` reads one classic Visium library processed with
10x Genomics Space Ranger. For binned and segmented data, see
[Visium HD](visium_hd.md).

## Input

Pass the Space Ranger `outs/` directory. For the default read, keep the
filtered count matrix beside `spatial/`, with the [positions file](#supported-layouts)
and `scalefactors_json.json` inside `spatial/`. The reader includes available
tissue previews. If your data came in separate downloads, extract the spatial
archive first.

Replace `slide` with your [library identifier](#library-identity).

## Quick conversion

Choose one method and a new output directory. Keep the input available
until writing finishes. You can then move the input and reopen the store
to work with the saved images, circles and table.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import visium

sdata = visium("outs", dataset_id="slide")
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
[Reopen the store](../user-guide/spatialdata/saving.md) or check the
{option}`command options <python -m spatialdata_io visium --input>`.

### Inspect the result in Python

Look up the first matrix barcode in the returned circles.

```python
table = sdata.tables["table"]
first_spot = sdata.shapes["spot_circles"].loc[table.obs["spot_id"].iloc[0]]
```

The circle centre uses **full-resolution pixels** even if you have only a
preview. See [calibration](#coordinates-and-transformations) before measuring
physical distances. To load images alone or supply a raw matrix,
[select the relevant products](#selecting-elements).

## Output

Element keys are the same for every library. Use `dataset_id` to identify
the slide in metadata and coordinate systems.

| Element | Type | Content |
| --- | --- | --- |
| `tables["table"]` | AnnData | Sparse counts linked to `spot_circles` by barcode |
| `shapes["spot_circles"]` | GeoDataFrame | One circle per matrix row, indexed by `spot_id`, with radius `spot_diameter_fullres / 2` in full-resolution pixels |
| `images["fullres_image"]` | Image | Original tissue image, optionally with a generated pyramid |
| `images["hires_image"]`, `images["lowres_image"]` | Images | Single-scale Space Ranger PNG previews |

### AnnData tables

| AnnData field | Contents |
| --- | --- |
| `X`, `obs_names` | Finite CSR counts, with one row per matrix barcode in source order. Raw counts can include spots outside tissue. |
| `var_names`, `var["gene_ids"]`, `var["feature_types"]`, `var["genome"]` | Feature names, gene IDs, and available source annotations. All feature types are retained in matrix order. Single-genome HDF5 supplies gene IDs and names. Probe matrices retain both `probe_ids` and `gene_ids`. Duplicate names are made unique unless `make_var_names_unique=False`. |
| `obs["filtered_barcodes"]` | Optional HDF5 barcode flags, preserved in source order. |
| `obs["in_tissue"]` | uint8 tissue flag for each spot. |
| `obs["array_row"]`, `obs["array_col"]` | uint64 coordinates on the capture array. |
| `obs["spot_id"]`, `obs["region"]` | Barcode matching the circle index and categorical target name `spot_circles`. |
| `obsm["spatial_pixels"]`, `obsm["spatial"]` | Float64 XY spot centres in full-resolution pixels and, when calibrated, micrometres. The position declaration is in `uns["spatialdata_io_positions"]`. |
| `uns["spatial"][dataset_id]` | `scalefactors` and library `metadata`, including HDF5 chemistry and software version when present. |

Additional HDF5 feature tags are retained in `var`. The reader reserves
`gene_ids`, `probe_ids` and `feature_types` for the matrix fields. An extra
dataset with one of those exact names raises `ReaderFormatError`. Other
unusable names get a warning and a unique spelling. For example, `probe ids`
becomes `probe_ids_1` even on a gene matrix with no probe identifiers.

The HDF5 reader removes trailing NUL padding from fixed-width strings.
Embedded NUL characters in barcodes, feature names, IDs, types or extra
text tags raise an error because H5AD cannot store them. Extra text tags
can contain empty strings.

Integer counts retain their source precision through conversion. Duplicate
HDF5 entries for one barcode and feature fail. Matrix Market inputs require
an integer coordinate matrix. Repeated records add exactly. [Completed-count dtype policy](../user-guide/spatialdata/tables.md#raw-count-precision)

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

Both layouts accept the same matrix and image choices. A `tissue_positions_list.csv` with a header is also accepted, and `tissue_positions.csv` wins when both exist.

10x sample downloads can name the matrix after the dataset and ship `spatial/` as a separate archive.

```text
V1_Adult_Mouse_Brain/
├── V1_Adult_Mouse_Brain_filtered_feature_bc_matrix.h5   # or ..._filtered_feature_bc_matrix/
└── spatial/                                            # extracted V1_Adult_Mouse_Brain_spatial.tar.gz
```

Automatic discovery looks for filtered counts at the dataset root and
registration files in `spatial/`.

- The standard HDF5 matrix wins over the standard MEX directory, followed
  by a single prefixed source. A prefixed HDF5 matrix beside a prefixed MEX
  directory is ambiguous when neither standard source exists. An invalid
  selected source raises an error even if a lower-priority source is usable.
- A MEX directory must hold exactly one complete triplet of `matrix.mtx`,
  `barcodes.tsv` and `features.tsv` with the same optional filename prefix.
  Each member can be plain or gzip-compressed. For example, `matrix.mtx`,
  `barcodes.tsv.gz` and `features.tsv.gz` can be read together. Providing
  both spellings of a selected member raises an ambiguity error.
- Visium reads feature IDs, names and types from the selected `features.tsv`
  or `features.tsv.gz`. It ignores extra `genes.tsv` and `genes.tsv.gz` files,
  including those with the same prefix. A legacy gene table alone cannot
  supply the required feature types.
- Other files in `spatial/` (QC images, CytAssist images, enrichment tables) are ignored.
- Pass `counts_source` to select an HDF5 file (`.h5` or `.hdf5`) or MEX directory.
  For example, `counts_source="raw_feature_bc_matrix.h5"` retains spots outside tissue.
- Pass the original image used by Space Ranger as `fullres_image_file`.
  Both overrides resolve relative to the dataset root. Absolute paths can
  point elsewhere. In strict mode, members of a relative MEX directory
  must resolve inside the dataset. For an absolute MEX path, they must
  resolve inside that directory. Use [relaxed paths](../user-guide/spatialdata/paths.md)
  for trusted external links, including a linked parent such as `staged/`
  in `counts_source="staged/mex"`.

## Selecting elements

- Omit `elements` to require spots and include available previews and any
  supplied original.
- Pass `elements="all"` to discover spots and previews independently. A
  supplied original alone is sufficient even without `spatial/`. Every
  discovered product still requires its inputs. For example, a count matrix
  without positions raises an error even if both previews are present.
- Pass a sequence to require exactly the named products. Supply each name
  once. Missing requested products raise an error. Unselected files are skipped.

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

For example, `elements=("hires_image",)` works without a matrix or positions.
Use `counts_source` and `make_var_names_unique=False` only with `spots`.
With `elements="all"`, an explicit count source must exist. Setting
`make_var_names_unique=False` raises an error if discovery finds only images.
If you supply `fullres_image_file` with an explicit selection, include
`fullres_image`.

### Library identity

Spot reads use `dataset_id`, then the single HDF5 `library_ids` entry,
then the sample prefix on the selected matrix. If none is available, pass
`dataset_id` explicitly. Use letters, digits, underscores, dots or hyphens.
The names `.`, `..`, `_` and names starting with `__` are invalid.
Derived names are repaired with a warning. For example, `V1 Mouse:Brain`
becomes `V1_Mouse_Brain`. Image-only reads use local frames by default
and never open counts to infer a name.

### Import metadata

The [import record](../user-guide/spatialdata/saving.md#inspect-import-metadata)
stores the resolved library name in
`sdata.attrs["spatialdata_io"]["dataset"]["dataset_id"]`.
If a caller override or name repair changes the HDF5 library ID,
`dataset["library_id"]` preserves the original text. The reader ignores
HDF5 IDs that are rooted paths or URLs when resolving and publishing the
name. The table and coordinate frames use the resolved `dataset_id`.
An image-only read without an explicit name omits `dataset`.

When the selected HDF5 matrix declares versions, `dataset["source"]` keeps
the producer release and the file format separate.

- `spaceranger_version` is the full suffix of a `spaceranger-` software label,
  including prerelease and build identifiers. An empty or whitespace-only
  suffix leaves the version unset. The table's spatial library metadata
  retains the literal label, including labels from other producers.
- `count_matrix["format_version"]` is the positive integer HDF5 `version`.
  It describes the matrix encoding only.

MEX and image-only reads omit `source`. Neither the count matrix nor the
position filename establishes a dataset format version.

## Coordinates and transformations

| Coordinate system | Unit | Elements by identity | Other elements |
| --- | --- | --- | --- |
| `<dataset_id>_pixels` | full-resolution pixel | circles, full-resolution image | PNGs by `Scale(1 / tissue_*_scalef)` |
| `<dataset_id>_hires_pixels` | hires pixel | hires image | circles by `Scale(tissue_hires_scalef)` |
| `<dataset_id>_lowres_pixels` | lowres pixel | lowres image | circles by `Scale(tissue_lowres_scalef)` |
| `global` with calibration | micrometre | | Circles and full-resolution image by the OME pixel size, PNGs by that size divided by their Space Ranger scale factors |

Circles carry all three pixel transforms even when both previews are omitted. For an image-only read without a `dataset_id`, omit the prefix and its separator from the frame names.

The PNGs are scaled copies of the full-resolution image with aligned corners, so a pure scale relates the frames.

```{important}
If you supply a full-resolution image, use the original Space Ranger image and
select the TIFF series with the same level-zero grid and orientation.
```

The reader checks the width and height of each preview against the original
using the declared scale, regardless of image format or calibration. When only
the previews are available, it compares their dimensions using the ratio of
their scales. Each preview can differ by one pixel per axis through rounding or
padding. When comparing two previews this yields a tolerance of
`1 + lowres_scale / hires_scale` lowres pixels. Even a single preview without
an independent reference must have a finite extent in full-resolution pixels.
The transforms always use the declared factors.

The reader adds `global` when `PhysicalSizeX` and `PhysicalSizeY` describe the
selected spatial axes and agree within a relative tolerance of `1e-12` in
micrometres. An override that reinterprets only a nonspatial axis preserves
this calibration. Calibrated image extents and spot centres must be finite.
The transforms and the table's micrometre positions persist when written
and reopened as SpatialData Zarr.

Ordinary Space Ranger outputs use the pixel frames. For an OME original,
the reader warns and keeps pixel coordinates if spacing is missing or
unequal, or if you reassign either spatial axis. A malformed length or unit
on a retained XY grid raises an error even if the other length is missing.

Anisotropic spacing would turn the pixel circles into ellipses. Space
Ranger's estimated display diameter supplies the circle radii and OME
supplies physical calibration. You can attach a known isotropic calibration
to a pixel-frame dataset with `spatialdata.transformations.set_transformation`
as shown below. The example uses `slide_pixels` because the quick conversion
sets `dataset_id="slide"`. This changes the in-memory image and shape transforms.
The table coordinates and the previously written store remain unchanged.

```python
from spatialdata.transformations import Scale, get_transformation, set_transformation

microns_per_pixel = 0.7  # your calibration
for element in [*sdata.images.values(), *sdata.shapes.values()]:
    to_pixels = get_transformation(element, to_coordinate_system="slide_pixels")
    set_transformation(
        element,
        to_pixels.compose_with(Scale([microns_per_pixel, microns_per_pixel], axes=("x", "y"))),
        to_coordinate_system="global",
    )
```

## Format-specific behavior

### Which spots are returned

The matrix determines the population and order. The reader checks that every
barcode from a known filtered source has `in_tissue=1`. It recognizes
`filtered_feature_bc_matrix` as a directory or HDF5 stem, optionally preceded
by a sample name and underscore. Raw and custom names carry no such check.
The reader never removes rows based on the flag.

A mismatch can indicate that counts and positions came from different slides.
Matching barcodes alone cannot establish that the artifacts belong together.
For a Matrix Market export, check the member named in the
[exception notes](../reference/api.md#format-errors). Feature IDs come from
the feature file and spot IDs come from the barcode file.

### Spot positions and scale factors

The position file covers all capture spots, including those outside tissue.

```text
barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres
ACGCCTGACACGCGCT-1,0,0,0,1234.5,2345.6
```

| Field | Meaning | Rule |
| --- | --- | --- |
| `barcode` | spot barcode | nonempty, unique, no NUL. Quoted values may contain commas and newlines |
| `in_tissue` | `1` under tissue, `0` otherwise | uint8, restricted to `0` or `1` |
| `array_row`, `array_col` | spot row and column on the capture array | uint64, including zero through `2**64 - 1` |
| `pxl_row_in_fullres`, `pxl_col_in_fullres` | spot centre `y` and `x` in full-resolution pixels | finite float64, including fractional and negative values |

With a header, columns may appear in any order. Additional fields are
ignored, but empty or repeated names fail. Headerless records have exactly
the six fields above, in order. Every count barcode needs one position.
Every `(array_row, array_col)` pair must be unique across the full file,
including spots omitted from the matrix.

- Barcodes retain leading zeros, whitespace, `NA` and `NULL`. Empty or
  NUL-containing barcodes fail. A six-field first row with a header name
  only in its first field treats that value as a barcode.
- Numeric fields must be present. Surrounding spaces and tabs are accepted.
  Unsigned integers accept hexadecimal, but reject signs, decimals, exponents,
  digit separators and overflow. `in_tissue` must be 0 or 1.
- Positions round to float64, preserving negative zero. For example,
  `9007199254740993` rounds to `9007199254740992` and `1e-400` to zero.
  Nonfinite values fail.
- Quoted extra header fields can contain newlines. The first record needs
  strict CSV quoting and must fit Python's CSV field size limit. Later rows
  must match its width. Check quoting carefully because some malformed
  quotes in later rows can change values without an error.

Spots can lie outside the microscope image and have negative coordinates
when the microscope covers less of the capture area than the CytAssist image.
The reader preserves those centres. [10x Genomics spatial outputs](https://www.10xgenomics.com/support/software/space-ranger/3.1/analysis/spatial-outputs)

`spatial/scalefactors_json.json` must be strict UTF-8 JSON of at most 64 KiB.
It requires positive numeric `tissue_hires_scalef`, `tissue_lowres_scalef` and
`spot_diameter_fullres`. The inverse scales, radius and transformed extents
must be representable. The table retains the complete flat mapping, including
`fiducial_diameter_fullres` when supplied. Extra values can be strings,
booleans, signed 64-bit integers or finite floats. Arrays, nested objects,
nulls and NUL characters are rejected. Keys must be nonempty and cannot
contain `/` or equal `.` or `..`.

### Images and channels

Every image is two-dimensional `c, y, x` with the source dtype and channel order.

The full-resolution image may be a TIFF, OME-TIFF, BigTIFF (`.tif`, `.tiff`, `.btf`), PNG or JPEG (`.jpg`, `.jpeg`). The suffix is checked before any file is read.

- A TIFF must have one series or an explicit `tiff_series`. The reader uses level zero.
- Its axes come from the file. `data_axes` overrides them with one case-insensitive string of distinct letters including `X` and `Y`, for example `"CYX"` for a multi-page stack without axis metadata. `S` (samples) counts as a channel axis.
- Interleaved samples become channels, named singleton dimensions are dropped and any other extra axis raises a `ReaderFormatError` for axes the file declares, a `ValueError` naming the image for `data_axes` that do not fit the file.
- `data_axes`, `tiff_series` and explicit pyramid factors require a suitable `fullres_image_file`.

Channel names follow the colour model the file declares, never the channel count or dtype.

| Source | Channels |
| --- | --- |
| TIFF `PhotometricInterpretation` RGB or JPEG-compressed YCbCr, PNG colour types 2, 3 and 6, or three-component JPEG | `r, g, b`, or `r, g, b, a` with declared alpha |
| OME-TIFF whose channel axis is the OME channel axis, or with a single channel | OME channel names when all are nonempty and unique, else OME IDs. Use `<name or ID>:sample:<k>` for an OME channel with several non-RGB samples |
| anything else, including a `data_axes` reinterpretation of another axis | positions `0, 1, ...` |

A four-channel fluorescence image (for example DAPI, CD3, CD8, PanCK) therefore keeps its OME names or positions and is never labelled `r, g, b, a`. The Space Ranger PNGs are named by their colour type, `r, g, b` for RGB.

## Performance and memory

Positions and sparse counts load into memory. Images load on demand, so keep the input files available until
computation finishes. TIFF crops read the intersecting storage tiles or
strips. PNG and JPEG decode a whole frame. `chunks` applies to all images
in C, Y, X order. `scale_factors` controls only the original pyramid.
Use `"auto"` for chunk-based levels or `()` for a single scale.
[Raster options](../user-guide/spatialdata/rasters.md)

## CLI examples

Use this command when `spatial/tissue_hires_image.png` is available. It
writes `table`, `spot_circles` and `hires_image` to a new store, matching
the explicit Python selection.

```bash
python -m spatialdata_io visium --input "outs" --output "slide.zarr" \
    --elements spots --elements hires_image --dataset-id slide
```

## References

- [10x Genomics, Space Ranger spatial outputs](https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs)
- [10x Genomics, Space Ranger feature-barcode matrices](https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/space-ranger-feature-barcode-matrices)
- [10x Genomics, HDF5 matrix writer](https://github.com/10XGenomics/spaceranger/blob/0bc95c49e1c4db6247a97ed57998f7fe3719e2fa/lib/python/cellranger/matrix.py#L506-L518)
