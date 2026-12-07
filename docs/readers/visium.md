# Visium

{func}`spatialdata_io.visium` reads one single-library classic Visium output of 10x Genomics Space Ranger (`spaceranger count`, 55 µm capture spots). It returns one sparse count table, one circle per spot and the tissue images in their pixel frames. An isotropically calibrated original OME-TIFF also registers them in micrometres. Visium HD output is read by {func}`spatialdata_io.visium_hd` ([Visium HD](visium_hd.md)).

## Input

Pass a classic Space Ranger `outs/` directory. It needs a count matrix
(HDF5 or Matrix Market), tissue positions and `scalefactors_json.json`.
Space Ranger PNGs are optional. Supply the original tissue image with
`fullres_image_file`. See [Supported layouts](#supported-layouts).

```python
from spatialdata_io import visium

sdata = visium("outs", dataset_id="slide")
table = sdata.tables["table"]
first_spot = sdata.shapes["slide"].loc[table.obs["spot_id"].iloc[0]]
```

## Output

| Element | Type | Content |
| --- | --- | --- |
| `shapes["<dataset_id>"]` | shapes | one circle per table row, indexed by barcode (`spot_id`), radius `spot_diameter_fullres / 2` |
| `images["<dataset_id>_full_image"]` | image | with `fullres_image_file`, lazy `c, y, x`, source dtype; a pyramid only with `scale_factors` |
| `images["<dataset_id>_hires_image"]`, `images["<dataset_id>_lowres_image"]` | image | the Space Ranger PNGs that are present, lazy, single-scale |
| `tables["table"]` | table | counts linked to the circles |

The circles retain the Space Ranger display size, which can differ from the nominal capture-spot size. [10x Genomics spatial outputs](https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/spatial-outputs)

### AnnData tables

| AnnData field | Contents |
| --- | --- |
| `X`, `obs_names` | Finite CSR counts, with one row per matrix barcode in source order. Raw counts can include spots outside tissue. |
| `var_names`, `var["gene_ids"]`, `var["feature_types"]`, `var["genome"]` | Feature names, gene IDs, and available source annotations. All feature types are retained in matrix order. Legacy HDF5 omits unavailable annotations. Duplicate names are made unique unless `make_var_names_unique=False`. |
| `obs["in_tissue"]` | uint8 tissue flag for each spot. |
| `obs["array_row"]`, `obs["array_col"]` | uint64 coordinates on the capture array. |
| `obs["spot_id"]`, `obs["region"]` | Barcode matching the circle index and categorical target name `dataset_id`. |
| `obsm["spatial_pixels"]`, `obsm["spatial"]` | Float64 XY spot centres in full-resolution pixels and, when calibrated, micrometres. The position declaration is in `uns["spatialdata_io_positions"]`. |
| `uns["spatial"][dataset_id]` | `scalefactors` and library `metadata`, including HDF5 chemistry and software version when present. |

Integer counts retain their source precision through conversion. Duplicate
HDF5 entries for one barcode and feature fail. Repeated Matrix Market records
add exactly. [Completed-count dtype policy](../user/tables.md#raw-count-precision)

## Supported layouts

Space Ranger 2.0 and later:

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

Space Ranger 1.x writes the same tree with a headerless `spatial/tissue_positions_list.csv`. A `tissue_positions_list.csv` with a header is also accepted, and `tissue_positions.csv` wins when both exist.

10x sample downloads name the matrix after the dataset and ship `spatial/` as a separate archive:

```text
V1_Adult_Mouse_Brain/
├── V1_Adult_Mouse_Brain_filtered_feature_bc_matrix.h5   # or ..._filtered_feature_bc_matrix/
└── spatial/                                            # extracted V1_Adult_Mouse_Brain_spatial.tar.gz
```

Discovery looks only at the dataset root and `spatial/`:

- The standard HDF5 matrix wins over the standard MEX directory, which wins over one prefixed source. A prefixed HDF5 matrix beside a prefixed MEX directory is ambiguous and raises.
- A MEX directory must hold one complete `matrix.mtx`, `barcodes.tsv`, `features.tsv` triplet with the same optional filename prefix. Each member can be plain or gzip-compressed. For example, `matrix.mtx`, `barcodes.tsv.gz`, and `features.tsv.gz` can be read together. Providing both spellings of the same member raises an ambiguity error. A matching uncompressed `[<prefix>]genes.tsv` also raises because it introduces a competing feature annotation source.
- Other files in `spatial/` (QC images, CytAssist images, enrichment tables) are ignored.
- The full-resolution tissue image is an input of Space Ranger, not part of `outs/`; pass it as `fullres_image_file`.
- `counts_source`, `positions_file`, `scale_factors_file` and `fullres_image_file` replace the discovered artifacts. Relative paths resolve against the dataset root; absolute paths may point elsewhere. `counts_source` is read as HDF5 when its suffix is `.h5` or `.hdf5`, otherwise as a MEX directory, for example `counts_source="raw_feature_bc_matrix.h5"` to keep spots outside the tissue.
- Symlinks follow `path_policy` ([Dataset paths and symlinks](../user/paths.md)), including the three MEX member files.

For an HDF5 matrix, `attrs["visium"]` records `spaceranger_version` from the
optional `software_version` attribute, removing a leading `spaceranger-`
prefix while retaining the rest of the label. The original label remains in
the table's `uns["spatial"][dataset_id]["metadata"]`.
`count_matrix_format_version` records the matrix's separate positive integer
`version` attribute when present. These attributes describe the selected
source. Layout discovery uses the files and their fields. MEX sources have
no corresponding attributes. [10x HDF5 matrix writer](https://github.com/10XGenomics/spaceranger/blob/0bc95c49e1c4db6247a97ed57998f7fe3719e2fa/lib/python/cellranger/matrix.py#L506-L518)

## Spot positions and scale factors

The position file has one row per capture spot, under tissue or not:

```text
barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres
ACGCCTGACACGCGCT-1,0,0,0,1234.5,2345.6
```

| Field | Meaning | Rule |
| --- | --- | --- |
| `barcode` | spot barcode | nonempty, unique, no NUL; quoted values may contain commas and newlines |
| `in_tissue` | `1` under tissue, `0` otherwise | uint8, restricted to `0` or `1` |
| `array_row`, `array_col` | spot row and column on the capture array | uint64, including zero through `2**64 - 1` |
| `pxl_row_in_fullres`, `pxl_col_in_fullres` | spot centre `y` and `x` in full-resolution pixels | finite float64; may be fractional or negative |

A header names the fields, so they may come in any order and extra columns are ignored. Empty or duplicate names raise. A quoted extra header name may contain a newline. A headerless file has exactly these six fields. The first record is parsed with strict CSV quoting to recognize the header. When a six-field first record uses a header name only in its first field, the reader treats that value as a literal barcode. Arrow parses the remaining fields in the positional order shown above. An error names the position file and gives the expected field order. Later records must have the same number of fields, but a malformed quote there may be accepted and read as a different value. Every count barcode needs one position row. Position rows without counts are omitted from the result.

The six fields are parsed directly with their Arrow types. Barcode strings remain literal, including leading zeros, whitespace, `NA` and `NULL`; empty or NUL-containing barcodes fail. Numeric fields cannot be empty and have no implicit missing-value spellings. Spaces and tabs around numbers are accepted. Unsigned integers accept hexadecimal (`0x10`) and reject negative values, a leading plus sign, decimal/exponent spellings (`2.0`, `2e0`) and digit separators. Tissue values outside zero and one fail even when they fit uint8. Values outside the declared unsigned width fail conversion. Floats are rounded directly to float64: `9007199254740993` rounds to `9007199254740992` and `1e-400` to zero; negative zero is preserved. Parsed `nan` and `inf` fail semantic validation.

The reader preserves spot centres outside the microscope image, including negative coordinates. This can occur when the microscope field covers less of the capture area than the CytAssist image. [10x Genomics spatial outputs](https://www.10xgenomics.com/support/software/space-ranger/3.1/analysis/spatial-outputs)

`scalefactors_json.json` must be strict JSON (no `NaN` or `Infinity`) and give positive numeric `tissue_hires_scalef`, `tissue_lowres_scalef` and `spot_diameter_fullres`. The whole object, including `fiducial_diameter_fullres` and any other key, is kept in `uns["spatial"]`.

## Images and channels

Every image is two-dimensional `c, y, x` with the source dtype and channel order. Image pixels are read only when computed: TIFF computations decode only the tiles or strips they overlap, PNG and JPEG decode the whole frame. `chunks` applies to every image, `scale_factors` only to the full-resolution image ([raster options](../user/rasters.md)).

The full-resolution image may be a TIFF, OME-TIFF, BigTIFF (`.tif`, `.tiff`, `.btf`), PNG or JPEG (`.jpg`, `.jpeg`); the suffix is checked before any file is read.

- A TIFF must have one series, or `tiff_series` selects one; its full-resolution level is read.
- Its axes come from the file. `data_axes` overrides them with one case-insensitive string of distinct letters including `X` and `Y`, for example `"CYX"` for a multi-page stack without axis metadata. `S` (samples) counts as a channel axis.
- Interleaved samples become channels, named singleton dimensions are dropped and any other extra axis raises: a `ReaderFormatError` for axes the file declares, a `ValueError` naming the image for `data_axes` that do not fit the file.
- `data_axes`, `tiff_series` and explicit pyramid factors require a suitable `fullres_image_file`. Validation precedes file reads.

Channel names follow the colour model the file declares, never the channel count or dtype:

| Source | Channels |
| --- | --- |
| TIFF `PhotometricInterpretation` RGB or JPEG-compressed YCbCr; PNG colour types 2, 3 and 6; three-component JPEG | `r, g, b`, or `r, g, b, a` with declared alpha |
| OME-TIFF whose channel axis is the OME channel axis, or with a single channel | OME channel names when all are nonempty and unique, else OME IDs; `<name or ID>:sample:<k>` for an OME channel with several non-RGB samples |
| anything else, including a `data_axes` reinterpretation of another axis | positions `0, 1, ...` |

A four-channel fluorescence image (for example DAPI, CD3, CD8, PanCK) therefore keeps its OME names or positions and is never labelled `r, g, b, a`. The Space Ranger PNGs are named by their colour type, `r, g, b` for RGB.

## Coordinate systems

| Coordinate system | Unit | Elements by identity | Other elements |
| --- | --- | --- | --- |
| `<dataset_id>_pixels` | full-resolution pixel | circles, full-resolution image | PNGs by `Scale(1 / tissue_*_scalef)` |
| `<dataset_id>_hires_pixels` | hires pixel | hires image | circles by `Scale(tissue_hires_scalef)` |
| `<dataset_id>_lowres_pixels` | lowres pixel | lowres image | circles by `Scale(tissue_lowres_scalef)` |
| `global` with calibration | micrometre | | Circles and full-resolution image by the OME pixel size, PNGs by that size divided by their Space Ranger scale factors |

The PNGs are scaled copies of the full-resolution image with aligned corners, so a pure scale relates the frames.

```{important}
If you supply a full-resolution image, use the original Space Ranger image and
select the TIFF series with the same level-zero grid and orientation.
```

The reader checks the width and height of each preview against the original using the declared scale, regardless of image format or calibration. When only the previews are available, it compares their dimensions using the ratio of their scales. The check allows one pixel of rounding or padding per preview axis and preserves the declared factors in the transforms.

When `PhysicalSizeX` and `PhysicalSizeY` describe the selected spatial axes and agree within a relative tolerance of `1e-12` after conversion from µm, nm or mm, the reader adds `global`. Calibrated spot centres must be finite. The transforms and the table's micrometre positions persist when written and reopened as SpatialData Zarr.

Ordinary Space Ranger outputs, missing or unequal OME spacings, and reassignments of the OME spatial axes use the pixel frames. Anisotropic spacing would turn the pixel circles into ellipses. Space Ranger's estimated display diameter supplies the circle radii and OME supplies physical calibration. You can attach a known isotropic calibration to a pixel-frame dataset with `spatialdata.transformations.set_transformation` as follows.

```python
from spatialdata.transformations import Scale, get_transformation, set_transformation

microns_per_pixel = 0.7  # your calibration
for element in [*sdata.images.values(), *sdata.shapes.values()]:
    to_pixels = get_transformation(element, to_coordinate_system="sample_pixels")
    set_transformation(
        element,
        to_pixels.compose_with(Scale([microns_per_pixel, microns_per_pixel], axes=("x", "y"))),
        to_coordinate_system="global",
    )
```

## Names

`dataset_id` names the circles, prefixes the image names and prefixes the three coordinate systems and names the table's region. An explicit value must be a valid SpatialData element name (letters, digits, `_`, `-` and `.`; not `.`, `..` or starting with `__`; not `table` in any letter case) and is checked before any file is read. By default it is the HDF5 `library_ids` entry, else the sample-download filename prefix; a MEX directory without a prefix needs an explicit `dataset_id`. A default that is not a valid name is repaired with one warning: other characters become `_` (`V1 Mouse:Brain` gives `V1_Mouse_Brain`), a leading run of underscores becomes one, an empty name becomes `unnamed` and `table` becomes `table_`.

## Examples

```python
from spatialdata_io import visium

sdata = visium("outs")

# Raw counts, the full-resolution image with two pyramid levels, 512-pixel tiles.
sdata = visium(
    "outs",
    counts_source="raw_feature_bc_matrix.h5",
    fullres_image_file="/data/images/tissue.tif",
    scale_factors=(2, 2),
    chunks=(1, 512, 512),
)
```

```bash
python -m spatialdata_io visium --input outs --output sample.zarr \
  --fullres-image-file /data/images/tissue.tif --scale-factors 2 --scale-factors 2
```
