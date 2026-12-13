(in-situ-sequencing-iss-experimental)=
# {abbr}`ISS (In situ sequencing)` {bdg}`Experimental`

Use {func}`spatialdata_io.experimental.iss` for one processed 2D field of
in situ sequencing (ISS) data.
You can read either raster independently or link a cell expression table
to the segmentation. Supply files from the same registered field.

## Input

Place `raw.ome.tif` (intensities), `label.ome.tif` (integer cell mask)
and `iss.h5ad` (expression) in one field directory. These default names
match [Tong Li's Cartana example](https://zenodo.org/records/10887810).
By default each H5AD observation name must be a positive decimal mask ID.
If the IDs are in a column, pass its exact name as `label_id_column`.

## Quick conversion

Choose one method and a new output directory. Keep the input available
until writing finishes.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io.experimental import iss

sdata = iss("field")
sdata.write("sample.zarr")
```
:::
:::{tab-item} Command line
:sync: cli

```bash
python -m spatialdata_io iss -i field -o sample.zarr
```
:::
::::

This writes `fullres_image`, `cell_labels` and the linked `table`.
[Reopen the store](../user-guide/spatialdata/saving.md) or check the
{option}`command options <python -m spatialdata_io iss --input>`.

### Inspect the result in Python

Continue with `sdata` from the Python tab.

```python
table = sdata.tables["table"]
links = table.obs[["region", "label_id"]].head()
```

Each row of `links` identifies an object in `sdata.labels["cell_labels"]`.
Verify that those IDs belong to the intended cells. The mask can contain
more cells than the table. For different filenames, set
`fullres_image_file`, `cell_labels_file` and `table_file` as needed.
To read a subset, see [selecting elements](#selecting-elements).

## Output

| Key | Contents |
| --- | --- |
| `images["fullres_image"]` | Lazy intensities in channel, Y, X order with source values and dtype |
| `labels["cell_labels"]` | Lazy Y, X integer segmentation with zero as background |
| `tables["table"]` | Eager expression and annotations linked to `cell_labels` |

Both rasters use the same local grid when selected together. The returned
attributes identify the reader and software version. Paths and sample names
do not determine keys.

### AnnData tables

The reader keeps the H5AD observation and feature order. A table may describe
a subset of cells. In the published field, 124 observations refer to 215
segmented objects, leaving 91 objects without expression rows. All objects
remain in the mask.

- By default each observation name must consist of ASCII decimal digits.
  Leading zeros are allowed. Names `7` and `007` identify the same label
  and cannot coexist.
- Set `label_id_column="Segmentation ID"` to use that exact, case-sensitive
  source column instead. It must contain non-null integers. Observation
  names can then be opaque. The original column keeps its values and dtype
  under its repaired name, here `Segmentation_ID`.
- `obs["region"]` is categorical and contains `cell_labels`.
  `obs["label_id"]` contains unique positive integers within the mask's
  range, stored as unsigned integers of the mask width with a 16-bit minimum.
  The reader checks the ID range without scanning the mask. Verify
  membership on the [native grid](../user-guide/spatialdata/rasters.md).
- Keep the two generated names free in `obs`, including the index name.
  To reuse an existing `label_id` column, select it explicitly with
  `label_id_column="label_id"`. Its values must fit the mask dtype.
- `X` and optional `layers["counts"]` become canonical SciPy CSR arrays.
  Duplicate sparse entries are summed with a warning. Integer overflow
  requires an exact supported promotion or the read fails. Keep the
  original measurement interpretation. The example's `X` is imputed
  float32 expression and includes both gene and cell-type features.
- By default, repeated features gain AnnData suffixes in source order.
  `make_var_names_unique=False` retains duplicates and AnnData's warning.
  Other layers, `raw`, additional annotations and missing values are kept.
- Imported `obsm["spatial"]` moves unchanged to `obsm["spatial_source"]`.
  Its axes, origin and units are unknown. An existing destination (including
  case variants) conflicts with that move. A lone `spatial_source` survives.

## Supported layouts

The verified Cartana v1 dataset uses one flat directory. The release
identifier describes this dataset. The reader infers no ISS format version.

```text
field/
├── raw.ome.tif      fullres_image_file
├── label.ome.tif    cell_labels_file
└── iss.h5ad         table_file
```

Overrides accept `.tif`, `.tiff` or `.btf` for rasters and `.h5ad` for the
table, ignoring suffix case. Relative paths resolve under `path`. Absolute
overrides can point outside it. The default `path_policy="strict"` confines
relative paths to the dataset root. Use `"relaxed"` for staged links to
external files. Relative paths cannot escape through `..`.

## Selecting elements

With `elements="all"`, the intensity image and mask can each stand alone. An H5AD
requires its mask. An explicitly supplied path must exist.

An explicit nonempty sequence replaces the default. Every selected file is
required. Omitted files are skipped, even if they could supply calibration.

| `elements` | Files used with default names |
| --- | --- |
| `None` or all three names | All three files |
| `("fullres_image",)` | `raw.ome.tif` |
| `("cell_labels",)` | `label.ome.tif` |
| `("fullres_image", "cell_labels")` | Both TIFFs |
| `("cell_labels", "table")` | `label.ome.tif` and `iss.h5ad` |

To skip the intensity image and inspect the first row of linked expression, use

```python
from spatialdata_io.experimental import iss

sdata = iss("field", elements=("cell_labels", "table"))
table = sdata.tables["table"]
measurements = table[:1].X
```

A table requires `cell_labels` in the selection. Repeated or unknown
names, overrides for omitted products and inactive scientific options fail.

## Coordinates and transformations

You establish registration and a common origin. The reader checks distinct
raster files, equal YX extents and agreement on every shared OME physical
size, even when only one axis is available.

A complete OME XY declaration on the image, or otherwise on the selected
mask, calibrates the grid in micrometres.
A `Scale` maps XY from the local upper-left pixel edge to `global`. At
spacing (0.3, 0.7) µm, the centre of row 2, column 3 is (3.5, 2.5) pixels,
or (1.05, 1.75) µm. No stage offset or crop translation is inferred.

Without one complete declaration, the reader warns and uses identity in `image_pixels`.
Two partial records cannot supply a joint calibration. A plain image paired
with a calibrated mask inherits its spacing. Reading that image alone keeps
pixel coordinates.

## Format-specific behavior

- Each TIFF must contain one series. The reader uses level zero. Every
  contributing plane must have top-left or absent Orientation.
- The mask must reduce to YX after removing singleton nonspatial axes.
  Accepted TIFF Compression codes are 1 (uncompressed), 5 (LZW), 8 and
  32946 (Deflate), 32773 (PackBits), 34925 (LZMA) and 50000 (Zstandard).
  This reader policy excludes lossy and unverified encodings. It cannot
  detect prior pixel damage or verify all signed pixel values lazily.
- A grayscale image gains a channel. Interleaved S samples become channels.
  Declared RGB(A) samples receive colour names. Scientific channels use
  unique OME names, then OME IDs or positional indices. A channel count of
  three alone has no colour meaning.
- Use `data_axes="CYX"` only if every plane of a QYX, ZYX or TYX stack
  represents a channel on the same grid. Reinterpreted channels retain
  source order and receive positional names. Moving X or Y is allowed
  only for a standalone image and drops physical calibration.
- H5AD requires expression and at least one row. Missing or empty identifiers,
  duplicate observations or column names, stale `uns["spatialdata_attrs"]`
  and `uns["spatialdata_io_positions"]` fail. Invalid `obs` and `var` column
  names and top-level `uns` keys are repaired with a warning. The reader
  rejects edits that would detach a categorical color palette or assign
  it to another column, including the generated `region`. Conflicts
  between named indexes and columns after these edits or feature renaming
  fail before return. Other passthrough keys must satisfy the selected
  writer. For example, `zarr.json` can conflict with Zarr v3 metadata.

## Performance and memory

Allow memory for the complete H5AD and its sparse expression array.
Image and mask pixels load on demand.
Keep the input files available until computation or writing finishes.
A crop reads the intersecting tiles or whole-width row bands. A single
indivisible strip or a full-height chunk can require the entire plane.

`chunks` defaults to `(1, 1024, 1024)` in CYX order. Labels use YX.
`scale_factors="auto"` uses chunk sizes to build a shared pyramid.
Pass `()` for native resolution only. A 64-bit mask keeps the pair
single-scale in automatic mode and disallows explicit nonempty factors.

## CLI examples

To convert only the mask and linked table, choose a fresh destination.

```bash
python -m spatialdata_io iss --input field --output cells.zarr \
    --elements cell_labels --elements table
```

For other layouts use `--fullres-image-file`, `--cell-labels-file` and
`--table-file`. Use `--label-id-column 'Segmentation ID'` for a literal
source field, `--no-make-var-names-unique` to keep repeated features and
`--scale-factors none` for native resolution.

## References

- [Cartana ISS example, Tong Li, v1, CC BY 4.0](https://zenodo.org/records/10887810)
- [Producer explanation of the filtered cell population](https://github.com/scverse/spatialdata-io/pull/75#issuecomment-2188609916)
- [OME pixel sizes and units](https://www.openmicroscopy.org/Schemas/Documentation/Generated/OME-2016-06/ome_xsd.html#Pixels_PhysicalSizeX)
- [AnnData dataframe encoding](https://anndata.scverse.org/en/stable/fileformat-prose.html#dataframes)
