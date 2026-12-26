# {abbr}`ISS (In situ sequencing)` {bdg}`Experimental`

Use {func}`spatialdata_io.experimental.iss` to link cell expression to a
segmentation mask in one processed 2D field. You can also
[read either image on its own](#selecting-elements).

## Input

The default needs `raw.ome.tif` (intensities), `label.ome.tif` (cell mask)
and `iss.h5ad` (expression) from the **same registered field**.
Check that the H5AD observation names are the positive integer labels
from this mask. If the IDs are in a column, pass its exact name as
`label_id_column`.

## Quick conversion

Choose a new destination and keep the TIFFs available until writing finishes.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import experimental

sdata = experimental.iss("field")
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

The store contains `fullres_image`, `cell_labels` and the linked `table`.
[Reopen the store](../user-guide/spatialdata/saving.md#reopen-the-store)
or check the {option}`command options <python -m spatialdata_io iss --input>`.

### Inspect the result in Python

Use `sdata` from the Python tab or set `sdata = stored` after reopening.

```python
table = sdata.tables["table"]
print(table.obs[["region", "label_id"]].head())
```

Each row names the mask (`cell_labels`) and the pixel value to look for.
The reader checks that IDs fit the mask's data type. It leaves pixels
unread, so verify that the IDs occur in the
[native mask](../user-guide/spatialdata/rasters.md#select-the-base-array).

Extra objects in the mask are fine. In the [Cartana example](https://zenodo.org/records/10887810),
124 of 215 segmented objects have expression rows.

## Output

| Key | Contents |
| --- | --- |
| `images["fullres_image"]` | Lazy intensities in channel, Y, X order with original values and dtype |
| `labels["cell_labels"]` | Lazy integer mask in Y, X order with zero as background |
| `tables["table"]` | Expression and annotations in H5AD observation and feature order |

### AnnData tables

- `obs["region"]` names the mask. `obs["label_id"]` holds unique positive
  integers. Observation names `7` and `007` refer to the same label and
  cannot coexist. For an integer column named `Segmentation ID`, use
  `label_id_column="Segmentation ID"` or `--label-id-column 'Segmentation ID'`.
- `X` and any `layers["counts"]` become [sparse CSR arrays](../user-guide/spatialdata/tables.md#raw-count-precision).
  Check what `X` measures. The Cartana example contains imputed expression
  with both genes and cell types as features.
- Repeated feature names gain suffixes unless you set `make_var_names_unique=False`.
  Other layers, annotations and `raw` are preserved. Imported `obsm["spatial"]`
  moves to `obsm["spatial_source"]` because its axes and units are unknown.

## Selecting elements

Omit `elements` to require all three files. An explicit selection requires
only the files shown. With `elements="all"`, the reader discovers available
files. **A table always needs its mask.**

| `elements` | Files |
| --- | --- |
| `("fullres_image",)` | `raw.ome.tif` |
| `("cell_labels",)` | `label.ome.tif` |
| `("fullres_image", "cell_labels")` | Both TIFFs |
| `("cell_labels", "table")` | `label.ome.tif` and `iss.h5ad` |

To save linked expression without the intensity image, use either method.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io.experimental import iss

sdata = iss("field", elements=("cell_labels", "table"))
sdata.write("cells.zarr")
```
:::
:::{tab-item} Command line
:sync: cli

```bash
python -m spatialdata_io iss -i field -o cells.zarr --elements cell_labels --elements table
```
:::
::::

## Coordinates and transformations

The image and mask must have the same YX extent and agree on any shared
OME pixel sizes. Verify their orientation and origin before overlaying them.
The reader applies no stage offset or crop translation.

The reader uses complete XY spacing from the image when available,
otherwise from the selected mask. This maps both rasters to `global` in micrometres. With spacing (0.3, 0.7) µm, row 2,
column 3 has centre (3.5, 2.5) pixels from the upper-left edge, or
(1.05, 1.75) µm.

**Selection can change the units.** Reading a plain TIFF without its
calibrated mask leaves it in `image_pixels` with a warning. Two partial
spacing records cannot supply a joint calibration.

## Supported layouts

The Cartana v1 dataset uses this layout. For other filenames, use the
options shown alongside each file. [Relative paths](../user-guide/spatialdata/paths.md)
start in `field/`.

```text
field/
├── raw.ome.tif      fullres_image_file
├── label.ome.tif    cell_labels_file
└── iss.h5ad         table_file
```

:::{dropdown} Check TIFF axes and mask encoding

Use single-series `.tif`, `.tiff` or `.btf` files with top-left or absent
orientation. The reader takes level zero. Masks must reduce to YX and
use uncompressed, LZW, Deflate, PackBits, LZMA or Zstandard encoding.

Grayscale images gain a channel. Declared RGB(A) samples get colour names.
Scientific channels use OME names, IDs or positions in source order.
Use `data_axes="CYX"` only if each plane of a stack represents a channel.
Moving X or Y requires an image-only read and drops calibration.
:::

:::{dropdown} Check H5AD identifiers

Supply expression for at least one cell. Use unique, nonempty observation
names. Default IDs accept ASCII decimal digits. A selected ID column must
contain integers without missing values. To reuse `obs["label_id"]`,
set `label_id_column="label_id"`. Keep `region` free. Generated IDs use
unsigned integers as wide as the mask, with a 16-bit minimum.

Check for duplicate columns, stale table links and fields that would
overwrite generated annotations. Invalid names can change with a warning,
for example `Segmentation ID` becomes `Segmentation_ID`.
:::

## Performance and memory

Allow memory for the whole H5AD. A TIFF crop can read a full strip or
even a plane. The default [pyramid](../user-guide/spatialdata/rasters.md)
uses `chunks=(1, 1024, 1024)` for images and the YX sizes for masks.
Use `scale_factors=()` for native resolution only. A 64-bit mask requires
both rasters to stay single-scale.

## References

- [Cartana ISS example, Tong Li, v1, CC BY 4.0](https://zenodo.org/records/10887810)
- [Producer explanation of the filtered cell population](https://github.com/scverse/spatialdata-io/pull/75#issuecomment-2188609916)
- [OME pixel sizes and units](https://www.openmicroscopy.org/Schemas/Documentation/Generated/OME-2016-06/ome_xsd.html#Pixels_PhysicalSizeX)
- [AnnData dataframe encoding](https://anndata.scverse.org/en/stable/fileformat-prose.html#dataframes)
