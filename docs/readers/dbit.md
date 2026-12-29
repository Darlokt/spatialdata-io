# DBiT-seq

{func}`spatialdata_io.dbit` links expression to spot squares on a DBiT
barcode grid. The grid uses **X = B and Y = A**. A tissue image has a
separate pixel frame until you [align the grid](#overlay-the-grid-on-a-tissue-image).

## Input

Use one prepared acquisition. Place its H5AD beside a headerless
`barcode_list.txt` [mapping each axis position to a barcode](#supported-layouts).
Each observation name must start with the eight bases of B followed by
the eight bases of A. Use the complete map for the acquisition, even
if the table contains only a few spots. Omitting the last positions on
both axes can look like a valid smaller grid and change the image scale.

The published E10 coordinate-indexed H5AD, the authors' three-column paired
map and AtlasXBrowser directories need separate preparation. The reader
cannot combine acquisitions or process raw reads.

## Quick conversion

Choose a new destination. Keep the optional image available until writing finishes.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import dbit

sdata = dbit("dataset")
sdata.write("sample.zarr")
```
:::
:::{tab-item} Command line
:sync: cli

```bash
python -m spatialdata_io dbit -i dataset -o sample.zarr
```
:::
::::

The store contains `table`, `spot_squares` and, if `tissue_lowres_image.png`
exists, `tissue_image`. [Reopen the store](../user-guide/spatialdata/saving.md#reopen-the-store)
or check the {option}`command options <python -m spatialdata_io dbit --input>`.

### Inspect the result in Python

Use `sdata` from the Python tab or set `sdata = stored` after reopening.
Check a spot with **different B and A positions** to catch swapped axes.
Choose its row in the table.

```python
table = sdata.tables["table"]
row = 0
print(table.obs[["spot_id", "array_B", "array_A"]].iloc[row])
print(table.obsm["spatial_grid"][row], "XY grid units")
```

For example, suppose your map assigns `GGGGTTTT` to B1 and `TTGGCCAA`
to A2. Spot `GGGGTTTTTTGGCCAA-1` should have centre **(0.5, 1.5)**.
The suffix stays in its ID.

## Output

| Key | Contents |
| --- | --- |
| `tables["table"]` | Eager AnnData in H5AD observation and feature order |
| `shapes["spot_squares"]` | One display square per observed spot, indexed by the full observation name |
| `images["tissue_image"]` | Lazy image in channel, Y, X order with original dtype |

### AnnData tables

`obs["region"]` names `spot_squares`. Match `obs["spot_id"]` to its index
without changing case or dropping suffixes. `X` and any `layers["counts"]`
become [sparse CSR arrays](../user-guide/spatialdata/tables.md#raw-count-precision).
The supplied expression may already be processed. Other annotations and
layers retain their values.

Use `obsm["spatial_grid"]` for XY grid centres. Any existing `obsm["spatial"]`
moves unchanged to `obsm["spatial_source"]` because its units are unknown.

## Selecting elements

| `elements` | Files to supply |
| --- | --- |
| Omitted | H5AD and axis map, plus the default PNG if available |
| `("spots",)` | H5AD and axis map for the linked table and squares |
| `("tissue_image",)` | Image alone |
| `("spots", "tissue_image")` | All three files |
| `"all"` | Available products. A discovered H5AD still requires the map. |

An image override, `grid_extent` alignment or nondefault image options
require the image even with the default selection. With `elements="all"`,
options still require their products. For example, `grid_extent` needs
both the spots and the image.

## Coordinates and transformations

The map defines the full grid side N even when only some spots have
measurements. X increases right and Y down from the upper-left edge.
`array_B` and `array_A` are one-based integers. Each centre is
`(B - 0.5, A - 0.5)` in grid units.

Squares have a display inset of 0.125 grid units on each side.
Set `spot_inset=0` to fill each cell. The inset must be at least zero
and less than 0.5. Square size has no measured physical meaning.

### Overlay the grid on a tissue image

Use `image_alignment="grid_extent"` **only when the entire grid fills
the image edge to edge in the correct orientation**. Check the stored
pixels before applying any viewer rotation or reflection. Rotation, flips,
padding or a partial crop require separate registration.

This example uses `dataset/crop.tif`. Choose one method to write the
image, table and squares.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import dbit

sdata = dbit(
    "dataset",
    elements=("spots", "tissue_image"),
    tissue_image_file="crop.tif",
    image_alignment="grid_extent",
    spot_inset=0,
)
sdata.write("overlay.zarr")
```
:::
:::{tab-item} Command line
:sync: cli

```bash
python -m spatialdata_io dbit -i dataset -o overlay.zarr \
    --elements spots --elements tissue_image \
    --tissue-image-file crop.tif --image-alignment grid_extent --spot-inset 0
```
:::
::::

The transform multiplies X by `width / N` and Y by `height / N`.
For a 2 × 2 grid on a 10 × 8 image, B1/A2 maps from (0.5, 1.5) to
(2.5, 6) pixels. The image pixels stay unchanged.

## Supported layouts

```text
dataset/
├── sample.h5ad
├── barcode_list.txt
└── tissue_lowres_image.png    # optional
```

Use `table_file` to choose between H5AD files, `barcode_positions_file`
for another map or `tissue_image_file` for a TIFF, BTF, PNG or JPEG.
[Relative paths](../user-guide/spatialdata/paths.md) start in the dataset directory.

For the two-by-two example, `barcode_list.txt` contains these tab-separated rows.

```text
A1	AACCGGTT
A2	TTGGCCAA
B1	GGGGTTTT
B2	CCCCAAAA
```

List positions 1 through N exactly once per axis, in any row order.
Use uppercase A or B and no leading zeros. The study used 50 positions
per axis. The reader also accepts smaller square grids. Each sequence
needs eight A, C, G or T bases and must be unique within its axis,
ignoring case. Each 16-base observation prefix must be unique even
if suffixes differ.

### Import metadata

Check `sdata.attrs["spatialdata_io"]["elements"]["spot_squares"]` for the
grid side, axis order and display inset. When you include an image,
`image_alignment` tells you whether the grid maps to its pixels.
The `tissue_image` record gives the native width, height and pixel frame.

:::{dropdown} Check input fields and frame names

- Supply a headerless UTF-8 TSV with two nonempty fields per record.
  Double quotes may enclose a whole field, as in `"A1"`. Partial quotes
  are invalid. Blank lines are ignored. The map can contain up to 100
  records of 4 KiB each.
- The H5AD needs finite, nonempty expression and unique, nonempty
  observation and feature IDs. Keep generated annotation names free.
- Choose distinct `dataset_id` values when combining acquisitions. The
  default uses the resolved folder name. The grid frame is `dbit_<dataset_id>_grid`.
  PNG and JPEG use `dbit_<dataset_id>_image_pixels`. TIFF uses
  `dbit_<dataset_id>_tiff_s<series>_l<level>_pixels`.
- For TIFF, choose `tiff_series` if several series exist. Series and
  `tiff_level` start at zero. Use `data_axes` to override declared axes.

:::

## Performance and memory

Allow memory for the H5AD and one polygon per observed spot. Image
pixels load on demand. A PNG or JPEG crop decodes the whole image.
TIFF reads depend on tiles or strips and [output chunks](../user-guide/spatialdata/rasters.md).
Use `scale_factors=()` for native resolution only.

## References

- [Liu et al., DBiT-seq study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7736559/)
- [Authors' B-then-A preprocessing](https://github.com/MingyuYang-Yale/DBiT-seq/blob/4487131b0ecfb1e490bf16829d7376ea5fbe1c9e/Pre-processing/reformat.pl#L82-L116),
  [paired map](https://github.com/MingyuYang-Yale/DBiT-seq/blob/4487131b0ecfb1e490bf16829d7376ea5fbe1c9e/Datasets/barcode.xls)
  and [plotting convention](https://github.com/MingyuYang-Yale/DBiT-seq/blob/4487131b0ecfb1e490bf16829d7376ea5fbe1c9e/Visualization/st_qa-new.py#L140-L152)
- [AtlasXomics glossary and AtlasXBrowser layout](https://docs.atlasxomics.com/en/latest/reference/glossary/)
