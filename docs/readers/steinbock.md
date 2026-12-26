# Steinbock

{func}`spatialdata_io.steinbock` reads one Steinbock project. You can load
the exported images, a segmentation, or measurements linked to the masks
that produced them.

## Input

The default call requires exported OME images in `ome/`, instance masks in
`masks/` and a concatenated `cells.h5ad`. Keep `images.csv` with the project
when available. It can supply physical calibration even for masks alone.

**Use the segmentation that produced the measurements.** For example,
the published DeepCell and Ilastik masks share names and shapes but describe
different objects. Check the pairing before reading the table. For a different
mask directory or H5AD filename, [supply both paths](#selecting-elements).

## Quick conversion

Choose one method and a new output directory. Keep the input available
until writing finishes.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import steinbock

sdata = steinbock("project")
sdata.write("sample.zarr")
```
:::
:::{tab-item} Command line
:sync: cli

```bash
python -m spatialdata_io steinbock -i project -o sample.zarr
```
:::
::::

The store contains the images, masks and a single linked `table`.
[Reopen the store](../user-guide/spatialdata/saving.md) or check the
{option}`command options <python -m spatialdata_io steinbock --input>`.

### Inspect the result in Python

Continue with `sdata` from the Python tab.

```python
cells_per_mask = sdata.tables["table"].obs["region"].value_counts()
```

The counts are table rows per mask. They exclude unmeasured objects.
For masks without a table use `elements=("cell_labels",)`.

## Output

| Product | One acquisition | Several acquisitions | Representation |
| --- | --- | --- | --- |
| Scientific image | `fullres_image` | `fullres_image_<stem>` | Lazy CYX planes in source dtype and channel order |
| Instances | `cell_labels` | `cell_labels_<stem>` | Lazy YX integer labels in source dtype, zero is background |
| Measurements | `table` | `table` | One eager AnnData in export order |

Rasters are ordered by literal source TIFF filename. For `Patient1_001.tiff`
in a multi-acquisition project the labels key is `cell_labels_Patient1_001`.
Invalid stem characters are sanitized with a warning. A collision ignoring
case after sanitization fails. Source filenames in the table stay literal.

### Import metadata

Use the emitted raster key to find its acquisition. The acquisition ID is
the original TIFF basename, including `.tiff`. It matches `obs["Image"]`
even when a raster key uses a sanitized stem. Instrument acquisition numbers
can repeat across samples.

```python
metadata = sdata.attrs["spatialdata_io"]
mask = next(iter(sdata.labels))
acquisition_id = metadata["elements"][mask]["acquisition_id"]
grid = metadata["acquisitions"][acquisition_id]
print(grid["frame"], grid["units"])
```

The import record contains `reader` and `package_version`. Steinbock exports
have no reliable project format version marker.

- Each image and its mask point to the same acquisition. Its ID stays fixed
  when you select just one of the two products.
- Each acquisition records its `frame` and `units` (`micrometer` or `pixel`).
  Calibrated grids also record `spacing_xy_um` in X, Y order and
  `calibration_source` (`images_csv`, `h5ad` or `image_ome`).
- When present, `metadata["elements"]["table"]` records `pairing` (`default`
  or `explicit`) and `pixel_membership_checked=False`. Its `source` holds
  the logical basenames `mask_directory` and `table_file`. A table covering
  one acquisition also has an `acquisition_id`. For a pooled table, follow
  each row's `region` to its mask and use the [row frames](#coordinates-and-transformations)
  to interpret its coordinates.

### AnnData tables

- `X` contains the exported object-by-feature intensities as a SciPy CSR
  array. The summary depends on the measurement command. Rows and features
  keep their source order. At least one feature is required. All-zero
  expression is valid. An existing `counts` layer also becomes CSR. Repeated
  sparse contributions sum with a warning and exact promotion when necessary.
- `obs["Image"]` is the literal source filename, including `.tiff`.
  If `image` is present, its values must agree row by row. The reader drops
  that duplicate. Each selected mask must have at least one observation.
  Background-only fields can be read with `elements=("cell_labels",)`.
- Observation names must be `Object <positive decimal ID> in <filename>`.
  The reader preserves them and parses `cell_id` within each mask's integer
  range. The shared column uses uint16, uint32 or uint64 to cover the widest
  mask. Categorical `region` names the actual labels element. The pair
  `(region, cell_id)` must be unique. For positional names such as
  `0 in a.tiff`, re-export with `--data regionprops` from the measured
  segmentation to retain label identity.
- Feature IDs and observation names must be unique and nonempty. If a panel
  is embedded, `var["channel"]` and `var["name"]` must both be present.
  Each contains unique nonempty text. Names must match the feature IDs in
  order, and the composite `channel_name` strings must be unique.
- Other annotations, `raw`, embeddings, layers and pairwise arrays are retained.
  Invalid or conflicting annotation names and top-level `uns` keys are
  sanitized with a warning. Existing linkage, position declarations, occupied
  generated columns or new index-name conflicts fail. The reader also rejects
  changes that would detach a categorical color palette or assign it to
  another column, including a generated column. An imported
  `obsm["spatial"]` moves unchanged to `spatial_source` if free. Ambiguous
  spellings and imported `spatial_pixels` fail even without centroids.

## Supported layouts

The published Steinbock 0.16.0 IMC example and 0.16.5-style exports use
the same unversioned layout.

```text
project/
├── images.csv                  optional acquisition declarations
├── ome/
│   └── <stem>.ome.tiff         steinbock export ome
├── masks/
│   └── <stem>.tiff             one segmentation
└── cells.h5ad                  steinbock export anndata
```

`cells.h5ad` is a reader default. The exporter lets you choose its filename.
The reader matches exact suffixes in flat directories, ignores dotfiles and
requires identical source names across selected families. Native `img/`
stacks, per-image CSVs, external panels and individual H5ADs are outside
this layout.

## Selecting elements

With `elements="all"`, absent image, mask or table families can be omitted.
Present raster families must be complete, and a table still requires matching
masks. Keep custom table and mask overrides paired for linked reads.

An explicit nonempty sequence replaces the default. Each product is required.
List each product at most once. All selected acquisitions are read.

| `elements` | Required sources |
| --- | --- |
| `None` | Images, masks and H5AD |
| `("fullres_image",)` | OME images |
| `("cell_labels",)` | Masks |
| `("table",)` | H5AD and its masks |
| `("fullres_image", "cell_labels")` | Paired images and masks |
| `("fullres_image", "table")` | Images, masks and H5AD |

Selecting `table` always includes `cell_labels`. Listing both emits the
targets once. To read the published DeepCell measurements without `ome/`,
place the extracted masks in `project/masks_deepcell/` and the matching
H5AD at `project/cells.h5ad`. Use a fresh destination or run the
[equivalent command](#cli-examples).

```python
from spatialdata_io import steinbock

sdata = steinbock(
    "project",
    elements=("table",),
    mask_directory="masks_deepcell",
    table_file="cells.h5ad",
)
cells_per_mask = sdata.tables["table"].obs["region"].value_counts()
sdata.write("deepcell-python.zarr")
```

For a linked read, supply both overrides or omit both, even if one of
them uses its default name. A selection without a table accepts
`mask_directory` alone. The reader checks the ID range without scanning
mask pixels. You can [check a mask against the measurements](#check-a-mask-against-the-measurements) after reading.

Relative overrides resolve under the project independently of the working
directory. Absolute overrides may point elsewhere. In strict mode, masks
in a relative directory must resolve inside the project. Masks in an absolute
directory must resolve inside that directory’s canonical root. For staged
links to external files use `path_policy="relaxed"`. See [dataset paths](../user-guide/spatialdata/paths.md).

### Check a mask against the measurements

Two segmentations can reuse the same IDs. For the DeepCell example above,
check that every measured cell in one field has a label, then compare its
pixel count and centroid with the exported measurements. This loads one
full-resolution mask into memory. Choose a different `region` to check
another field.

```python
import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import center_of_mass

table = sdata.tables["table"]
region = table.obs["region"].iloc[0]
cells = table[table.obs["region"] == region]
ids = cells.obs["cell_id"].to_numpy()
labels = sdata.labels[region]
if isinstance(labels, xr.DataTree):
    labels = labels["scale0"]["image"]
mask = labels.to_numpy()

objects, counts = np.unique(mask, return_counts=True)
areas = pd.Series(counts, index=objects).drop(0, errors="ignore")
missing = np.setdiff1d(ids, areas.index)
if missing.size:
    message = f"{region} is missing {missing.size} measured IDs, including {missing[0]}"
    raise ValueError(message)

if "area" in cells.obs:
    np.testing.assert_array_equal(areas.loc[ids], cells.obs["area"])
if "spatial_pixels" in cells.obsm:
    yx = center_of_mass(mask > 0, mask, ids)
    np.testing.assert_allclose(
        yx, cells.obsm["spatial_pixels"][:, ::-1], rtol=0, atol=1e-9, err_msg=f"Centroids differ in {region}"
    )
```

Extra labels are fine when the table contains only a subset of cells.
Use the area check only for areas in pixels and the centroid check for
zero-based regionprops coordinates. SciPy returns YX and `spatial_pixels`
stores XY. Sampling just the centroid can be misleading because a centroid
may fall outside its object. If a check fails, confirm the segmentation
and measurement units before using the table.

## Coordinates and transformations

A raster uses local XY pixel corners. With complete calibration its transform
scales XY by micrometres per pixel into `global` for one acquisition or
`um_<stem>` for several. Otherwise the reader warns and maps by identity to `pixels_<stem>`.
Independent acquisitions remain separate. No stage offset or registration
is inferred.

The reader prefers acquisition extents in `images.csv`, then those embedded
in the selected H5AD, then complete `PhysicalSizeX` and `PhysicalSizeY` in
the selected OME image. If more than one source gives a size for an axis,
the values must agree within a relative tolerance of `1e-12`. Mask metadata
can confirm a scale but cannot supply it. Keep both dimensions from the same
source. Omitting an image or table can remove the only available calibration.

The optional regionprops columns are a pair. When present, `centroid-1`
is X and `centroid-0` is Y. They must be finite numeric indices within
`[0, size - 1]`. The reader keeps the original columns and stores float64
XY in `obsm["spatial_pixels"]` in `regionprops_<stem>`. If every field is
calibrated, `obsm["spatial"]` contains `(xy + 0.5) * spacing_xy_um`. For
example, XY `(2, 1.5)` at `(0.5, 2.5)` µm per pixel gives `(1.25, 5)` µm.
`uns["spatialdata_io_positions"]` declares fixed frames for one field or
references categorical `spatial_pixel_frame` and, when calibrated,
`spatial_frame` for several. Without centroids no position arrays or
declarations are generated.

## Format-specific behavior

Each TIFF must have one series. The reader takes level zero, preserves
singleton X and Y, drops singleton extra axes and inserts a missing image C.
RGB samples and non-singleton extra axes fail. The mask and image must have
equal YX dimensions. Steinbock commonly writes uint16 masks. The reader also
accepts other integer widths.

Each image uses its unique, complete OME names or falls back to OME IDs for
all channels. For named images every measured panel composite must occur
in that image. A subset in a different order is valid. ID fallback and
panel-free H5ADs supply insufficient evidence for correspondence. The reader
retains positional feature IDs in panel-free exports.

`images.csv` accepts a UTF-8 header with optional BOM, unique names in any
order, quoted multiline fields and full-width records. Extra columns are
ignored. Literal `image` values must be nonempty, unique and NUL-free across
all rows. A missing row contributes no evidence. Required `width_px`,
`height_px` and `num_channels` accept decimal or hexadecimal uint64 values. Selected values must be positive. Optional `acquisition_width_um`
and `acquisition_height_um` are a pair of finite positive float64 values
or two empty fields. Textual NaN is invalid.

The H5AD uses the same acquisition fields prefixed with `image_`. The three
integer dimensions and count appear together or are all absent. Extents need
dimensions. Two missing extents, including NaNs, mean unknown. Repeated
values and missingness must agree within each acquisition. Dimensions must
match the rasters and counts must agree between declarations. Preprocessing
can filter channels, so the input count can exceed the exported plane count.

## Performance and memory

TIFF pixels stay lazy. Keep the originals accessible through computation
or writing. A crop reads overlapping chunks. A compressed strip may require
decoding a whole plane. Allow memory for the H5AD, image metadata and cell positions.

A 64-bit mask keeps the image and mask at one scale. Explicit downsampling
is unavailable for that pair. For other masks, see
[image chunks and pyramid levels](../user-guide/spatialdata/rasters.md).

## CLI examples

As an alternative to the Python write, convert the same measurements and
masks to a fresh store. Relative paths start at the project root.
Repeat `--elements` for each requested product.

```bash
python -m spatialdata_io steinbock -i project -o deepcell-cli.zarr \
    --elements table \
    --mask-directory masks_deepcell --table-file cells.h5ad
```

## References

- [Steinbock file types](https://bodenmillergroup.github.io/steinbock/latest/file-types/),
  [measurement](https://bodenmillergroup.github.io/steinbock/latest/cli/measurement/)
  and [export](https://bodenmillergroup.github.io/steinbock/latest/cli/export/)
- [Steinbock 0.16.5 export implementation](https://github.com/BodenmillerGroup/steinbock/tree/848fc5ed547c5c98f25d69b29b75de9be9824f3c/steinbock/export)
- [Eling and Windhager, IMC example data](https://zenodo.org/records/7624451)
  and [their workflow](https://zenodo.org/records/7624451/files/steinbock.sh)
- [Regionprops conventions](https://scikit-image.org/docs/stable/api/skimage.measure.html#skimage.measure.regionprops)
