# Steinbock

{func}`spatialdata_io.steinbock` reads exported images, segmentation masks
and measurements from one Steinbock project.

## Input

The default needs `ome/`, `masks/` and a concatenated `cells.h5ad` with
[object IDs in observation names](#supported-layouts). Keep `images.csv`
when available for physical calibration, even for masks alone.

**Use the segmentation that produced the measurements.** The published
DeepCell and Ilastik masks share names and shapes but describe different
objects. For a different mask directory or H5AD filename,
[supply both paths](#selecting-elements).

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
[Reopen the store](../user-guide/spatialdata/saving.md#reopen-the-store) or check the
{option}`command options <python -m spatialdata_io steinbock --input>`.

### Inspect the result in Python

Use `sdata` from the Python tab or set `sdata = stored` after reopening.

```python
cells_per_mask = sdata.tables["table"].obs["region"].value_counts()
print(cells_per_mask.head())
```

These are measured rows per mask. Unmeasured objects do not contribute.
[Compare the measurements with a mask](#check-a-mask-against-the-measurements)
to check the pairing.

## Output

| Product | One acquisition | Several acquisitions | Representation |
| --- | --- | --- | --- |
| Scientific image | `fullres_image` | `fullres_image_<stem>` | Lazy CYX planes in source dtype and channel order |
| Instances | `cell_labels` | `cell_labels_<stem>` | Lazy YX integer labels in source dtype, zero is background |
| Measurements | `table` | `table` | One eager AnnData in export order |

For `Patient1_001.tiff` in a multi-acquisition project the mask key is
`cell_labels_Patient1_001`. Rasters follow literal TIFF filename order.
Invalid key characters are sanitized with a warning. Case-insensitive
collisions fail. Table filenames stay literal.

## Selecting elements

| Goal | `elements` | Required sources |
| --- | --- | --- |
| Load the complete project | Omit | Images, masks and H5AD |
| Discover available exports | `"all"` | Each present family must be complete. An H5AD requires matching masks |
| Read images | `("fullres_image",)` | OME images |
| Include background-only fields | `("cell_labels",)` | Masks |
| Read paired images and masks | `("fullres_image", "cell_labels")` | Matching TIFF names |
| Read measured cells | `("table",)` | H5AD and its masks |

An [explicit selection](../user-guide/spatialdata/selection.md) covers
all acquisitions. `table` always includes `cell_labels`. For linked reads,
supply both overrides or omit both, even if one has its default name.
Without a table you can supply `mask_directory` alone.

Read the published DeepCell measurements without `ome/` by placing the
masks in `project/masks_deepcell/` alongside `project/cells.h5ad`.

```python
from spatialdata_io import steinbock

sdata = steinbock(
    "project",
    elements=("table",),
    mask_directory="masks_deepcell",
    table_file="cells.h5ad",
)
sdata.write("deepcell-python.zarr")
```

[Relative paths](../user-guide/spatialdata/paths.md#choose-the-boundary-for-a-directory-override)
start at the project root. With the default strict policy, absolute mask
directories set their own containment boundary.

## Choose masks and measurements on the command line

Convert the same measurements and masks to a fresh store.
Repeat `--elements` for additional products.

```bash
python -m spatialdata_io steinbock -i project -o deepcell-cli.zarr \
    --elements table \
    --mask-directory masks_deepcell --table-file cells.h5ad
```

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

Use flat directories with these exact suffixes and matching stems. Dotfiles
are ignored. `cells.h5ad` is the reader's default name. Native `img/` stacks,
per-image CSVs, external panels and individual H5ADs are unsupported.

**Check observation names before importing.** Each must follow
`Object <positive decimal ID> in <filename>`. If you see positional names
such as `0 in a.tiff`, re-export with `--data regionprops` from the measured
segmentation to retain label identity.

### AnnData tables

- `X` contains exported object-by-feature intensities as a CSR array in
  source order. The measurement command determines the summary.
  A `counts` layer also becomes CSR. Repeated sparse contributions sum
  with a warning and exact promotion when necessary.
- `obs["Image"]` keeps the literal filename including `.tiff`. A duplicate
  `image` column must agree and is dropped. Each mask needs at least one row.
- Categorical `region` names the mask. `cell_id` is the ID from the
  observation name, stored as uint16, uint32 or uint64 to cover the widest
  mask. The pair must be unique. The reader checks ID range and leaves
  mask pixels unread.
- `var` retains feature IDs and any measured panel. Annotations, `raw`,
  embeddings, layers and pairwise arrays are retained. An existing
  `obsm["spatial"]` moves to `obsm["spatial_source"]` if free.

## Coordinates and transformations

**Omitting the image or table can remove the only calibration.** The reader
uses a complete XY pair from `images.csv`, then selected H5AD extents,
then selected image OME sizes. Mask spacing can confirm a scale but
cannot supply it. Overlapping declarations must agree within relative
tolerance `1e-12`.

Raster origins are local pixel corners. With calibration, XY scales to
micrometres in `global` for one acquisition or `um_<stem>` for several.
Otherwise the reader warns and uses `pixels_<stem>`. Fields remain separate
without inferred stage offsets.

Optional `centroid-1` (X) and `centroid-0` (Y) must both be finite
zero-based indices within `[0, size - 1]`. `obsm["spatial_pixels"]` stores
float64 XY in `regionprops_<stem>`. If every field is calibrated,
`obsm["spatial"]` gives `(xy + 0.5) * spacing_xy_um`. For example, XY
(2, 1.5) at (0.5, 2.5) µm per pixel gives (1.25, 5) µm.

`uns["spatialdata_io_positions"]` declares fixed frames or points to
`spatial_pixel_frame` and, when calibrated, `spatial_frame` in `obs`.
Without centroids these arrays and declarations are absent.

### Check a mask against the measurements

For the DeepCell example, compare label IDs, pixel areas and zero-based
regionprops centroids for one field. **This loads one full-resolution
mask into memory.** Change `region` to check another field.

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
    message = f"{region} is missing {missing.size} measured IDs"
    raise ValueError(f"{message}, including {missing[0]}")

if "area" in cells.obs:
    np.testing.assert_array_equal(areas.loc[ids], cells.obs["area"])
if "spatial_pixels" in cells.obsm:
    yx = center_of_mass(mask > 0, mask, ids)
    np.testing.assert_allclose(
        yx,
        cells.obsm["spatial_pixels"][:, ::-1],
        rtol=0,
        atol=1e-9,
        err_msg=f"Centroids differ in {region}",
    )
```

Extra labels are fine for a measured subset. SciPy returns YX and
`spatial_pixels` stores XY. A centroid can fall outside its object, so
sampling that pixel alone is unreliable. If a check fails, confirm the
segmentation and measurement units.

## Performance and memory

TIFF pixels stay lazy. Keep the originals accessible through computation
or writing. A crop reads overlapping chunks. A compressed strip may require
decoding a whole plane. Allow memory for the H5AD, image metadata and cell positions.

A 64-bit mask keeps the image and mask at one scale. Explicit downsampling
is unavailable for that pair. For other masks, see
[image chunks and pyramid levels](../user-guide/spatialdata/rasters.md).

## Image and mask requirements

Images and masks need matching YX dimensions and one series per TIFF.
The reader uses level zero, preserves singleton X and Y, drops other
singleton axes and adds a missing image C. RGB and non-singleton extra
axes fail. Masks can use uint16 or other integer widths.
Every image and mask plane used at level zero must have top-left orientation
(TIFF tag 274 absent or set to 1). The reader rejects other orientations
because a flip or rotation can misalign measurements even when YX sizes match.

:::{dropdown} Check panel names and H5AD annotations

- Observation names and feature IDs must be unique and nonempty. At
  least one feature is required. All-zero expression is valid.
- An embedded panel needs `var["channel"]` and `var["name"]`, each
  unique nonempty text. Names match feature IDs in order. Composite
  `channel_name` strings must be unique and present among complete,
  unique OME channel names. Reordered subsets are valid. Fallback OME
  IDs and panel-free exports cannot establish marker correspondence.
  Even in these cases, each measured feature needs a channel. The number
  of features cannot exceed the plane count of any selected image or the
  declared input channel count when reading a table without images.
- Invalid annotation names and top-level `uns` keys are sanitized with a
  warning. Conflicts with generated columns, index names, existing links
  or position declarations fail. Renames cannot detach or reassign a
  categorical palette. Ambiguous spatial names and imported
  `spatial_pixels` fail even without centroids.
:::

:::{dropdown} Check acquisition dimensions and physical extents

`images.csv` accepts UTF-8 with optional BOM, unique headers in any order
and quoted multiline fields. Extra columns are ignored. Use unique, nonempty,
NUL-free `image` names. Required `width_px`, `height_px` and `num_channels`
accept decimal or hexadecimal uint64 values, positive for selected rows.
Optional `acquisition_width_um` and `acquisition_height_um` must both be
finite positive float64 values or both empty. Textual NaN fails.

The H5AD equivalents use an `image_` prefix. Supply width, height and
channel count together or omit them. Extents require dimensions.
Two missing extents, including NaNs, mean unknown. Repeated values and
missingness must agree within each acquisition. Dimensions must match
the rasters. Both declarations of `num_channels` must agree when present.
[External preprocessing](https://github.com/BodenmillerGroup/steinbock/blob/848fc5ed547c5c98f25d69b29b75de9be9824f3c/steinbock/preprocessing/_cli/external.py#L94-L143)
records the input count before panel filtering. An OME export can therefore
have fewer planes than declared. More planes indicate inconsistent sources.
:::

### Import metadata

Find a mask's original TIFF basename and coordinate units.

```python
metadata = sdata.attrs["spatialdata_io"]
mask = next(iter(sdata.labels))
acquisition_id = metadata["elements"][mask]["acquisition_id"]
grid = metadata["acquisitions"][acquisition_id]
print(grid["frame"], grid["units"])
```

The [import record](../user-guide/spatialdata/saving.md#inspect-import-metadata)
links each image and mask by `acquisition_id`, matching `obs["Image"]`.
Calibrated grids give `spacing_xy_um` and `calibration_source`
(`images_csv`, `h5ad` or `image_ome`).

`metadata["elements"]["table"]` records `pairing` (`default` or `explicit`),
`pixel_membership_checked=False` and the `source` basenames `mask_directory`
and `table_file`. For pooled tables follow each row's `region` to its mask.

## References

- [Steinbock file types](https://bodenmillergroup.github.io/steinbock/latest/file-types/),
  [measurement](https://bodenmillergroup.github.io/steinbock/latest/cli/measurement/)
  and [export](https://bodenmillergroup.github.io/steinbock/latest/cli/export/)
- [Steinbock 0.16.5 export implementation](https://github.com/BodenmillerGroup/steinbock/tree/848fc5ed547c5c98f25d69b29b75de9be9824f3c/steinbock/export)
- [Eling and Windhager, IMC example data](https://zenodo.org/records/7624451)
  and [their workflow](https://zenodo.org/records/7624451/files/steinbock.sh)
- [Regionprops conventions](https://scikit-image.org/docs/stable/api/skimage.measure.html#skimage.measure.regionprops)
