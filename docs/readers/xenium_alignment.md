# Xenium image alignment and Explorer regions

Start with a [Xenium bundle](xenium.md). To overlay a stain or query an
annotation, check that each element has a transform to `global` in µm.
An image's OME spacing alone cannot register it to the tissue.

## Use a stain in the bundle

At the bundle root, `*he_image.ome.tif` and `*if_image.ome.tif` become
`he_image` and `if_image`. Each can have a matching `*imagealignment.csv`.
The matrix maps stain pixels to full-resolution morphology pixels.
The reader then applies the morphology pitch once. The image pixels
stay on their native grid.

For `<sample>_he_image.ome.tif`, match files by sample name.

| File | H&E registration input |
| --- | --- |
| `<sample>_he_imagealignment.csv` | A headerless 3 × 3 matrix or a keypoint CSV with named landmark columns, as in the Xenium ccRCC release. |
| `<sample>_he_alignment.csv` | A headerless 3 × 3 matrix, as in 10x preview exports. |
| `<sample>_keypoints.csv` | A keypoint CSV with named landmark columns. |

With `he_alignment="auto"` the matrix takes priority. With landmarks alone,
the reader warns and fits an [Explorer similarity](https://www.10xgenomics.com/support/software/xenium-explorer/latest/tutorials/xe-image-alignment#image-alignment-algorithm)
with uniform scale, allowing reflection. Competing matrices or competing
keypoint files fail. Without registration, the reader warns and uses a
separate `he_image_pixels` or `if_image_pixels` frame.

To fit landmarks even when a matrix exists, choose `he_alignment="similarity"`
or `"affine"`. Affine allows unequal scales and shear. Both require
`he_image` and usable landmarks in `<sample>_keypoints.csv` or, if absent,
`<sample>_he_imagealignment.csv`.

```bash
python -m spatialdata_io xenium -i outs -o xenium.zarr --he-alignment similarity
```

### Check the alignment

Reopen the store you just wrote to check which transform it contains.

```python
from spatialdata import read_zarr

sdata = read_zarr("xenium.zarr")
elements = sdata.attrs["spatialdata_io"]["elements"]
registration = elements["he_image"]["registration"]
print(
    registration["frame"],
    registration["transform_source"],
    registration["landmark_check"],
)
```

For the similarity fit above, expect `global keypoints not_applicable`.
The landmarks determined the fit, so they cannot independently check it.

If you used **automatic alignment** with both H&E inputs, the reader checks
the supplied matrix against the landmarks. An unreadable check or a median
residual above ten full-resolution morphology pixels triggers a warning.
The matrix remains in use. Verify alignment before measuring cell positions.

:::{dropdown} Registration fields and landmark requirements

The `transform_source` is `matrix`, `keypoints` or `unregistered`.
Registered images use `frame="global"` and `units="micrometer"`. An unregistered
image uses its own frame (`he_image_pixels` or `if_image_pixels`) and
`units="pixel"`. Only a keypoint fit records `fit_model`.

The `landmark_check` field distinguishes `passed` and `high_residual` from
`unavailable` (the check failed), `not_supplied` (matrix alone) and
`not_applicable` (fitted or unregistered). A completed matrix check also stores
`landmark_count`, `median_residual_px` and `max_residual_px` in full-resolution
morphology pixels. The image retains its actual transform.

Matrices require three headerless records and a finite invertible mapping.
Use at least three finite, noncollinear float64 landmark pairs that constrain
an invertible fit. `alignmentX` and `alignmentY` give stain pixels.
`fixedX` and `fixedY` give full-resolution morphology pixels. Columns may
appear in any order.
:::

## Register a separate image

Use {func}`spatialdata_io.xenium_aligned_image` for a TIFF outside the bundle
or with a different name. Start with a Xenium bundle without an existing
`he_image`. Use the full-resolution morphology pitch, including when
the reader [recovered it](xenium.md#coordinates-and-transformations).

```python
from spatialdata_io import xenium, xenium_aligned_image

sdata = xenium("outs")
dataset = sdata.attrs["spatialdata_io"]["dataset"]
pixel_size = (
    dataset["pixel_calibration"]["pixel_size_um"]
    if "pixel_calibration" in dataset
    else dataset["source"]["experiment"]["pixel_size"]
)
```

Choose **one** registration method. For an existing matrix, pass its path.

```python
sdata["he_image"] = xenium_aligned_image(
    "Xenium_V1_he_image.ome.tif",
    "Xenium_V1_he_imagealignment.csv",
    pixel_size=pixel_size,
)
```

For landmarks, use `keypoints_file` even if the file ends in
`_he_imagealignment.csv`. Omit `keypoint_model` for a similarity fit.

```python
sdata["he_image"] = xenium_aligned_image(
    "Xenium_V1_he_image.ome.tif",
    keypoints_file="Xenium_V1_keypoints.csv",
    keypoint_model="affine",
    pixel_size=pixel_size,
)
```

Use `already_registered=True` alone only after verifying that origin,
spacing and orientation match the full-resolution morphology grid.

:::{dropdown} TIFF axes, channels and memory

The first series at level zero loads lazily in `c, y, x` order with the
source dtype. Keep files available until computation or writing finishes.
[Raster options](../user-guide/spatialdata/rasters.md) match `xenium`.

Use `data_axes` to override TIFF metadata, for example `"YXS"` or `"SYX"`.
Use distinct letters including X and Y, case-insensitive, with S or C for
channels. Axes must reduce to `c, y, x`.

Declared RGB or JPEG-compressed YCbCr samples use `r, g, b` and `a` for
declared alpha. Scientific channels retain OME names or IDs, including
Hematoxylin, Eosin and Residual in the Breast IDC example. Multiple samples
use `<name or ID>:sample:<index>`. Without OME metadata or when reinterpreting
another axis as channels, use numbered positions. An inconsistent OME
channel count fails.
:::

## Import Explorer selections

{func}`spatialdata_io.xenium_explorer_selection` reads polygons into memory
in file order, indexed by selection name.

| Export | Polygon coordinates | Transform to `global` |
| --- | --- | --- |
| CSV | Xenium morphology positions in µm | `Identity()` |
| GeoJSON | Full-resolution XY pixels of the image chosen at export | Required `image_to_global` |

For GeoJSON use the `global` transform of the **same image** chosen in
Explorer. For a morphology export, replace `he_image` below with
`morphology_focus`. A stain must already be registered.

```python
from spatialdata.transformations import get_transformation

from spatialdata_io import xenium_explorer_selection

he_to_global = get_transformation(
    sdata.images["he_image"],
    to_coordinate_system="global",
)
sdata["annotated_regions"] = xenium_explorer_selection(
    "he_annotations.geojson",
    image_to_global=he_to_global,
)
```

:::{dropdown} Supported selection files and annotations

CSV reads `Selection,X,Y,Class,Color`, `Selection,X,Y`, or `X,Y` with the name in the first comment line. The first form retains `annotation_class` and `color` as text. Clicked cells are named `Cell <id>`.

GeoJSON requires unique names and one closed 2D ring per annotation.
Polygon coordinates remain in source pixels. `color` uses `#rrggbb`.
Optional class name, class colour and `geometry.plane.z` become
`annotation_class`, `annotation_class_color` and `z_plane`.
:::

### Query cell expression in a named Explorer ROI

[Explorer counts fully contained cells](https://www.10xgenomics.com/support/software/xenium-explorer/latest/tutorials/xe-selecting-multiple-regions-of-interest).
With `annotated_regions` registered as above, transform both sets of valid
polygons into `global`. A cell can touch the edge if its entire polygon lies
within the region.

```python
from spatialdata import transform

regions = transform(
    sdata.shapes["annotated_regions"],
    to_coordinate_system="global",
)
roi = regions.geometry.loc["Selection 1"]
cells = transform(sdata.shapes["cell_boundaries"], to_coordinate_system="global")
cell_ids = cells.index[cells.geometry.covered_by(roi)]

table = sdata.tables["table"]
selected = table[table.obs["cell_id"].isin(cell_ids), :]
```

Match shape indices to `obs["cell_id"]` within one sample. IDs can recur
across bundles. `selected.X` keeps complete sparse rows in table order.

### Locate a cell in the H&E image

To locate a cell centroid in a verified, full-resolution H&E alignment, invert the image transform. It already includes the morphology pixel size.

```python
import numpy as np
from spatialdata.transformations import get_transformation

table = sdata.tables["table"]
cell_id = table.obs_names[0]  # replace with the cell of interest
x_um, y_um = table[cell_id, :].obsm["spatial"][0]
image_to_global = get_transformation(
    sdata.images["he_image"],
    to_coordinate_system="global",
)
matrix = image_to_global.to_affine_matrix(
    input_axes=("x", "y"),
    output_axes=("x", "y"),
)
column, row, _ = np.linalg.solve(matrix, [x_um, y_um, 1.0])
```

The result is a fractional pixel position. Check that the column lies
in `[0, width)` and the row in `[0, height)`. Round both down to integers
and index the [native grid](../user-guide/spatialdata/rasters.md#select-the-base-array)
in `[row, column]` order.
