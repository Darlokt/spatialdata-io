# Xenium image alignment and Explorer regions

Start with a [Xenium bundle](xenium.md). To overlay a stain or query an
annotation, check that each element has a transform to `global` in µm.
An image's OME spacing alone cannot register it to the tissue.

## Use a stain in the bundle

Keep one TIFF per stain at the top level of the Xenium bundle or
[Atera ROI](atera.md#post-run-h-e-and-if). Place the matching alignment
files beside it. Replace `sample` with your own prefix.

| Stain | Image | Example matrix | Example landmarks |
| --- | --- | --- | --- |
| H&E | `sample_he_image.ome.tif` | `sample_he_imagealignment.csv` | `sample_keypoints.csv` |
| IF | `sample_if_image.ome.tif` | `sample_if_imagealignment.csv` | `sample_if_image_keypoints.csv` |

- **Matrix available** — The matrix maps stain pixels to full-resolution
  morphology pixels. H&E landmarks, if present, [check the alignment](#check-the-alignment).
  IF uses the matrix alone.
- **Landmarks only** — Automatic alignment fits an [Explorer similarity transform](https://www.10xgenomics.com/support/software/xenium-explorer/latest/tutorials/xe-image-alignment#image-alignment-algorithm)
  with uniform scaling and possible reflection.
- **Neither** — The image stays in `he_image_pixels` or `if_image_pixels`.
  Register it before overlaying cells.

:::{dropdown} Other alignment filenames

For [Explorer exports](https://www.10xgenomics.com/support/software/tenx-explorer/latest/tutorials/image-alignment),
replace `.ome.tif` with `_imagealignment.csv` or `_keypoints.csv`, for
example `sample_he_image_imagealignment.csv` or `sample_he_image_keypoints.csv`.
H&E also accepts `sample_he_alignment.csv` for a matrix. Some H&E downloads
use `sample_he_imagealignment.csv` for landmarks instead of a matrix.
Keep just one matrix and one landmark file per stain.
:::

To refit H&E from landmarks even when a matrix exists, choose
`he_alignment="similarity"` or `"affine"`. Affine allows unequal scales
and shear. This command fits a similarity transform.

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

With **automatic H&E alignment**, the landmarks provide an independent
check of the supplied matrix. If the check fails or the median error
exceeds ten full-resolution morphology pixels, you get a warning and
the matrix stays in use. Verify the overlay before measuring positions.

:::{dropdown} How to check a matrix against landmarks

Use a headerless 3 × 3 matrix and at least three noncollinear pairs of
landmarks. In the landmark CSV, `alignmentX` and `alignmentY` give stain
pixels. `fixedX` and `fixedY` give full-resolution morphology pixels.

For a completed H&E check, inspect `landmark_count`, `median_residual_px`
and `max_residual_px`. Residuals are distances in full-resolution morphology
pixels. A `landmark_check` of `unavailable` means the check failed.
`not_supplied` means there were no landmarks to check.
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
X and Y are spatial axes. S or C denotes channels. Colour samples use
`r, g, b` and, when present, `a`. Scientific channels use OME names, IDs
or numbered positions.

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
