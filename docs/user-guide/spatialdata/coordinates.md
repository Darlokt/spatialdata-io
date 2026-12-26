# Coordinate systems and calibration

To compare a cell centre with an image, put both positions in the same
coordinate system. Check the axis order, units and origin before measuring
a distance. The example below goes from a table row to a single mask pixel.

## Locate a cell in its mask

Start with the [Zarr store from the sample dataset](../../getting-started/first-conversion.md#write-and-reopen-the-experiment).
The table gives each centroid in **x, y** order in micrometres. The mask
stores pixels in **row, column** order. The transformation on the mask
maps its intrinsic coordinates into the experiment's `global` frame.
Invert it to go from a centroid back to the mask.

```python
import numpy as np
from spatialdata import read_zarr
from spatialdata.transformations import get_transformation
from xarray import DataTree

sdata = read_zarr("mouse-ileum.zarr")
table = sdata.tables["table"]
mask = sdata.labels["cell_labels"]
pixels = mask["scale0"]["image"] if isinstance(mask, DataTree) else mask

to_global = get_transformation(mask, to_coordinate_system="global")
to_pixels = to_global.inverse().to_affine_matrix(("x", "y"), ("x", "y"))
x_um, y_um = table.obsm["spatial"][0]
x, y, _ = to_pixels @ [x_um, y_um, 1]
column, row = np.floor([x, y]).astype(int)
if not (0 <= row < pixels.sizes["y"] and 0 <= column < pixels.sizes["x"]):
    raise ValueError("Centroid outside the cell mask")
label = pixels.isel(y=row, x=column).to_numpy().item()
print(row, column, label, table.obs["label_id"].iloc[0])
```

You should see `1353 1988 1 1`. Pixel centres on this grid start at
(0.5, 0.5), so rounding down selects the pixel containing the position.
Only the selected pixel's chunk needs to load from the store.

This example checks one landmark. A centroid can lie outside an irregular
cell. Use the [region and instance columns](tables.md#which-spatial-element-does-a-row-describe)
to identify the cell even when the centroid falls on another label.

## How a spatial element gets its units

An image can stay on its original pixel grid while a transformation describes
pixel size, orientation or placement. To list the frames available for the
tutorial's morphology image, run the following in the same session.

```python
image = sdata.images["morphology_focus"]
print(get_transformation(image, get_all=True))
```

The example maps both axes to micrometres with 0.2125 µm per pixel.
For a different dataset, check `list(sdata.images)` and choose an image
that was included in your read.

Two samples can both use `global` in micrometres and still have different
origins. Check a known landmark before overlaying samples. A shared frame
name alone cannot establish registration.

For another format, check **Coordinates and transformations** in the
[reader guide](../../readers/index.md). For example, [classic Visium](../../readers/visium.md#coordinates-and-transformations)
starts in full-resolution pixels. A matching original OME-TIFF with equal
X and Y pixel sizes can add a micrometre frame. [Visium HD](../../readers/visium_hd.md#coordinates-and-transformations)
uses the manufactured 2 µm grid for physical calibration.

Check the transformation in SpatialData when another viewer displays
pixels. [Raster units in other tools](saving.md#check-raster-units-in-other-tools)

## What table coordinates mean

For the same Xenium cell, check which position the table records.

```python
description = table.uns["spatialdata_io_positions"]["coordinates"]["spatial"]
print(description["position"], description["units"], description["frame"])
```

Expect `vendor cell centroid micrometer global`. Reader tables use
`obsm["spatial"]` for XY in micrometres. A [standalone AnnData export](legacy_anndata.md)
can also use that key for pixel positions.

- If the declaration has `frame_key`, look up the frame for each row in
  the named `obs` column. [Select one frame](legacy_anndata.md#choose-a-frame-for-spatial-analysis)
  before comparing distances. A table region identifies a target element.
  Several targets can share a frame.
- If `spatial` is missing, check the [native positions](tables.md#where-to-find-annotations-and-positions).
  A table can have pixels, grid positions or no coordinates at all.
  An aggregate with only some rows calibrated omits physical XY.

```{note}
Stored positions are snapshots. Changing a transformation on an image or shape
does not recalculate table arrays. Cell centres reported by a vendor can also
differ from centroids calculated from its polygons. Choose a definition that
fits the analysis. The [AnnData guide](legacy_anndata.md) shows how to select
one frame and export centroids after registration.
```
