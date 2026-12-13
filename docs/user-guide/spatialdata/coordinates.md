# Coordinate systems and calibration

An image pixel, a transcript location and a cell centroid can all be described by
a pair of numbers. To overlay them or measure a distance you also need their
**units**, the **coordinate frame**, and **what the position represents**. A
reader can often establish these from the experiment, but the available evidence
differs by technology.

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

```{warning}
A calibrated sample commonly uses a frame called `global` in micrometres.
The frame name alone establishes neither its units nor a common origin with
another dataset. Several samples can each start at (0, 0). Separate samples,
cores, ROIs or image stacks retain independent frames unless there is evidence
for their registration.
```

A SpatialData 0.8 Zarr store preserves the numeric image transformation.
Its multiscale axis metadata alone does not identify which frames use
micrometres. For physical measurements, use the calibration documented for
the reader and frame. [SpatialData unit support](https://github.com/scverse/spatialdata/issues/120)

| Source | Interpretation |
| --- | --- |
| [Classic Visium](../../readers/visium.md#coordinates-and-transformations) | Spots and images share the full-resolution pixel frame. A matching original OME-TIFF with equal X and Y pixel sizes adds a micrometre frame for the spots and images. |
| [Visium HD](../../readers/visium_hd.md) | The manufactured 2 µm grid establishes the slide's physical frame. |
| [Atera](../../readers/atera.md) | The ROI uses `global` in µm. The 3D morphology volume has an independent frame because its Z offset relative to transcripts is unknown. |
| [Pyxa](../../readers/pyxa.md) | The mosaic and segmentation use different native grids. Their transformations map to global µm. Cell depth is in `obs["Z_um"]`. |
| [Xenium](../../readers/xenium.md) | Vendor cell centroids and transcripts use micrometres. Morphology pixels map into the same frame. |
| [Curio Seeker](../../readers/curio.md) | `spot_circles` and `spatial_pixels` preserve native XY. The approximate 0.647 µm/pixel scale maps the circles to `global` and gives `spatial` in micrometres. |
| [DBiT](../../readers/dbit.md) | Grid centres use X=B and Y=A. Image pixels stay separate unless `image_alignment="grid_extent"` explicitly maps the full grid to the selected image. |
| [Stereo-seq](../../readers/stereoseq.md) | Chip pitch maps native grid references to micrometres. Image-only reads without a matching pitch use pixels. |
| [PhenoCycler](../../readers/phenocycler.md) | Calibrated QPTIFF pixels map to micrometres. A shared slide frame also requires matching slide identity and stage positions. |
| [CODEX](../../readers/codex.md) | Cell calibration, image registration and the table target are independent. Registered images can retain circle linkage. |
| [CosMx](../../readers/cosmx.md) | A standalone table keeps local and global pixel centres. Points and rasters require FOV placement. Supply `pixel_size_um` for micrometres. |
| [MERSCOPE](../../readers/merscope.md) | Transcripts and boundaries use micrometres. Registering the mosaic also requires its micron-to-mosaic transform. |
| [seqFISH](../../readers/seqfish.md) | One ROI uses `global` in µm. Multiple ROIs use independent `roi_<discriminator>` frames. Raster XY shifts by −0.5 before scaling. Pixel-index boundaries scale directly. |
| [MACSima](../../readers/macsima.md) | Registered images map pixel centres to micrometres in `global` or an independent `region_001`-style frame. Stage positions do not translate the local grid. |
| [MCMICRO](../../readers/mcmicro.md) and [Steinbock](../../readers/steinbock.md) | MCMICRO uses registration spacing for native corrected images and local core grids. Steinbock checks acquisition metadata and selected OME sizes. Omitting a product can remove calibration evidence. Their zero-based regionprops centroids map as `(source_xy + 0.5) * spacing_xy_um`. |
| [ISS](../../readers/iss.md) | Complete OME spacing on either selected raster calibrates the registered grid. An imported table embedding retains unknown units. |
| [Generic images and GeoJSON](../../readers/generic.md) | Supply an explicit frame on every call. Complete OME spacing on the selected base series can calibrate an image. An uncalibrated image uses pixels and GeoJSON retains source units, even if the chosen frame is called `global`. |

Where a reader uses optional OME calibration, it needs positive spacing on every
retained spatial axis. For example, XY spacing alone leaves a generic 3D image
in pixels. The reader guide lists the supported units and what happens when
metadata is missing or conflicting. Morphology annotations such as area and
axis length keep their documented source units.

## What table coordinates mean

When present, the reader’s `table.obsm["spatial"]` contains finite float64
`(x, y)` positions in micrometres. Where calibration or a known frame is missing,
use the documented native coordinates. These may be `spatial_pixels`,
`spatial_grid`, an original embedding under `spatial_source`, or columns in
`obs`. Some products contain no positions.

A [standalone legacy export](legacy_anndata.md) can also use `spatial` for
pixel XY. Check the position declaration before measuring distances.

For a table with declared positions, inspect `table.uns["spatialdata_io_positions"]`.
Its `coordinates` mapping describes the axes, units and meaning of each declared
embedding and the calibration for physical positions. A scalar `frame` identifies
one frame. A `frame_key` names a categorical column in `table.obs` giving the
frame of each row. A linkage region names a target element. Several regions
can share a frame. An aggregate table containing calibrated and uncalibrated
samples retains native positions for all rows and omits canonical `spatial`.

```{note}
Stored positions are snapshots. Changing a transformation on an image or shape
does not recalculate table arrays. Cell centres reported by a vendor can also
differ from centroids calculated from its polygons. Choose a definition that
fits the analysis. The [AnnData guide](legacy_anndata.md) shows how to select
one frame and export centroids after registration.
```
