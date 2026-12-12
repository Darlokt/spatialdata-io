# Choose image chunks and pyramid levels

Use `chunks` to choose how much data a viewer or spatial query reads at a time.
Use `scale_factors` to add lower-resolution levels for viewing a whole slide.
Both options apply when converting the source. Write the result to Zarr to reuse
that layout across sessions.

For example, given a Xenium output directory called `run`, create two additional
pyramid levels and store image channels separately in 512 × 512 pixel tiles:

```bash
python -m spatialdata_io xenium --input run --output run.zarr \
  --scale-factors 2 --scale-factors 2 \
  --chunks 1 --chunks 512 --chunks 512
```

In Python the same options are `scale_factors=(2, 2)` and `chunks=(1, 512, 512)`.
Each factor of two halves the size of the preceding level along the spatial axes.

For [Pyxa](../readers/pyxa.md), select `mosaic_image` or `cell_labels` with
`elements`. Each defaults to native level 0. Use `image_level` to refine the
image selection. The image keeps the selected level's voxel spacing and origin.
Use `label_level` to derive cell labels on an independently selected native grid.

For Atera, select `morphology_focus` or `morphology_3d` with `elements`.
Use `morphology_focus_level` and `morphology_3d_level` to select their
stored XY resolutions independently, starting at zero. The stack
retains every Z plane at each stored level.
[Atera image selections](../readers/atera.md#coordinates-and-transformations)

For either Atera or Pyxa, add `scale_factors=(2, 2)` to return a pyramid for
each selected image and mask. On the CLI use `--scale-factors 2 --scale-factors 2`.
The selected native resolution becomes `scale0`. The two additional
levels have one half and one quarter of its size along each spatial axis,
rounded down. This includes Z for generated volumes. A factor must leave at
least one voxel on every spatial axis of every selected raster. For example,
a five-plane native stack can generate levels of depth two and one.

```{warning}
With SpatialData 0.8.0, generated image levels can place averaged pixels
incorrectly when downsampling trims an axis. Use a single native level for
precise overlays on such grids.
```

## Choose chunk sizes

| Raster | Default chunk shape | Axis order |
| --- | --- | --- |
| 2D image | `(1, 1024, 1024)` | channel, y, x |
| 2D labels | `(1024, 1024)` | y, x |
| 3D image | `(1, 8, 256, 256)` | channel, z, y, x |
| 3D labels | `(8, 256, 256)` | z, y, x |

One positive integer sets the same size on all axes. Dataset readers accept
`(c, y, x)` sizes. Atera and Pyxa also accept `(c, z, y, x)`. With three
sizes their volumes use the default depth of eight Z planes per chunk. Planar rasters omit Z,
and labels omit C. The [generic reader](../readers/generic.md) accepts sizes
in the canonical axis order or a mapping keyed by axis name. The same chunk
sizes apply at every generated level, up to the level's extent.

On the CLI, repeat `--chunks` to give the sizes in axis order. For example,
`--chunks 1 --chunks 4 --chunks 512 --chunks 512` uses four-plane 512 × 512
tiles for Atera or Pyxa volumes.

Smaller spatial chunks can help if you repeatedly read small windows. A single
channel per chunk lets you read a channel independently. The original file's
encoding still determines how much data each read decodes. A TIFF can supply
tiles or full-width strips. PNG and JPEG require decoding the whole frame.

## Choose resolutions

The default `scale_factors="auto"` sizes the pyramid from the output chunks.
Use `scale_factors=()` in Python or `--scale-factors none` on the CLI for one
scale. Pass explicit integer factors of at least two to apply each factor to
all spatial axes.

In automatic mode, SpatialData halves each
spatial axis whose length exceeds 1.5 times its corresponding chunk size,
rounding the new length down. The pyramid stops once all spatial axes fit
within that threshold. For example, with 512 × 512 chunks, a 4096 × 600 image
gets levels of 2048 × 600, 1024 × 600 and 512 × 600. Channels keep their
resolution throughout. If no axis exceeds its threshold, the result is
single-scale.

The rule uses output chunk sizes along Y and X for 2D rasters and Z, Y and X
for 3D rasters. Images and labels that support pyramid generation get the same
level shapes when they share a spatial grid and output chunk sizes. Native
level selections can give the image and labels different starting grids.

Generated image levels use averaging and label levels use nearest
neighbour, preserving label IDs.

```{important}
Automatic sizing keeps 64-bit labels single-scale to preserve their IDs.
[ISS](../readers/iss.md) and [Steinbock](../readers/steinbock.md) also keep the
paired image single-scale so the rasters share a grid at every level. Steinbock
image-only reads use the image grid independently. Explicit
factors for 64-bit labels raise an error.
```

For classic Visium and Visium HD, the factors apply to the full-resolution
tissue image. Space Ranger hires and lowres images are separate single-scale
elements.
For ISS and generic TIFF images, the output chunk size along the physical
row axis also limits whole-row reads. A compressed strip remains indivisible.

For generic TIFF and DBiT inputs, `tiff_level` selects a resolution already
stored in the TIFF. Any generated levels start from that selection.
[DBiT](../readers/dbit.md) gives each stored series and level a distinct
pixel frame. A generated pyramid keeps the selected native frame.

Reading a dataset and constructing its pyramids leave the pixels lazy. Keep the
source files in place until you compute the data or finish writing the store.

### Select the base array

A raster with generated levels returns a `DataTree` whose `scale0` contains
the selected source resolution. A single-scale raster returns a `DataArray`.
Use the base array for native pixel or voxel indices. For example, with
`region` from the Pyxa reader:

```python
from xarray import DataTree

labels = region.labels["cell_labels"]
if isinstance(labels, DataTree):
    labels = labels["scale0"].to_dataset()["image"]

window = labels.isel(z=0, y=slice(0, 128), x=slice(0, 128)).to_numpy()
```
