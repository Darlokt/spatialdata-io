# Choose image chunks and pyramid levels

Use `chunks` to choose how much data a viewer or spatial query reads at a time.
Use `scale_factors` to add lower-resolution levels for viewing a whole slide.
Both options apply when converting the source. Write the result to Zarr to reuse
that layout across sessions.

| Goal | Python | CLI |
| --- | --- | --- |
| Let the reader choose levels for viewing | `scale_factors="auto"` | Omit `--scale-factors` |
| Keep just the selected source resolution | `scale_factors=()` | `--scale-factors none` |
| Add half- and quarter-resolution levels | `scale_factors=(2, 2)` | `--scale-factors 2 --scale-factors 2` |
| Store one image channel per 512 × 512 tile | `chunks=(1, 512, 512)` | `--chunks 1 --chunks 512 --chunks 512` |

Choose a single scale for measurements if you only need the native data.
For interactive viewing, start with automatic levels and adjust the chunks
for the size of the areas you read most often. Check free space for the
output and any intermediate files. The [CLI encoding options](../../reference/cli.md#output-encoding)
control compression on disk.

## Select the base array

Use the native grid for quantitative label lookups, measurements and precise
overlays. A single-scale raster is an xarray `DataArray`. A multiscale
raster is a `DataTree`, with the selected source resolution at `scale0`.
The same pattern works for images and labels.

```python
from spatialdata import read_zarr
from xarray import DataTree

sdata = read_zarr("mouse-ileum.zarr")
mask = sdata.labels["cell_labels"]
pixels = mask["scale0"]["image"] if isinstance(mask, DataTree) else mask
window = pixels.isel(y=slice(1300, 1400), x=slice(1900, 2000)).to_numpy()
print(window.shape)
```

This reads a 100 × 100 window from the [first tutorial store](../../getting-started/first-conversion.md).
For a volume, also select a plane with `z=0`. For an image, use `c=0` to
select the first channel.

```{warning}
Coarser levels are useful for display. A small object can disappear when
sampling a label image. Coarse labels can depend on chunk size, and trimming an odd-sized
image can shift an overlay. Use the base array for analysis.
```

### Estimate image size

[Select the base array](#select-the-base-array) of your image or mask as
`pixels`. Inspect `pixels.sizes`, `pixels.dtype` and `pixels.chunks` to see
the grid, pixel type and chunks without loading the full array.
Use `pixels.nbytes / 2**30` for the uncompressed size of that level in GiB.

For example, one 20,000 × 20,000 plane of 16-bit integers takes 800 MB.
Four channels take 3.2 GB. Peak memory depends on how many chunks and
temporary arrays the operation needs at once.

## Check raster calibration

Before measuring a distance, inspect the transformations on the image
or mask. This works even if you imported no tables. For the
[Xenium tutorial store](../../getting-started/first-conversion.md#write-and-reopen-the-experiment),
check the focus image.

```python
from spatialdata import read_zarr
from spatialdata.transformations import get_transformation

stored = read_zarr("mouse-ileum.zarr")
image = stored.images["morphology_focus"]
transforms = get_transformation(image, get_all=True)
print(transforms)
```

The `global` transform scales both X and Y by 0.2125 µm per pixel.
For your own store, replace the path and image key or select a mask from
`stored.labels`. Check the units under **Coordinates and transformations**
in the [reader guide](../../readers/index.md). A frame called `global` alone
does not establish the units or a shared origin across samples.

To go from physical coordinates back to a mask pixel,
[locate a cell in its mask](../../getting-started/first-conversion.md#locate-a-cell-in-its-mask).
See SpatialData's [transformation tutorial](https://spatialdata.scverse.org/en/stable/tutorials/notebooks/notebooks/examples/transformations.html)
for more on aligning elements.

## Choose chunk sizes

| Raster | Default chunk shape | Axis order |
| --- | --- | --- |
| 2D image | `(1, 1024, 1024)` | channel, y, x |
| 2D labels | `(1024, 1024)` | y, x |
| 3D image | `(1, 8, 256, 256)` | channel, z, y, x |
| 3D labels | `(8, 256, 256)` | z, y, x |

One positive integer sets the same size on all axes. Dataset readers accept
`(c, y, x)` sizes. Atera, Pyxa and [Generic](../../readers/generic.md) also accept `(c, z, y, x)`. With three
sizes their volumes use the default depth of eight Z planes per chunk. Planar rasters omit Z,
and labels omit C. Generic requires a volume for four sizes. The same chunk
sizes apply at every generated level, up to the level's extent.

On the CLI, repeat `--chunks` to give the sizes in axis order. For example,
`--chunks 1 --chunks 4 --chunks 512 --chunks 512` uses four-plane 512 × 512
tiles for Atera, Pyxa or Generic volumes.

Smaller spatial chunks can help if you repeatedly read small windows. A single
channel per chunk lets you read a channel independently. The original file's
encoding still determines how much data each read decodes. A TIFF can supply
tiles or full-width strips. A compressed strip must be
decoded together. PNG and JPEG require decoding the whole frame.

## Choose resolutions

The default `scale_factors="auto"` sizes the pyramid from the output chunks.
Use `scale_factors=()` in Python or `--scale-factors none` on the CLI for one
scale. Pass explicit integer factors of at least two to apply each factor to
all spatial axes.

For example, convert the [extracted Xenium sample](../../getting-started/first-conversion.md#get-the-experiment)
to a new store with 512 × 512 tiles and two extra levels. Keep the
original files available until writing finishes.

```bash
python -m spatialdata_io xenium --input mouse-ileum --output pyramid.zarr \
  --scale-factors 2 --scale-factors 2 \
  --chunks 1 --chunks 512 --chunks 512
```

Open `pyramid.zarr` in the [window example](#select-the-base-array).
The new store has `scale0`, `scale1` and `scale2`. Each factor of two
halves the preceding level along the spatial axes, rounding down.

:::{dropdown} Predict the number of automatic levels

SpatialData halves each spatial axis longer than 1.5 times its chunk size.
It rounds down and repeats until every axis fits the threshold. For example,
with 512 × 512 chunks a 4096 × 600 image gets levels of 2048 × 600,
1024 × 600 and 512 × 600. Channels keep their resolution.
For volumes this rule applies to Z as well.
:::

Generated image levels average intensities. Generated labels sample
a nearest neighbour. An explicit factor must leave at least one pixel or
voxel on every spatial axis of each selected raster, including Z. For
example, reducing a five-plane stack by two twice produces depths of
two and then one.

```{important}
Automatic sizing keeps 64-bit labels single-scale to preserve their IDs.
[ISS](../../readers/iss.md) and [Steinbock](../../readers/steinbock.md) also keep the
paired image single-scale so the rasters share a grid at every level. Steinbock
image-only reads use the image grid independently. Explicit
factors for 64-bit labels raise an error.
```

## Choose a resolution stored in the input

Some readers let you start from a lower resolution already in the source.
Any generated pyramid starts from the level you select.

| Reader | How to select a native level |
| --- | --- |
| [Atera](../../readers/atera.md#coordinates-and-transformations) | Use `morphology_focus_level` or `morphology_3d_level` for the corresponding image. Stored levels change XY resolution and keep all Z planes. |
| [Pyxa](../../readers/pyxa.md) | Use `image_level` for the mosaic and `label_level` for the grid used to derive labels. Both start at level 0 and can be set independently. |
| [Generic](../../readers/generic.md) and [DBiT](../../readers/dbit.md) | Use `tiff_level` for a stored TIFF resolution. DBiT assigns each series and level a distinct pixel frame. |
| [Visium](../../readers/visium.md) and [Visium HD](../../readers/visium_hd.md) | Space Ranger hires and lowres images are separate single-scale elements. Pyramid factors apply to the full-resolution tissue image. |
