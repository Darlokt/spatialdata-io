# Implement raster and geometry outputs

## Read a TIFF lazily

This example creates a small TIFF with a known pixel at row 2, column 3.
Run it in a development environment. The temporary directory must remain
available until the crop has been read.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

from spatialdata_io.readers._utils.errors import ReaderErrorContext
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level
from spatialdata_io.readers._utils.paths.artifacts import DatasetRoot

with TemporaryDirectory() as directory:
    pixels = np.arange(32 * 32, dtype=np.uint16).reshape(32, 32)
    tifffile.imwrite(Path(directory) / "image.tif", pixels, tile=(16, 16))
    context = ReaderErrorContext("example", "image")
    root = DatasetRoot.open(directory, context=context, path_policy="strict")
    path = root.file("image.tif", context=context)
    metadata = inspect_tiff(path, context=context)
    selection = select_level(metadata, 0, 0, context=context)
    raster = read_tiff(selection, context=context)
    print(raster.data[2:4, 3:5].compute())
```

The two rows are `[67, 68]` and `[99, 100]`. In a reader, pass the
validated file from [layout discovery](../readers.md#implement-one-path-from-layout-to-result)
and keep the pixels lazy. Only the example computes a crop.

The raster retains the selection for interpreting its axes and channels.
Only storage facts and paths enter the pixel graph. Each task opens and closes its own TIFF. A selection confined
to one tile of a local YX or interleaved YXS plane can use tifffile's segment
decoder directly. Sparse tiles and more complex layouts use the TIFF Zarr
store. Native tile or strip
alignment lets Dask cull unneeded reads. Apply requested rechunking after
forming the native graph. `image.png.read_png()` and `image.jpeg.read_jpeg()` defer
whole-frame decoding. Raster construction runs zero pixel tasks.

## Read a local Zarr array

Build a `ZarrArraySource` from the selected array's
metadata while its store is open. Supply a directory `DatasetRoot` or a ZIP
`ArtifactFile`. Missing chunks use fill values. Broken directory links and
wrong file kinds fail when requested. Pass it to `image.zarr.read_zarr()` to build a
lazy array in storage order. Each task reopens its directory or ZIP store to
read one logical chunk. For a sharded array this is an inner chunk. Bounded
byte-range reads from ZIP shards require uncompressed, unencrypted archive
members.

## Interpret axes and scale

The reader selects axes, channel identity, series, level, model options and
transformations from format evidence or explicit user options. Use
`image.axes.normalize_raster_axes()` or `image.cyx.normalize_cyx_image()` where the
layout fits their validated selection and axis contracts. Use named axes
for singleton removal. Keep open handles out of results and lazy graphs.
Preserve the native coordinate meaning and provide `global` in micrometres
when verified calibration establishes it. Document the pixel frame otherwise,
along with origin, orientation and any registration assumptions.
[Coordinate systems](../../user-guide/spatialdata/coordinates.md)

For a scaled preview, use `image.preview.validate_preview_grid()` with the
reference and preview sizes in width, height order. The reader chooses the
scale and rounding allowance. Both [Visium](../../readers/visium.md#coordinates-and-transformations)
and [Visium HD](../../readers/visium_hd.md) compare against the original when
available. With two previews alone, they allow for rounding in both images.
Use the declared factors for the transforms.

### Read channel identity from the acquisition

For a linked OME series, inspect the entry TIFF once. Use its logical C axis,
ordered OME channel records and plane-to-file mappings together. Shared
inspection checks source Channel IDs before model normalization, verifies
declared member UUIDs and compares physical sample and segment layouts
at each level. Equal tile areas do not establish equal pixel order. Preserve
each recorded channel and verify that the count agrees with the data. Use the
shared OME convention for missing or duplicate display names when stable OME
IDs are available. A vendor guide may illustrate a two- or four-stain panel.
Those examples belong in documentation and fixtures. Deriving an accepted
channel list from them would reject a different panel with valid metadata.
For a format with a separate acquisition manifest, establish how its channel
records map to physical planes and check that mapping at the reader boundary.

Treat focused 2D imagery and an acquired 3D stack as distinct products.
Each product supplies its own channels, stored levels and calibration.
Document which axes change between levels and what omitting a product means.
Test an unfamiliar set of channel names, a changed order and distinct pixel
values in each channel. A label-only check cannot detect a swapped pixel
plane. [Atera morphology](../../readers/atera.md#coordinates-and-transformations)

### Choose TIFF pages and physical coordinates

A TIFF series groups arrays by storage properties. Some instruments also assign
individual TIFF image file directories (IFDs) roles such as acquisition band,
thumbnail, slide label or overview. Request page metadata from `inspect_tiff()`
only for formats that need it. The vendor reader interprets the page descriptions,
selects each IFD with `select_page(metadata, index, context=context)` from
`image.tiff.selection` and passes it to `read_tiff(selection, context=context)`. Equal shape and dtype
alone cannot establish page identity.
[PhenoCycler example](../../readers/phenocycler.md)

Carry acquisition channel identity, a display name, stored dtype and signal
calibration separately when the source distinguishes them. A repeated target
can represent several measurements. An intensity scale describes stored pixel
values. Applying it is a numerical conversion that needs an explicit output
contract. Retain the format fields used to interpret measurements in
writeable metadata and exercise a Zarr round trip. Exporting complete XML or
sidecar objects can also export operator names, paths and hostnames.

Before pairing alternate encodings of one acquisition, compare the ordered
measurements as well as the spatial grid. For example, two channels can have
the same marker and optical band but different reagent barcodes. Compare
optional identifiers wherever both sources declare them. Test both a conflict
and an older export that omits the identifier.

Pixel size converts distances within one grid. Registration places two grids
in the same frame. For a multi-region scan, verify slide identity, units,
origins and the direction of the coordinate axes before composing scale and
translation. For a regional cell table, verify the mapping from the image
grid to the grid used to report cell positions. Test an off-origin landmark
or pixel centre. A filename match, equal dimensions or an integer size ratio
alone leaves the origin and crop undetermined.
[CODEX calibration](../../readers/codex.md#calibration-and-registration)

For previews resized from the same image, check height and width against the
declared scale and the producer's rounding or padding convention. This works
in pixels even when physical spacing is unknown. If an export includes both a
registration matrix and positions generated from it, compare their coordinates
at source landmarks. An internally invertible matrix can belong to a different
acquisition. [Visium HD](../../readers/visium_hd.md)

When a pyramid declares a transform per level, use each selected level's own
registration. Establish whether the declared origin refers to a voxel centre
or an outer edge.
For example, Pyxa places the centre at index zero at its declared origin.
SpatialData places that centre at intrinsic coordinate 0.5. Along each axis
the transform is therefore `origin + (u - 0.5) * spacing` for intrinsic
coordinate `u`. Check the first centre and an off-origin centre on a cropped
level with its own translation.

### Generate a pyramid from a stored level

Select the native grid and its transformation first. Pass the factors returned
by `RasterOptions.image_scale_factors()` or `RasterOptions.label_scale_factors()`
to the SpatialData model. Use the same `RasterOptions` to get image and label
chunks, including Z for a volume. Generic accepts volume chunk sizes only for
axes containing Z. It checks rank before the shared planar projection.
SpatialData owns resampling and the generated level coordinates. Test
that `scale0` retains the source channels, values and calibration, and that
the requested levels survive a Zarr round trip.

## Polygonal outputs

Polygonal readers share the `invalid_geometries` policy through `geometry`.
Validate structural requirements, such as present, nonempty geometry,
before checking validity. `"keep"` preserves the source topology by default,
`"raise"` reports invalid status and identifiers, and `"drop"` removes
entities as documented by each reader. Apply drops consistently to all
affected products before table linkage.

When deriving voxel labels from outlines, specify the sampling position,
which source plane contains it, how holes and disconnected components are
handled, and what happens on an edge or where cells overlap. Check those
choices against the original polygons at known voxel centres. Include a cell
small enough to disappear at a coarser level. [Pyxa derived labels](../../readers/pyxa.md#derived-3d-labels)

### Lazy rasters derived from polygons

Pyxa prepares label tiles during one batch scan of the segmentation. Shapes
requested in the same call share that scan. Check cell and plane identities
throughout the source. When dropping invalid cells, defer label eligibility
until the entire scan has identified affected cells.

Keep the selected grid's candidate geometry in memory at source precision.
Store immutable candidate groups that tile tasks can share, and ensure each
task receives only the groups it needs. Test graph serialization, sampling at
tile boundaries, and store reopening after the original source goes offline.
Measure graph size and memory during construction and writing so lazy voxel
computation does not obscure the cost of retaining geometry.
[Pyxa derived labels](../../readers/pyxa.md#derived-3d-labels)

## Verify a bounded image read

Use a deterministic tiled TIFF with distinct values in at least two channels
and several spatial tiles. Assert axes, dtype, channel order and the transform
before computing a selection. Count executed pixel tasks during construction,
then compare one off-origin crop with independently known pixels. Test the
full array on a small fixture to catch swapped axes that a single crop can
miss. Include a large uncompressed contiguous plane written as a single strip.
A Dask graph may execute just one task while reading the entire plane for one
pixel. Measure the source selection or bytes read, before and after output
rechunking. Also check opposite file byte order and the last row or plane when
a reader relies on direct byte reads.

For labels built from sparse positions, also measure memory at construction.
Wrapping an eagerly allocated NumPy grid in Dask executes zero pixel tasks.
A fixture with two occupied bins far apart can distinguish an index of those
bins from a materialized slide-sized raster. Also measure a dense filtered
selection and a complete raw grid. Sorting or indexing every selected row
can dominate construction memory on those inputs.

For polygons, include a valid object and an invalid object with distinct
source IDs. Exercise the three policy settings and check the surviving IDs in
both shapes and table. If a geometry uses native pixel coordinates, check a
known vertex in its registered frame. [Testing readers](../testing.md)
