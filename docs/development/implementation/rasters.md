# Implement raster and geometry outputs

(read-a-tiff-lazily)=
## Write a small mask reader

Try this in a [development checkout](../contributing.md#installing-dev-dependencies).
Run the blocks in order in one Python session. The example format has one
required file, `cells.tif`. The base level of its only series is an
uncompressed, top-left, uint16 YX segmentation. Zero means background.
There is no physical calibration. The only output is `cell_labels` in
`image_pixels`, so the reader needs no `elements` argument.

### Resolve the input

In a reader package these definitions belong in `_layout.py`. Use the
logical role in diagnostics even when a caller chooses a different file.
An explicit override must exist.

```python
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, reading
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile, DatasetRoot, PathPolicy

MASK = SourceIdentity("example", "cell_labels")


@dataclass(frozen=True, slots=True)
class MaskLayout:
    labels: ArtifactFile


def discover_layout(path: str | Path, *, cell_labels_file: str | Path | None, path_policy: PathPolicy) -> MaskLayout:
    root = DatasetRoot.open(path, path_policy=path_policy)
    if cell_labels_file is not None:
        return MaskLayout(root.caller_file(cell_labels_file))
    return MaskLayout(root.file("cells.tif"))
```

### Build the labels

In `_labels.py`, check the format using closed metadata. Passing `None`
as the series rejects ambiguity. Inspect base planes to check TIFF
orientation and compression before building the lazy array.

```python
from spatialdata.models import Labels2DModel
from spatialdata.transformations import Identity
from xarray import DataArray, DataTree

from spatialdata_io.readers._utils.image.options import RasterOptions
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level


def read_labels(path: ArtifactFile, raster: RasterOptions) -> DataArray | DataTree:
    metadata = inspect_tiff(path, include_base_planes=True)
    level = select_level(metadata, None, 0)
    grid = level.storage
    if grid.axes != ("Y", "X") or grid.dtype.name != "uint16":
        raise ReaderFormatError(f"Expected uint16 YX labels. Found {grid.axes} {grid.dtype}.")
    for plane in grid.planes:
        if plane.orientation not in (None, 1) or plane.compression != 1:
            raise ReaderFormatError(
                f"Expected top-left, uncompressed labels. Found orientation {plane.orientation} "
                f"and compression {plane.compression}."
            )
    chunks = raster.label_chunks()
    data = read_tiff(level, identity=MASK, row_target=grid.row_target(chunks)).data
    return Labels2DModel.parse(
        data,
        dims=("y", "x"),
        chunks=chunks,
        scale_factors=raster.label_scale_factors(data, element="cell_labels"),
        transformations={"image_pixels": Identity()},
    )
```

### Assemble the result

In `_reader.py`, validate raster options before discovery and record
provenance on the new object. Leave the format version unset for this
unversioned export.

```python
from collections.abc import Sequence
from typing import Literal

from spatialdata import SpatialData

from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.provenance import set_reader_provenance


def example(
    path: str | Path,
    *,
    cell_labels_file: str | Path | None = None,
    scale_factors: Sequence[int] | Literal["auto"] = DEFAULT_SCALE_FACTORS,
    chunks: int | tuple[int, int, int] = DEFAULT_CHUNKS,
    path_policy: Literal["strict", "relaxed"] = "strict",
) -> SpatialData:
    """Read an uncalibrated cell mask in native pixels."""
    if cell_labels_file is not None and not isinstance(cell_labels_file, (str, Path)):
        message = "cell_labels_file must be a string or Path."
        raise TypeError(message)
    raster = make_raster_options(scale_factors, chunks)
    with reading(MASK):
        layout = discover_layout(path, cell_labels_file=cell_labels_file, path_policy=path_policy)
    with reading(MASK, layout.labels):
        labels = read_labels(layout.labels, raster)
    result = SpatialData(labels={"cell_labels": labels})
    set_reader_provenance(result.attrs, reader="example")
    return result
```

### Check a crop

Only the test writes or computes pixels. Reading rows 2–3 and columns 3–4
should give `[67, 68]` and `[99, 100]`. Keep the source available through
computation or writing.

```python
from tempfile import TemporaryDirectory

import numpy as np
import tifffile
from dask.callbacks import Callback

with TemporaryDirectory() as directory:
    pixels = np.arange(32 * 32, dtype=np.uint16).reshape(32, 32)
    tifffile.imwrite(Path(directory) / "cells.tif", pixels, tile=(16, 16))
    tasks = []
    with Callback(pretask=lambda key, *_: tasks.append(key)):
        result = example(directory, chunks=(1, 16, 16), scale_factors=())
    assert not tasks
    mask = result.labels["cell_labels"]
    assert mask.dims == ("y", "x")
    assert result.coordinate_systems == ["image_pixels"]
    print(mask.data[2:4, 3:5].compute())
```

For a real export, add the [public docstring, exports and command](../readers.md#expose-document-and-verify-the-reader).
See `experimental/iss/_rasters.py` for a registered image and mask with
several lossless codecs, optional OME calibration and a linked table.

## Choose a raster source

Use modules under `spatialdata_io.readers._utils.image`. Keep decoding,
chunk graphs and file lifetimes there. The reader chooses the following
inputs and supplies the model with axes, channels, transforms and options.

| Source | How to read it |
| --- | --- |
| TIFF, OME-TIFF, BigTIFF or BTF | Inspect once with `tiff.metadata.inspect_tiff()`. Use `tiff.selection.select_level()` for a series and level. For vendor-defined physical pages, request `include_pages=True` and use `select_page()`. Pass the selection to `tiff.read.read_tiff()`. |
| PNG or JPEG | `png.read_png()` and `jpeg.read_jpeg()` defer decoding until computation. Document that even a crop decodes the whole frame. |
| Local Zarr directory or ZIP | Inspect the chosen array while its store is open. Build a `zarr.ZarrArraySource` and call `zarr.read_zarr()` for a lazy array in storage order. |

For inputs that accept all six image suffixes, call
`raster.image_format(path, parameter="fullres_image_file")` before resolving
links. It maps `.tif`, `.tiff`, `.btf`, `.png`, `.jpg` and `.jpeg` to
`"tiff"`, `"png"` or `"jpeg"`, ignoring case. Keep narrower format lists
and signature-based detection in the reader.

TIFF tasks reopen the source and read tiles or row bands. Pass the intended
row size via `row_target` where applicable, then set the output chunks on
the model. A compressed strip may require decoding the entire strip.
Zarr tasks reopen the store for one logical chunk. Bounded byte ranges
within ZIP shards require uncompressed, unencrypted archive members.

(read-channel-identity-from-the-acquisition)=
## Interpret axes and scale

- Validate a caller override with `axes.validate_data_axes()`. Use
  `axes.normalize_raster_axes()` or `cyx.normalize_cyx_image()` to place
  named axes in model order. Preserve singleton spatial dimensions.
  Never guess the channel axis from dimension sizes.
- For a planar image with both `data_axes` and optional `tiff_series`,
  `options.make_image_options()` validates the axes, series index and
  raster options together. Check product and format compatibility in the
  reader and use the returned `raster` for chunks and pyramid levels.
- Map each acquisition record to a plane. For OME, use the logical C axis,
  channel records and member mappings together. See `ome.ome_channel_names()`
  and `channels` for display names. Preserve measurement identity and
  intensity calibration separately when markers repeat.
- Keep a verified physical frame in micrometres as `global`. Otherwise name
  the pixel frame. Check declared spacing with `ome.ome_pixel_sizes_um()`
  and `ome.require_matching_pixel_sizes()` where applicable.
  [Coordinate systems](../../user-guide/spatialdata/coordinates.md)

(choose-tiff-pages-and-physical-coordinates)=
### Register grids

Pixel size converts distances. To place two grids in the same frame, verify
acquisition identity, orientation, origin, crop and transform direction.
Check an off-origin landmark. For a resized preview, use
`preview.validate_preview_grid()` with width, height pairs and a rounding
allowance justified by the producer. Use the declared scale for the transform.
[Visium previews](../../readers/visium.md#coordinates-and-transformations)

Check whether each stored level's origin denotes a voxel centre or an edge.
For example, [Pyxa](../../readers/pyxa.md) places the first centre at its
declared origin. SpatialData places that centre at intrinsic coordinate
0.5. The map is `origin + (u - 0.5) * spacing` on each axis. Test the first
and an off-origin centre on a cropped level with its own translation.

### Generate a pyramid from a stored level

Validate `scale_factors` and `chunks` with `options.make_raster_options()`.
Use `image_chunks()` and `image_scale_factors()` for images, or the label
methods shown above for masks. For volumes enable `allow_volume=True`
and request chunks with `volume=True`. Labels use only the spatial sizes.

Delegate resampling and generated coordinates to SpatialData. Check the
native grid (`scale0` for a pyramid), its coordinates and values, and the
requested levels after reopening. Keep fixes for odd-grid registration
and chunk-dependent coarse labels upstream.

## Polygonal outputs

Use `spatialdata_io.readers._utils.geometry.geojson.geojson_polygons()` for
supported GeoJSON polygons. Import the following operations from
`spatialdata_io.readers._utils.geometry.policy`.

1. Validate `invalid_geometries` with `validate_invalid_geometry_policy()`
   before I/O. The default is `"keep"`.
2. Check missing or empty geometries and [source ownership](tables.md#check-identities-before-filtering)
   before calling `invalid_geometry_mask()` on present, nonempty shapes.
3. Preserve topology for `"keep"`. For `"raise"`, call `raise_invalid_geometries()`
   with source IDs in mask order. For `"drop"`, define whether one part or
   the whole owner disappears. Apply the same decision to affected rows
   and targets before linkage. Never silently repair a polygon.

(lazy-rasters-derived-from-polygons)=
### Derive labels from polygons

Specify sampling position, plane, holes, disconnected
parts, edges and overlap rules. Finalize eligible owners before creating
lazy tile tasks. Test tile boundaries and a small cell that disappears
on a coarser grid. [Pyxa derived labels](../../readers/pyxa.md#derived-3d-labels)

## Verify a bounded image read

- Give channels and tiles distinct values. Compare a crop and a complete
  small fixture, including dtype, channels and transform. Test compressed
  and uncompressed sources, graph serialization and cleanup on failure.
- Measure source reads before and after rechunking. A single task can
  decode a full plane. Include a large single-strip TIFF and check the
  last row where direct reads matter.
- For derived rasters, measure construction memory too. Two distant bins
  expose accidental allocation of the intervening grid. Check a dense
  selection as well. [Measuring performance](../testing.md#measure-performance-changes)
- Exercise all three geometry policies with distinct valid and invalid
  IDs. Compare surviving shapes and table rows and check a registered vertex.
