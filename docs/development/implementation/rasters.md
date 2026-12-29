# Implement raster and geometry outputs

Use the [mask example](#write-a-small-mask-reader) to follow a TIFF from
discovery to a lazy SpatialData element. For an existing reader, jump to
[choosing a decoder](#choose-a-raster-source), [placing the grid](#interpret-axes-and-scale),
[handling invalid polygons](#polygonal-outputs) or [testing a crop](#verify-a-bounded-image-read).

## Write a small mask reader

Run the four blocks in order in a [development checkout](../contributing.md#installing-dev-dependencies).
The example export contains `cells.tif`, a single-series TIFF. Its base
level must hold top-left, uncompressed uint16 YX labels with zero as
background. Without calibration the frame is `image_pixels`. The only
output is `cell_labels`, so the reader needs no `elements` argument.

### Resolve the input

In `_layout.py`, distinguish a [caller override from a dataset entry](contracts.md#choose-the-owner-of-a-path).
Both branches require a file. The same logical role identifies either
file in diagnostics.

```python
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from spatialdata_io.readers._utils.errors import (
    ReaderFormatError,
    SourceIdentity,
    reading,
)
from spatialdata_io.readers._utils.paths.artifacts import (
    ArtifactFile,
    DatasetRoot,
    PathPolicy,
)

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

In `_labels.py`, inspect the metadata once. `select_level(metadata, None, 0)`
requires an unambiguous series and selects its base level. Request the
logical planes to check every plane's orientation and compression.
Use the intended chunk size along the stored row axis to plan reads.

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
    level.require_top_left()
    for plane in grid.planes:
        if plane.compression != 1:
            raise ReaderFormatError(f"Expected uncompressed labels. Found compression {plane.compression}.")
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
        layout = discover_layout(
            path,
            cell_labels_file=cell_labels_file,
            path_policy=path_policy,
        )
    with reading(MASK, layout.labels):
        labels = read_labels(layout.labels, raster)
    result = SpatialData(labels={"cell_labels": labels})
    set_reader_provenance(result.attrs, reader="example")
    return result
```

### Check a crop

Record Dask tasks during construction. Then compute rows 2–3 and columns
3–4 while the source still exists. The first value should be
`2 * 32 + 3 = 67`.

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
    assert mask.dtype == np.uint16
    crop = mask.data[2:4, 3:5].compute()
    np.testing.assert_array_equal(crop, [[67, 68], [99, 100]])
    print(crop)
```

The callback checks scheduling. To catch direct eager reads or
unnecessary decoding, [measure source reads](#verify-a-bounded-image-read).
For a real export, add the [public docstring, exports and command](../readers.md#expose-document-and-verify-the-reader).
For an example with several channels, follow `align_planes()` and
`make_images()` in `readers/macsima/_images.py`. They place the selected
OME-TIFF planes on one grid and fill any gaps before stacking the channels.

## Choose a raster source

Use `spatialdata_io.readers._utils.image` for decoding and chunk graphs.
The reader selects the data and supplies axes, channels, transforms and
model options. Keep only validated paths and immutable selections in
deferred work. Each task opens and closes its resources even on failure.
The [raster implementation notes](https://github.com/scverse/spatialdata-io/blob/main/src/spatialdata_io/readers/_utils/image/README.md)
explain how storage layout determines the work done for a crop.

If the format accepts all six suffixes, call
`raster.image_format(path, parameter="fullres_image_file")` before
resolving links. It recognizes `.tif`, `.tiff`, `.btf`, `.png`, `.jpg`
and `.jpeg` regardless of case. Keep narrower lists in the reader.

### Select TIFF planes

For TIFF, OME-TIFF, BigTIFF and BTF, call `tiff.metadata.inspect_tiff()`
once. For signature-based detection, `inspect_tiff_if_recognized()`
returns `None` for an unrelated signature and propagates errors from
recognized TIFFs.

| Selection | Metadata and operation |
| --- | --- |
| Logical series and stored resolution | Validate caller indices with `tiff.selection.validate_tiff_index()`. Pass zero-based indices to `select_level()`. |
| Per-plane declarations at base resolution | Request `include_base_planes=True`. Follow logical plane order even when planes span several files. |
| Physical top-level page specified by the format | Request `include_pages=True` and use `select_page()`. Physical page numbers can differ from logical plane indices. |

Pass the selection to `tiff.read.read_tiff()`. It reads tiles or row
bands. A compressed strip can require decoding the entire strip even
with a smaller `row_target`. Set output chunks on the model separately.

### Read a PNG, JPEG or Zarr array

`png.read_png()` and `jpeg.read_jpeg()` delay decoding until computation.
Document that a crop decodes the whole frame.

For local Zarr, inspect the array, build `zarr.ZarrArraySource` and close
the store. Supply a directory `DatasetRoot` or ZIP `ArtifactFile`, the
array key, format version (2 or 3), shape, logical chunk sizes and dtype
in storage order. For sharded arrays use the inner chunk sizes.

`zarr.read_zarr(source, identity=...)` requests one logical chunk per task.
Bounded byte ranges inside ZIP shards require uncompressed, unencrypted
members. Absent chunks use the declared fill value. A missing v2 chunk
with null fill fails when selected. A dangling link always fails.

## Interpret axes and scale

1. **Validate overrides before discovery.** For planar images with
   `data_axes` and `tiff_series`, `options.make_image_options()` checks
   both and returns output settings in `.raster`. Otherwise use
   `axes.validate_data_axes()` for an axis override. Check the actual
   rank and series bounds against the inspected source.
2. **Place named axes in model order.** Use `axes.normalize_raster_axes()`
   for custom targets. For planar images `cyx.normalize_cyx_image()`
   converts S to C, adds a missing C and removes only singleton axes
   outside CYX. Preserve singleton X and Y. Never infer C from sizes.
3. **Match channels to measurements.** Declared RGB(A) samples get
   `r, g, b` or `r, g, b, a`. Use `ome.ome_channel_names()` only for
   the corresponding channel or samples axis. Reinterpreting Z as C
   gives positional names.
   Keep the acquisition identity and intensity calibration of repeated
   markers separate from their display names.

### Register grids

Use `ome.ome_pixel_sizes_um()` and `ome.require_matching_pixel_sizes()`
where applicable. Spacing converts distances. To place two grids in the
same [coordinate system](https://spatialdata.scverse.org/en/stable/tutorials/notebooks/notebooks/examples/transformations.html),
verify acquisition identity, orientation, origin, crop and transform
direction. Use `global` for a verified shared frame in micrometres.
Name uncalibrated pixel frames and keep independent acquisitions distinct.

For [Visium previews](../../readers/visium.md#coordinates-and-transformations),
pass `(width, height)` and the declared full-resolution-to-preview scale
to `preview.validate_preview_grid(shape, scale, reference=...)`. With a
full-resolution `PreviewReference`, the tolerance is one preview pixel
per axis. A previously validated preview contributes another
`scale / reference.scale` pixels per axis. Use the declared scale for
registration even at the rounding limit.

Check whether each stored level's origin denotes a voxel centre or an edge.
For example, [Pyxa](../../readers/pyxa.md) places the first centre at its
declared origin. SpatialData places that centre at intrinsic coordinate
0.5. The map is `origin + (u - 0.5) * spacing` on each axis. Test the first
and an off-origin centre on a cropped level with its own translation.

### Generate a pyramid from a stored level

Validate `scale_factors` and `chunks` with `options.make_raster_options()`.
Pair `image_chunks()` with `image_scale_factors()` for images and use
the label methods from the example for masks. Labels use only the spatial
chunk sizes. For volumes set `allow_volume=True` and request chunks with
`volume=True`. With volume support, `chunks=None` selects defaults by rank.

| `scale_factors` | Result |
| --- | --- |
| `()` | Keep only the selected source grid. |
| `"auto"` | Repeatedly halve spatial axes larger than 1.5 output chunks, rounding down. Labels wider than 32 bits stay single-scale. |
| Explicit sequence | Each factor must be at least two and leave one or more samples on every spatial axis. Downsampling labels wider than 32 bits fails to protect IDs. |

Delegate resampling and generated coordinates to SpatialData. Verify
the native grid (`scale0` for a pyramid), its coordinates and values,
and the requested levels after reopening. Keep fixes for odd-grid
registration and chunk-dependent coarse labels upstream.

## Polygonal outputs

Validate `invalid_geometries` before I/O with
`spatialdata_io.readers._utils.geometry.policy.validate_invalid_geometry_policy()`.
Check [source ownership](tables.md#check-identities-before-filtering)
and reject missing, empty or malformed inputs before applying a topology
policy. For GeoJSON, `geometry.geojson.geojson_polygons()` preserves
holes and disconnected parts. Rings must be closed and have at least four
finite XY positions.
The [geometry implementation notes](https://github.com/scverse/spatialdata-io/blob/main/src/spatialdata_io/readers/_utils/geometry/README.md)
explain how construction preserves topology for this check.

Use `geometry.policy.invalid_geometry_mask()` on the present, nonempty
geometries. Never repair a polygon silently.

| Policy | Action |
| --- | --- |
| `"keep"` (default) | Preserve the supplied topology. |
| `"raise"` | Call `raise_invalid_geometries(mask, identifiers)` with IDs in mask order. |
| `"drop"` | Specify whether one part or its whole owner disappears. Apply the decision to affected rows and targets before linkage. |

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
  last row where direct reads matter. See
  `test_small_selection_reads_only_its_tile_or_row_band` in
  `tests/integration/readers/_utils/image/tiff/test_read.py`.
- For derived rasters, measure construction memory too. Two distant bins
  expose accidental allocation of the intervening grid. Check a dense
  selection as well. [Measuring performance](../testing.md#measure-performance-changes)
- Exercise all three geometry policies with distinct valid and invalid
  IDs. Compare surviving shapes and table rows and check a registered vertex.
