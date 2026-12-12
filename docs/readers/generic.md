# Generic images and GeoJSON

{func}`spatialdata_io.generic` reads one file and returns one image or shapes
element. {func}`spatialdata_io.generic_to_zarr` and the `generic` command write
one element per call. Use them to build a SpatialData store incrementally.

## Input

Pass the path first and all other Python arguments by keyword. Give each
acquisition an explicit `coordinate_system`. A frame name is preserved
literally and must contain a non-whitespace character. For a calibrated
image whose decoded axes are channel, row and column, read a window as follows.

```python
from spatialdata_io import generic

slide = generic("slide.ome.tif", coordinate_system="global", data_axes="cyx", scale_factors=())
window = slide.isel(c=0, y=slice(0, 100), x=slice(0, 100)).compute()
```

The suffix of the supplied path selects the parser, ignoring case. This also
works for a symlink to a file without an extension. Python expands `~`.
A TIFF can reference other files within its real parent directory. Keep all
members available for lazy reads. There is no dataset discovery or download.

## Output

| Suffix | Direct operation | Return value | Default store key |
| --- | --- | --- | --- |
| `.tif`, `.tiff`, `.btf` including OME-TIFF and BigTIFF | {func}`spatialdata_io.image` | Lazy image | `image` |
| `.png`, `.jpg`, `.jpeg` | {func}`spatialdata_io.image` | Lazy image | `image` |
| `.geojson` | {func}`spatialdata_io.geojson` | Eager polygon shapes | `shapes` |

Images return a `DataArray` for one scale or a `DataTree` for a generated
pyramid. Shapes return a `GeoDataFrame` with one geometry column. Calling
`geojson()` directly selects the polygon parser regardless of filename.
The three readers return elements without a container or linked table.

## Input options

Use only the options for the selected kind. GeoJSON requires the image
defaults, including `tiff_level=0`, `scale_factors="auto"` and `chunks=None`.
Even `scale_factors=()` or `--scale-factors none` requests an image operation.
Images require `use_feature_ids=False` and `invalid_geometries="keep"`.

For images the default `"auto"` generates a pyramid based on chunk sizes.
Use a positive integer for every axis or a tuple in canonical CYX or CZYX
order. Defaults are `(1, 1024, 1024)` for planes and `(1, 8, 256, 256)` for
volumes. Three sizes on a volume use depth eight. Four sizes require Z.
Repeat `--chunks` in the same order on the command line.

## Images

Supply `data_axes` as a case-insensitive
permutation of `yx`, `cyx`, `zyx` or `czyx` naming every axis of the decoded
array, such as `"yxc"`. The axes refer to decoded storage order. The reader
does not rotate to display orientation or apply EXIF corrections. The rank must
match the decoded array. Images keep
source values, dtype and channel order in canonical `c, y, x` or `c, z, y, x`
order, with a singleton channel for grayscale. `tiff_series` selects a TIFF
series. When omitted, the only series is read and a file with several series
fails instead of silently returning the first. `tiff_level` selects a stored
pyramid level (default `0`). Neither applies to PNG or JPEG. Pixel decoding
remains lazy. TIFF selection reads source tiles or
strips. PNG and JPEG computations decode the whole encoded frame. Chunking and
generated pyramids follow the [raster options](../user/rasters.md). Generated
levels must retain at least one sample on every spatial axis, including Z.

During inspection, the OME spatial dimensions must agree with the stored
base grid, including linked TIFF files. This check also applies when you
override the axes or select a smaller pyramid level. The smaller level
itself can have different dimensions.

For the selected level-zero OME series, complete positive physical sizes in
µm, nm or mm calibrate all retained spatial axes into micrometres. Anisotropy
is preserved as a transformation. Pixels are never resampled. The existing
raster origin is retained, without stage registration or a half-pixel shift.
Absent or incomplete calibration, nonzero stored levels, and caller
reinterpretations of spatial axes retain source pixels. Invalid declared
sizes or unsupported units fail when used for calibration. In particular,
XY spacing without Z spacing leaves an entire 3D image in pixels.

Channel coordinates follow the file's own declarations, never the channel
count or dtype.

- When the `c` axis in `data_axes` is the file's samples axis and
  the file declares those samples RGB, the channels are `r, g, b`, or
  `r, g, b, a` when a fourth sample is declared alpha. SpatialData viewers
  composite such images as colour. The declarations are TIFF
  `PhotometricInterpretation` RGB (with `ExtraSamples` associated or
  unassociated alpha for `a`) or JPEG-compressed YCbCr, which decodes to RGB,
  PNG colour types 2 (RGB), 3 (palette) and 6 (RGBA), where a `tRNS` chunk
  also adds alpha, and three-component JPEG.
- Otherwise channels come from the OME channel records when the `c` axis is
  the file's declared OME channel axis. Complete, unique names take
  precedence over IDs. An interleaved OME image declares one channel with
  several samples. When the TIFF does not declare them RGB (for example
  `MinIsBlack` samples), reading its samples axis as `c` names them
  `<name or ID>:sample:0`, `:sample:1`, and so on. A grayscale OME image
  without a channel axis uses its single channel record for the added channel.
- All other cases use positional indexes `0, 1, …`. These include non-OME TIFFs without an
  RGB declaration, grayscale and grayscale-with-alpha PNG, one-component JPEG,
  and `data_axes` that read a different axis (for example Z) as channels or
  the channel axis as something else.

Channel counts must agree when the axes correspond. Every declared OME
Channel in the entry file needs a valid ID unique across the document, including unselected
series. For each stored level the physical pages must agree on sample type,
spatial grid, planar arrangement and decoded tile or strip layout. The reader
rejects incompatible pages before exposing pixels. A linked file declaring a
root UUID must match the reference. When the member omits this declaration,
the entry file must unambiguously identify the file and planes. The reader
cannot independently verify its identity in that case.

## GeoJSON

Supply a strict UTF-8 JSON `FeatureCollection` or `GeometryCollection`
containing 2D Polygons or MultiPolygons. Duplicate object keys, `NaN` and
`Infinity` fail. Each Feature must have an object or null `properties` member.
The reader discards properties and CRS declarations. It keeps source order,
holes and multipart order. Float64 coordinates retain their source units.
Integers beyond `2**53` may round.

[RFC 7946](https://www.rfc-editor.org/rfc/rfc7946.html#section-3.2) describes
geographic coordinates. [QuPath annotation exports](https://qupath.readthedocs.io/en/stable/docs/advanced/exporting_annotations.html)
use full-resolution image pixels with an upper-left origin. The reader applies
an identity transform in both cases. It performs no reprojection or registration.

Pass `use_feature_ids=True` to use top-level `Feature.id` values as the shapes index.
Every feature in the collection must have a unique ID. Use either nonempty UTF-8
strings throughout (so `"007"` is preserved) or signed 64-bit JSON integers.
Use the same type for the instance IDs in a linked table. GeometryCollections
support positional IDs only.

`invalid_geometries="keep"` preserves invalid topology. `"drop"` removes entire
invalid feature rows and keeps the surviving IDs. `"raise"` reports the IDs of
invalid geometries. Feature IDs are validated before dropping any geometry.
Missing, empty, nonpolygon, nonfinite, nonplanar or malformed
geometries fail under every mode. Open rings are rejected, never closed or
repaired. Dropping every feature also fails. Coordinates are stored as float64,
so integers beyond `2**53` may round.

## Coordinate systems and stores

Choose distinct frames for unrelated acquisitions. Reusing a name asserts
that the coordinates already correspond. In this example the OME image has
verified micrometre calibration. The annotations stay in a separate pixel
frame. Both workflows start with an absent destination.

```python
from spatialdata_io import generic_to_zarr

generic_to_zarr("slide.ome.tif", output="python.zarr", coordinate_system="global", data_axes="cyx", scale_factors=())
generic_to_zarr(
    "regions.geojson",
    output="python.zarr",
    name="regions",
    append=True,
    coordinate_system="source_pixels",
    use_feature_ids=True,
)
```

```bash
python -m spatialdata_io generic -i slide.ome.tif -o cli.zarr \
    --coordinate-system global --data-axes cyx --scale-factors none
python -m spatialdata_io generic -i regions.geojson -o cli.zarr \
    --name regions --append --coordinate-system source_pixels --use-feature-ids
```

Each store contains `images/image` and `shapes/regions`. Reopen with
`spatialdata.read_zarr()` independently of the source files. The converter
returns `None` silently. The CLI reports success after writing.

## Write options

Creation records the reader and package version. Appending requires
`append=True` or `--append` and an existing SpatialData store with format
version 0.2 on Zarr 3. It preserves existing elements and dataset provenance.
Use `name` or `--name` to choose another valid key. A collision ignoring case
across images, labels, points, shapes or tables fails before reading the
source payload. The converter checks the live groups and rejects a conflicting
consolidated index. It never repairs or replaces a store. Give each writer
exclusive access. Validation failures leave the store unchanged, but a failure
during writing can leave partial output.

Use `raster_compressor={"zstd": 3}` or `--raster-compressor zstd 3` for every
level of the new image. Choose one codec, `lz4` or `zstd`, with an integer
level from 0 to 9. Use `shapes_geometry_encoding="geoarrow"` or
`--shapes-geometry-encoding geoarrow` for GeoJSON. GeoArrow may promote
polygons to multipolygons in a mixed column. WKB preserves both geometry
types. Omission uses the SpatialData writer defaults.

## References

The [OME-TIFF specification](https://ome-model.readthedocs.io/en/stable/ome-tiff/specification.html)
defines file references and plane mappings. The [OME schema](https://www.openmicroscopy.org/Schemas/OME/2016-06/ome.xsd)
defines channel identities and physical sizes. The restrictions on compatible
storage layouts and complete calibration are reader policies.
