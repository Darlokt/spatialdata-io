# Generic images and GeoJSON

Use {func}`spatialdata_io.generic` to read a single image or collection of
polygons into Python. Use {func}`spatialdata_io.generic_to_zarr` or the
`generic` command to write one element at a time to a SpatialData store.

## Input

- **Image** — Give the axes in file order. Use `"yx"` for a grayscale plane,
  `"cyx"` for a stack of channel planes or `"yxc"` for interleaved RGB.
- **[GeoJSON polygons](#geojson)** — Supply a `FeatureCollection` or
  `GeometryCollection`. The reader discards properties and CRS declarations.
  To keep feature IDs, choose `use_feature_ids=True`.

Choose a coordinate system for each file. Only share a name if the coordinates
already agree in units, origin and orientation. Naming a frame `global`
does not calibrate or register a file.

## Quick conversion

This example uses an OME-TIFF with channel, row and column axes and complete
physical pixel sizes. Choose a new store and keep the image available until
writing finishes.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
import spatialdata_io

spatialdata_io.generic_to_zarr(
    "slide.ome.tif",
    output="sample.zarr",
    coordinate_system="global",
    data_axes="cyx",
    scale_factors=(),
)
```
:::
:::{tab-item} Command line
:sync: cli

```bash
python -m spatialdata_io generic -i slide.ome.tif -o sample.zarr \
    --coordinate-system global --data-axes cyx --scale-factors none
```
:::
::::

The store contains `image` at native resolution. To include annotations,
[append your polygons](#coordinate-systems-and-stores).

### Inspect the result in Python

[Reopen the store](../user-guide/spatialdata/saving.md#reopen-the-store)
to check the channel names and read a small window from the first channel.

```python
from spatialdata import read_zarr

sdata = read_zarr("sample.zarr")
slide = sdata.images["image"]
print(slide.dims, slide.coords["c"].values[:5])
window = slide.isel(c=0, y=slice(0, 100), x=slice(0, 100)).compute()
print(window.shape)
```

Expect `("c", "y", "x")` and up to five channel labels. The window is at
most 100 × 100 pixels. To inspect the source directly, use the same
`isel` call on the result of `generic()`.

```python
from spatialdata_io import generic

slide = generic(
    "slide.ome.tif",
    coordinate_system="global",
    data_axes="cyx",
    scale_factors=(),
)
```

## Output

`generic()` chooses a reader by filename suffix, ignoring case. It returns
the individual element. The converter writes the element and returns `None`.

| Input | Direct reader | Python result | Default store key |
| --- | --- | --- | --- |
| `.tif`, `.tiff`, `.btf` including OME-TIFF and BigTIFF, `.png`, `.jpg`, `.jpeg` | {func}`spatialdata_io.image` | Lazy `DataArray` at one scale or `DataTree` for a pyramid | `image` |
| `.geojson` | {func}`spatialdata_io.geojson` | In-memory `GeoDataFrame` with one geometry column | `shapes` |

## GeoJSON

For polygons drawn on a full-resolution image, keep the source pixel
frame. This example preserves the top-level `id` of each feature.

```python
from spatialdata_io import generic

regions = generic(
    "regions.geojson",
    coordinate_system="source_pixels",
    use_feature_ids=True,
)
print(regions.index[:5].tolist())
```

The default uses row positions. To use feature IDs, supply unique nonempty
strings throughout or unique signed 64-bit integers throughout.
`GeometryCollection` supports positional IDs only.

[QuPath exports](https://qupath.readthedocs.io/en/stable/docs/advanced/exporting_annotations.html)
use full-resolution pixels from the upper-left corner. Geographic
[GeoJSON](https://www.rfc-editor.org/rfc/rfc7946.html#section-3.2) uses
geographic coordinates. Both retain their original units, row order, holes
and multipart order. The reader applies no reprojection.

:::{dropdown} Check rejected or invalid polygons

Use UTF-8 JSON with 2D Polygon or MultiPolygon geometries and closed
rings. Each Feature needs an object or null `properties`. Duplicate keys,
empty geometries, nonfinite coordinates and malformed rings always fail.
Keep [GeoJSON members](https://www.rfc-editor.org/rfc/rfc7946.html#section-7.1)
on the objects they describe. For example, a collection containing both
`features` and `geometries` is ambiguous and fails. Extra metadata and
keys inside `properties` are ignored. Coordinates become float64, so
integers above 2⁵³ in magnitude may round.

`invalid_geometries="keep"` preserves invalid topology. Use `"raise"` to
identify affected features or `"drop"` to remove whole rows without
renumbering survivors. IDs are checked first. Dropping every feature fails.
Leave out image options, including `--scale-factors none`, for GeoJSON.
:::

## Coordinate systems and stores

To add polygons to the store created above, use `append=True` or
`--append` once. Here the image is in micrometres and the annotations
are in pixels. Keep them in separate frames until you establish the
pixel-to-micrometre transform.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import generic_to_zarr

generic_to_zarr(
    "regions.geojson",
    output="sample.zarr",
    name="regions",
    append=True,
    coordinate_system="source_pixels",
    use_feature_ids=True,
)
```
:::
:::{tab-item} Command line
:sync: cli

```bash
python -m spatialdata_io generic -i regions.geojson -o sample.zarr \
    --name regions --append --coordinate-system source_pixels --use-feature-ids
```
:::
::::

Reopen the store to see `images["image"]` and `shapes["regions"]`.
To create a polygons-only store, choose a new destination and omit
`append`.

Appending requires a SpatialData 0.2 store on Zarr 3 and preserves its
existing elements and [import metadata](../user-guide/spatialdata/saving.md#inspect-import-metadata).
Choose a name unused across all element types, ignoring case. Use one
writer at a time. An interrupted write can leave a partial store.
See [output encoding](../reference/cli.md#output-encoding) and the
{option}`command options <python -m spatialdata_io generic --input>`.

## Images

For `data_axes`, give every decoded axis in order using a permutation of
`yx`, `cyx`, `zyx` or `czyx`. The result uses CYX or CZYX order.
Grayscale images gain a channel. The native grid preserves decoded values,
dtype and channel order. Display rotations and EXIF corrections are ignored.

### Which units does my image use?

At TIFF level zero, complete OME spacing on **every retained spatial axis**
maps pixels to micrometres, preserving unequal spacing and the image origin.
There is no stage offset. For a volume with only XY calibration, all three
axes stay in pixels. Higher stored levels and reinterpreted spatial axes
also use pixels.

If a TIFF has several series, choose `tiff_series`. Use `tiff_level` for
a stored resolution. Both start at zero. By default, `scale_factors="auto"`
generates a [pyramid based on chunk sizes](../user-guide/spatialdata/rasters.md)
from that resolution. Pass `scale_factors=()` to keep just the selected grid.

### Which channels will I see?

Declared colour samples use `r, g, b` and, for alpha, `a`. Three scientific
channels can instead carry marker names. The reader prefers unique OME
names, then channel IDs, then positions. If you reinterpret Z as channels,
expect positional labels.

Keep linked OME-TIFFs together in their original directory. A crop can read
just the intersecting TIFF tiles or strips. PNG and JPEG always decode
the full frame, even for a small window.

:::{dropdown} Check a multi-file or multi-series OME-TIFF

The entry file needs unique OME channel IDs across series and dimensions
consistent with the base grid. The selected level needs one `Channel`
record per logical channel. `SizeC` counts all samples, so two three-sample
RGB channels require `SizeC=6`. These checks apply even when you reinterpret
the channel axis as Z or select a smaller level.

Pages in a level must agree on sample type, grid and storage layout.
Linked file UUIDs must match when present.
Without a UUID, check that the correct files and planes are referenced.

An interleaved OME channel can contain several samples. When they lack a
colour declaration, expect labels such as `<name or ID>:sample:0`.
:::

## References

The [OME-TIFF specification](https://ome-model.readthedocs.io/en/stable/ome-tiff/specification.html)
defines file references and plane mappings. The [OME schema](https://www.openmicroscopy.org/Schemas/OME/2016-06/ome.xsd)
defines channel identities and physical sizes. The restrictions on compatible
storage layouts and complete calibration are reader policies.
