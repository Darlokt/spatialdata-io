# Work with AnnData tables

Choose the task that matches your starting point.

- **SpatialData**. [Use a table directly](#use-or-save-a-reader-table) or
  [export a copy with positions](#export-stored-positions-or-linked-element-centroids).
- **AnnData**. [Import a legacy spatial library](#import-an-older-spatial-anndata)
  with its original images and locations.

The examples below cover different datasets. For the first example, use the
`sdata` object from the [sample dataset tutorial](../../getting-started/first-conversion.md) or any dataset
with a table called `table`.

## Use or save a reader table

Choose a table from `sdata.tables`. You can use it directly with AnnData
tools. Make a copy if you want to edit it independently of the SpatialData
object.

```python
table = sdata.tables["table"]
independent = table.copy()
```

To save a standalone H5AD without references to external spatial elements,
remove the linkage declaration on a copy.

```python
standalone = sdata.tables["table"].copy()
standalone.uns.pop("spatialdata_attrs", None)
standalone.write_h5ad("table.h5ad")
```

Use a SpatialData Zarr store to save the target geometries, pixels and
transformations together with the table. See [What a reader table contains](tables.md).

## Choose a frame for spatial analysis

Inspect `table.uns["spatialdata_io_positions"]` before treating XY values as
physical distances. Canonical reader `obsm["spatial"]` is in micrometres. A
scalar `frame` describes a single frame. When the declaration uses `frame_key`,
select rows from one frame before computing distances or neighbourhoods.
The next example requires a table with a `frame_key`.

```python
description = table.uns["spatialdata_io_positions"]["coordinates"]["spatial"]
frame_key = description["frame_key"]
frame = table.obs[frame_key].iloc[0]
one_frame = table[table.obs[frame_key] == frame].copy()
```

This selects the first observation's frame. Slicing keeps row-aligned
embeddings, although linkage metadata may retain surplus region names.
Concatenating tables in AnnData does not register samples with one another.
See [Coordinate systems and calibration](coordinates.md).

## Export stored positions or linked-element centroids

Use `to_legacy_anndata()` for an independent table with an explicit position
source. Select a table if the dataset contains several and pass
`coordinate_system` when stored observations occupy multiple frames. Rows in a
selected table frame keep their relative order.

```python
from spatialdata_io.converters.legacy_anndata import to_legacy_anndata

exported = to_legacy_anndata(sdata, table_name="table")
```

The default uses the stored measurements without reading linked targets.
It chooses the frame of the declared `spatial` array. Without that declaration,
the table must have just one observed frame and one matching measurement, or
you must select a frame explicitly. For example, use
`coordinate_system="global_pixels"` to export all uncalibrated CosMx cells or
`coordinate_system="fov_2_pixels"` for the local positions of FOV 2.
Selecting a frame cannot resolve two competing measurements in that frame
unless one is the declared `spatial` array.

**Check the units before analysis.** In a standalone export,
`obsm["spatial"]` holds the selected XY in **pixels or micrometres**.
Its meaning travels with the array in
`uns["spatialdata_io_positions"]["coordinates"]["spatial"]`.
The exporter moves a displaced declared primary measurement to
`spatial_original` and an unverified one to `spatial_source`.
Occupied destinations raise an error. Grid positions stay under a native
key such as `spatial_grid`. Grid and unknown units have no default plotting
basis. Check any retained `X_spatial` before using tools that fall back to it.

The export keeps images already embedded in the table. Separate SpatialData
images stay in the dataset. For **coordinate-only** plots of a calibrated
Visium export with scale metadata, use
`sq.pl.spatial_scatter(exported, img=False, img_res_key=None)` with Squidpy
imported as `sq`. Disabling the image alone can still scale the positions.

### Recalculate positions after registration

To calculate positions from the current transformations of linked shapes,
labels or points, select a frame with known units.

```python
centroids = to_legacy_anndata(
    sdata,
    table_name="table",
    coordinate_system="global",
    position_source="centroids",
)
```

Centroids are matched by region and instance ID. Pixel and physical
centroids become `spatial`. Grid centroids go in `spatial_centroids`.
Vendor cell centres and geometry centroids can describe different positions.

```{note}
Computing label centroids can require reading the complete label image, and
points can require a full scan.
```

After registering multiple regions into a new frame, pass its name and units
to export all rows in one AnnData. Every linked target referenced by the
table must have a finite, invertible XY transformation to that frame.

```python
registered = to_legacy_anndata(
    sdata,
    table_name="table",
    coordinate_system="integrated",
    position_source="centroids",
    coordinate_system_units="micrometer",
)
```

Use `"pixel"` or `"grid"` when the registration uses those units. The supplied
units describe the destination of the existing transformations. A table
declaration for the destination must agree with the supplied units. Export
records the destination frame, units and contributing targets, and keeps
observation order, feature order and the original position snapshots.

## Import an older spatial AnnData

Start with an in-memory AnnData called `adata`. For a single
[Visium library](https://squidpy.scverse.org/en/stable/api/squidpy.read.visium.html)
with embedded previews, the XY coordinates must index the full-resolution image.

```python
from spatialdata_io.converters.legacy_anndata import from_legacy_anndata

imported = from_legacy_anndata(adata)
```

With **no embedded images**, declare the units of bare `obsm["spatial"]`.
For example, for [Vizgen](https://squidpy.scverse.org/en/stable/api/squidpy.read.vizgen.html)
cell centres in micrometres, use

```python
imported = from_legacy_anndata(adata, coordinate_system_units="micrometer")
```

Use `"pixel"` for image-free pixel coordinates. To select one of several
libraries, supply its ID and the observation column associating each row
with a library. The column can supply the library names even without
`uns["spatial"]`. For a NanoString table this may be the `fov` column.

```python
imported = from_legacy_anndata(
    adata,
    library_id="sample_a",
    library_key="library_id",
    coordinate_system_units="pixel",
)
```

An existing position declaration supplies the units and must agree with
any explicit choice. Selected rows must share one frame. Pixel positions
move to `spatial_pixels` in the imported table. Physical positions stay
in `spatial` as float64. Conversion rejects coordinates that would lose
precision. Separate embeddings such as `spatial_fov` are preserved.

The result links `table` to `locations` points via `spatialdata_region` and
`spatialdata_instance_id`. IDs are original zero-based row numbers, so a subset
can have gaps. Complete location links from a previous export retain their IDs.
Observation names and other identifiers survive. Empty tables and tables
without active XY stay unlinked. Both converters return independent copies,
preserve feature order, layers and `raw`, and store `X` as a CSR sparse array
when present.

### Register embedded images

Images in the selected library keep their stored resolution and samples.
A YX or YXC image named `hires` becomes a CYX image named `hires_image`.
The original library entry keeps its name and pixels. Use `rgb=False` for
three or four independent numerical channels. For segmentation masks, use
the [CosMx reader](../../readers/cosmx.md) with the original files.

Each image requires a positive finite `tissue_<image>_scalef` in the library's
`scalefactors`. For example, if you have only a direct `hires` scale, check
for conflicting scale values and rename it to `tissue_hires_scalef` on a copy
before import. Conflicting keys such as `extra_hires_scalef` can cause
plotting tools to pick the wrong scale and are rejected.

For a [Space Ranger preview](https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs)
with scale `s`, raster centres map to full-resolution pixel indices as
`(intrinsic_xy - 0.5) / s`. These scales convey no physical calibration.
Importing physical XY with embedded images raises an error. Without XY,
images use a library-local pixel frame.

For an automatic spot overlay use a standard `hires` or `lowres` preview
with a positive `spot_diameter_fullres`. A missing diameter still permits
image registration. Supply the plotting size yourself in that case.
With both previews and the diameter, try
`sq.pl.spatial_scatter(exported, img_res_key="hires")` on the exported table.

### What survives a return trip?

Import, default export and reimport preserve the selected rows, expression,
location IDs, XY, units and frame for a nonempty library with one declared
pixel measurement or an unambiguous physical primary measurement.
An embedded overlay requires one library, a complete `locations` link
and a single declared pixel measurement in `spatial_pixels` in the selected
frame. Centroids must map into that same frame.

Additional measurements can make the default choice ambiguous. Exporting
global CosMx pixels or derived pixel centroids alongside retained native
`spatial_pixels` is useful for analysis. Reimport would overwrite that
measurement and raises an error. For shapes, label masks, external images
and registration transforms, save the SpatialData store.

See the [converter reference](../../reference/api.md#conversion-functions) for all options.
