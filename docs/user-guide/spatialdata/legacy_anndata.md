# Work with AnnData tables

| Starting point | What to do |
| --- | --- |
| A SpatialData table for analysis | [Use the table or save a standalone H5AD](#use-or-save-a-reader-table). |
| A table with positions from several samples | [Choose one coordinate frame](#choose-a-frame-for-spatial-analysis). |
| A registered dataset | [Export positions from the transformed elements](#recalculate-positions-after-registration). |
| An older spatial AnnData | [Import the library and its embedded images](#import-an-older-spatial-anndata). |

## Use or save a reader table

Start with `sdata` from the [sample dataset tutorial](../../getting-started/first-conversion.md)
or another dataset with a table called `table`. You can pass the table directly
to AnnData tools. Make one independent copy to edit or save it on its own.

```python
table = sdata.tables["table"]
standalone = table.copy()
standalone.uns.pop("spatialdata_attrs", None)
standalone.write_h5ad("table.h5ad")
```

Removing the linkage declaration on the copy leaves the original table linked.
Use a SpatialData Zarr store to save the target geometries, pixels and
transformations together with the table. See [What a reader table contains](tables.md).

## Choose a frame for spatial analysis

Check whether the table's XY positions share a frame before computing
distances or neighbourhoods. For a reader table with `obsm["spatial"]`,
the positions are in micrometres.

```python
description = table.uns["spatialdata_io_positions"]["coordinates"]["spatial"]
if "frame" in description:
    print(description["frame"])
    one_frame = table
else:
    frame_key = description["frame_key"]
    frame = table.obs[frame_key].iloc[0]
    one_frame = table[table.obs[frame_key] == frame].copy()
```

The Xenium sample prints `global` and keeps the whole table. For a table
with frames in an observation column, the example selects the first
observation's frame. Concatenating tables does not register their samples.
[Check the coordinates](tables.md#check-coordinate-units-and-frames).

## Export stored positions or linked-element centroids

Use `to_legacy_anndata()` for an independent table with positions. Specify
`table_name` when there are several tables. For a table with multiple frames,
pass `coordinate_system` to select one. The rows keep their relative order.

```python
from spatialdata_io.converters.legacy_anndata import to_legacy_anndata

exported = to_legacy_anndata(sdata, table_name="table")
```

The default uses stored positions. For the Xenium sample, the result has
23 cells with vendor centroids in micrometres. To use the current
transformations, [recalculate centroids](#recalculate-positions-after-registration).

:::{dropdown} Choose among multiple position measurements

The exporter chooses the frame of the declared `spatial` array. Without that declaration,
the table must have just one observed frame and one matching measurement, or
you must select a frame explicitly. For example, use
`coordinate_system="global_pixels"` to export all uncalibrated CosMx cells or
`coordinate_system="fov_2_pixels"` for the local positions of FOV 2.
Selecting a frame cannot resolve two competing measurements in that frame
unless one is the declared `spatial` array.

:::

**Check the units before analysis.** In a standalone export,
`obsm["spatial"]` holds the selected XY in **pixels or micrometres**.
Its meaning travels with the array in
`uns["spatialdata_io_positions"]["coordinates"]["spatial"]`.
Separate SpatialData images stay in the dataset.

:::{dropdown} Existing embeddings and embedded previews

The exporter moves a displaced declared primary measurement to
`spatial_original` and an unverified one to `spatial_source`.
Occupied destinations raise an error. Grid positions stay under a native
key such as `spatial_grid`. Grid and unknown units have no default plotting
basis. Check any retained `X_spatial` before using tools that fall back to it.

The export keeps images already embedded in the table. For **coordinate-only** plots of a calibrated
Visium export with scale metadata, use
`sq.pl.spatial_scatter(exported, img=False, img_res_key=None)` with Squidpy
imported as `sq`. Disabling the image alone can still scale the positions.

:::

### Recalculate positions after registration

Use this option for linked **2D** shapes, labels or points in a frame with
known units. For XYZ targets, use the stored XY positions when available.
Computing label centroids can read the entire mask. Points can require a
full scan.

```python
from spatialdata_io.converters.legacy_anndata import to_legacy_anndata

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

:::{dropdown} Export regions registered into a new frame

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

:::

## Import an older spatial AnnData

Start with an in-memory AnnData called `adata`. For a single
[Visium library](https://squidpy.scverse.org/en/stable/api/squidpy.read.visium.html)
with embedded previews, the XY coordinates must index the full-resolution image.

```python
from spatialdata_io.converters.legacy_anndata import (
    from_legacy_anndata,
    to_legacy_anndata,
)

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
With both previews and the diameter, export the imported library with
`exported = to_legacy_anndata(imported)`. Then use
`sq.pl.spatial_scatter(exported, img_res_key="hires")` with Squidpy imported as `sq`.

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
