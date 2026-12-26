# Save and reopen a Zarr store

```{index} !write Zarr, !read_zarr
```

A SpatialData Zarr store is a directory containing the selected data,
their coordinate transformations and table links. Keep the whole directory
together when copying it.

## Save a reader result

If you have a SpatialData object called `sdata` in Python, inspect its keys
with `print(sdata)`, then call `sdata.write("sample.zarr")` once. Choose a new
destination. The CLI and [Generic converter](../../readers/generic.md#coordinate-systems-and-stores)
already write the store.

Keep source files available until writing finishes. Reading metadata can
succeed even when a later pixel read fails. If the command fails, treat
any partial output as incomplete and [check the error](../troubleshooting.md#reading-succeeded-but-writing-failed)
before trying a fresh destination.

## Reopen the store

Start a new Python session. Replace `sample.zarr` with your output path.

```python
from spatialdata import read_zarr

stored = read_zarr("sample.zarr")
print(stored)
```

Compare the keys, shapes and coordinate systems with the **Output** section
of your [reader guide](../../readers/index.md). The summary does not read every
pixel. For images or labels, inspect a [small window at native resolution](rasters.md#select-the-base-array).

## Inspect import metadata

Dataset readers and new Generic conversions save an import record in the
same Zarr store as the elements. Read it from the result in Python or
after reopening the store.

```python
provenance = stored.attrs["spatialdata_io"]
print(provenance["reader"])
print(provenance["package_version"])
print(provenance.get("format_version"))
```

`package_version` identifies the spatialdata-io package used for the import.
The last line prints `None` when the reader could not establish a format
version for the selection.

For the [homepage Xenium conversion](../../index.md#convert-a-dataset),
compare the file format with the software that produced it.

```python
experiment = provenance["dataset"]["source"]["experiment"]
print(experiment["analysis_sw_version"])
```

The [tutorial experiment](../../getting-started/first-conversion.md#get-the-experiment)
uses file format `5.0.0` and analysis software `xenium-3.0.0.15`. See
[Xenium import metadata](../../readers/xenium.md#import-metadata) for the other
selected experiment fields.

Other fields depend on the reader and your selection. For example,
[MACSima](../../readers/macsima.md#import-metadata) records the measurements
of each image in `provenance["elements"][image_key]["channels"]` in channel
order. Use the same key as in `stored.images`.

After a [Curio conversion](../../readers/curio.md#import-metadata), `provenance["dataset"]["sample_id"]`
identifies the sample. With analysis enabled, the bead table also contains
the metrics report in `stored.tables["table"].uns["curio_metrics"]`.
[Saving just that AnnData table](legacy_anndata.md#use-or-save-a-reader-table)
keeps the report and the table's position descriptions. The dataset
attributes and spot circles stay in the SpatialData store.

An absent field can mean its source was outside the selection. Treat a
reported zero or `False` as a value. Reader metadata describes the original
import. Appending with the Generic converter preserves that provenance.
After subsetting, renaming or combining datasets, records can still refer
to the original elements or disappear. Check the current element keys,
[transformations](coordinates.md) and [table links](tables.md) before
relying on those records.

## Check raster units in other tools

When opening a store outside SpatialData, verify the reader's coordinate
frame and a known distance before making physical measurements. SpatialData
0.8.0 can preserve a calibrated transformation while omitting units on
the raster axes and writing the placeholder `unit` on transformation axes.
A viewer may display pixels even when the reader provides a mapping to
micrometres. Check the [coordinate systems](coordinates.md) after reopening
with SpatialData. Avoid applying the scale a second time.

## Check a linked table

For the [homepage Xenium conversion](../../index.md#convert-a-dataset),
inspect the table dimensions and the link to the segmentation.

```python
from spatialdata.models import get_table_keys

cells = stored.tables["table"]
print(cells.shape)
print(get_table_keys(cells))
```

For the [small tutorial experiment](../../getting-started/first-conversion.md#get-the-experiment)
the shape is `(23, 5006)`. The link is `('cell_labels', 'region', 'label_id')`.
The first value names the mask. The other two name the observation columns
that identify the target and its individual cells.

For another format, use its table key and [check what the rows represent](tables.md).
Some tables are unlinked and some conversions contain no table at all.
