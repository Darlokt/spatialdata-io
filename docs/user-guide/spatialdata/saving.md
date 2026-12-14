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
To check the reader and software versions, [inspect the stored attributes](../troubleshooting.md#check-a-saved-result).
