# Save and verify a Zarr store

```{index} !write Zarr, !read_zarr
```

A SpatialData Zarr store keeps the selected elements, their transformations
and table links together. If you converted on the command line,
[reopen the store](#reopen-the-store) to check the result.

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

Check `stored.images`, `stored.labels`, `stored.points`, `stored.shapes`
and `stored.tables` for the products you selected.
Compare the keys, shapes and coordinate systems with the **Output** section
of your [reader guide](../../readers/index.md). The summary does not read every
pixel. If you see a [warning about a missing parent image](../troubleshooting.md#no-parent-found-for-a-label),
check the table link below. For images or labels, inspect a [small window at native resolution](rasters.md#select-the-base-array).

Keep the entire directory together when copying it. For opening only
part of a store, see [SpatialData input and output](https://spatialdata.scverse.org/en/stable/api/io.html).

## Check a linked table

If you followed the [homepage Xenium conversion](../../index.md#convert-a-dataset),
inspect the table dimensions and the link to the segmentation. For other
datasets, check `list(stored.tables)` and choose a linked table from the
[reader guide](../../readers/index.md). Skip this step for an unlinked table
or an image-only store.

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

[Learn how to match rows to spatial objects](tables.md#which-spatial-element-does-a-row-describe).

## Inspect import metadata

For a store written by a dataset reader or a new Generic conversion,
inspect the import record. If `"spatialdata_io"` is absent from
`stored.attrs`, skip this step.

```python
provenance = stored.attrs["spatialdata_io"]
print(provenance["reader"])
print(provenance["package_version"])
print(provenance.get("format_version"))
```

`package_version` identifies the spatialdata-io package used for the import.
The last line prints `None` when the reader could not establish a format
version for the selection.

The import record describes the original conversion. Appending with Generic
preserves it. After subsetting, renaming or combining datasets, check the
current keys and links before relying on the original record.

:::{dropdown} Find the producer version for the Xenium tutorial

```python
experiment = provenance["dataset"]["source"]["experiment"]
print(experiment["analysis_sw_version"])
```

The [tutorial experiment](../../getting-started/first-conversion.md#get-the-experiment)
uses file format `5.0.0` and analysis software `xenium-3.0.0.15`. See
[Xenium import metadata](../../readers/xenium.md#import-metadata) for the other
selected experiment fields.

:::

::::{dropdown} Find channel and sample metadata in other readers

- [MACSima](../../readers/macsima.md#import-metadata) lists measurements in
  channel order in `provenance["elements"][image_key]["channels"]`.
  Use the image key from `stored.images`.
- [Curio](../../readers/curio.md#import-metadata) stores the sample ID in
  `provenance["dataset"]["sample_id"]`. With analysis enabled,
  `stored.tables["table"].uns["curio_metrics"]` contains the metrics report.
  [Saving the table alone](legacy_anndata.md#use-or-save-a-reader-table)
  keeps that report. The dataset attributes and circles stay in SpatialData.
::::

## Check raster units in other tools

When opening a store outside SpatialData, verify the reader's coordinate
frame and a known distance before making physical measurements. SpatialData
0.8.0 can preserve a calibrated transformation while omitting units on
the raster axes and writing the placeholder `unit` on transformation axes.
A viewer may display pixels even when the reader provides a mapping to
micrometres. [Check the raster calibration](rasters.md#check-raster-calibration)
after reopening with SpatialData. Avoid applying the scale a second time.
