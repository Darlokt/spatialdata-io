# Convert your own dataset

```{index} !convert, !convert dataset, !convert my dataset
```

Start with the export from your instrument or analysis pipeline.
The reader converts the files you select into named SpatialData elements.
A single store can hold images, masks, points, shapes and linked tables.

## 1. Identify the input

[Find a reader](../readers/index.md) by manufacturer, technology or
filename. Check **Input** and **Supported layouts** in its guide. For a dataset, use the
directory at the top of the file tree. For example, a Visium HD reader
needs the parent of `binned_outputs/`, and a Xenium reader needs the
directory containing `experiment.xenium`.

- Keep related files together. A single counts file can lack the positions,
  calibration or cell IDs needed to link it to an image.
- For a standalone image or polygon file, follow the
  [Generic guide](../readers/generic.md). For an existing spatial H5AD,
  check the [AnnData guide](../user-guide/spatialdata/legacy_anndata.md#import-an-older-spatial-anndata).
- Already have a SpatialData Zarr store? [Open it directly](../user-guide/spatialdata/saving.md#reopen-the-store).

## 2. Choose what to keep

In the reader guide, compare **Quick conversion** with **Output**.
The example may select just one region, resolution or pair of elements.
Check required files for that selection before adding optional images,
transcripts or analyses. [Selecting elements](../user-guide/spatialdata/selection.md) explains the
difference between defaults, explicit requests and discovery.

For a first pass on a [large dataset](../user-guide/spatialdata/selection.md#limit-memory-use-on-large-datasets), start with the
smallest selection that answers your question. If you need counts for
segmented cells, keep their spatial target too.

For example, to keep just the counts and cell mask from a Xenium bundle,
use `elements=("table", "cell_labels")` in Python or
`--elements table --elements cell_labels` in the CLI. The saved store should
contain those two keys. [Copy the two-element Xenium example](../index.md#convert-a-dataset).
Other readers use different product names.

## 3. Run the conversion

[Install spatialdata-io](installation.md), then copy **one** tab from your
reader's quick conversion. Before running it, apply the selection you chose
in step 2. Replace the sample path, identifiers and region names with yours.
Choose a new output directory such as `sample.zarr`.

- **Python** returns a SpatialData object for a dataset. Inspect it with
  `print(sdata)` before calling `sdata.write("sample.zarr")`. See the
  [Python API](../reference/api.md) for all arguments.
- **Command line** reads and writes in one step. Change `-i` and `-o`
  for input and output. Quote paths containing spaces. The
  [CLI reference](../reference/cli.md#commands-and-options) lists each command's options.

Keep the input accessible until writing finishes. For staged links, check
[how paths resolve](../user-guide/spatialdata/paths.md). To repeat a successful command for many
samples, [automate the conversion](../user-guide/automation.md).

## 4. Check the saved data

[Reopen the store](../user-guide/spatialdata/saving.md) and compare the element keys with **Output**
in the reader guide. Check the number of cells or spots, the feature count
and the spatial target of each linked table. Before overlaying images
or measuring distances, check the [image calibration](../user-guide/spatialdata/rasters.md#check-raster-calibration)
and [table coordinates](../user-guide/spatialdata/tables.md#check-coordinate-units-and-frames).

If anything is missing or a write fails, [troubleshoot the conversion](../user-guide/troubleshooting.md).
To try the whole workflow with public data, [convert a sample dataset](first-conversion.md).
