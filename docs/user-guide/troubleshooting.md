# Troubleshoot a conversion

| What happened? | Start here |
| --- | --- |
| Missing reader, keyword or command | [Check the version and interpreter](#check-the-active-environment). |
| File, layout or selection error | [Check the input and required files](#the-reader-cannot-open-my-data). |
| The conversion failed during a write | [Check the source and destination](#reading-succeeded-but-writing-failed). |
| Missing data, unexpected counts or shifted images | [Inspect the saved result](#check-a-saved-result). |
| The log omits the failing path | [Keep the traceback](#my-log-is-missing-the-input-path). |

## Check the active environment

If a reader, keyword or command is missing, check the interpreter,
installed version and available options in the same environment as your
analysis. Replace `xenium` with your command.

```bash
python -c "import sys, spatialdata_io as io; print(sys.executable, io.__version__)"
python -m spatialdata_io --help
python -m spatialdata_io xenium --help
```

Check the [installation instructions](../getting-started/installation.md) if the version differs
from your documentation. Import ISS and Pyxa from
`spatialdata_io.experimental`. In the CLI, Python names such as `visium_hd`
become `visium-hd`. Values such as `cell_labels` retain their underscores.

## The reader cannot open my data

| Symptom | What to check |
| --- | --- |
| Missing file or directory | Compare your input with the file tree in the [reader guide](../readers/index.md). For Xenium, pass the directory containing `experiment.xenium`. Leave the inner Zarr ZIPs intact. |
| Several matching files or samples | Select one acquisition, pass the documented sample ID or give the exact file option. Check for both compressed and uncompressed copies. |
| A relative file option cannot be found | Resolve it from the dataset directory. If you mean a file elsewhere, pass its absolute path where supported. |
| A symlink points outside the dataset | Check the target. For a trusted staged dataset, follow the [symlink guide](spatialdata/paths.md). Keep related OME-TIFF files together. |
| A selected table needs a target | Include the mask, shapes or points it annotates. For Atera, seqFISH and Xenium use `--elements table --elements cell_labels` for the default link. If you want an unlinked table, use `--elements table --table-target none` (Python `table_target=None`). See [how rows identify spatial objects](spatialdata/tables.md#which-spatial-element-does-a-row-describe). |
| Unknown layout or missing columns | Compare the producer version and export settings with the supported layouts. Check that the selected files come from the same run and segmentation. |

## Reading succeeded but writing failed

Images, masks and some point collections load on demand. A read can succeed
before a missing image tile or malformed transcript record is accessed.
Keep source files, linked targets and mounted storage available until the
write finishes. Check the original error, destination permissions and free
space before retrying.

Choose a fresh `--output` directory for the retry. A failed write can leave
a partial store and the CLI has no overwrite flag.
In scripts, check the command's exit status before publishing a result.
If you intended to add one image or shape element to an existing store,
see [appending with Generic](../readers/generic.md#coordinate-systems-and-stores).

## Check a saved result

Open the store from the [first conversion](../getting-started/first-conversion.md) or replace
the path with your own. The summary shows element names, shapes and
coordinate systems.

```python
from spatialdata import read_zarr

stored = read_zarr("mouse-ileum.zarr")
print(stored)
provenance = stored.attrs.get("spatialdata_io")
if provenance:
    print(provenance["reader"])
    print(provenance["package_version"])
    print(provenance.get("format_version"))
else:
    print("No spatialdata-io import record in this store")
```

`package_version` identifies the spatialdata-io release used for the
conversion. A reader also records the on-disk format version when it can
identify one. The two versions can differ from the vendor's software release.
For example, the tutorial uses Xenium Onboard Analysis 3.0 data with file
format version `5.0.0`. If the reader omitted `format_version`, the last line prints `None`.

- **Missing table or image.** Check the selected elements and the optional
  files present at conversion time. An explicit selection replaces the defaults.
- **Unexpected counts.** Check the table's population, feature selection and
  units. A vendor summary may include features absent from the returned
  [expression matrix](spatialdata/tables.md#expression-and-counts).
- **Shifted overlay or wrong distances.** Check [raster calibration](spatialdata/rasters.md#check-raster-calibration)
  on the native grid and compare [table units and frames](spatialdata/tables.md#check-coordinate-units-and-frames).
  Two samples called `global` can have different origins.
- **Slow viewing.** Open the saved Zarr store for repeated analysis. For large
  images, [choose chunks and pyramid levels](spatialdata/rasters.md) to suit your viewer.

### No parent found for a label

When reopening the Xenium tutorial, you may see `no parent found for`
followed by `ome_zarr.reader.Label`. This message concerns the label's
parent image in OME-Zarr. The table links to the mask separately.
[Check the link](spatialdata/saving.md#check-a-linked-table) and
[look up a known cell in the mask](../getting-started/first-conversion.md#locate-a-cell-in-its-mask).
If you expected an image too, check `stored.images` against your selection.

## My log is missing the input path

In Python, logging only `str(error)` loses exception notes. The notes can
identify the file, product and detected version. For example, an invalid
Visium scale can name the field `tissue_hires_scalef` in the message and
the selected `scalefactors_json.json` in a note. Keep the traceback with
[`logging.exception()`](../reference/api.md#log-a-failed-read). For a
[command-line conversion](../reference/cli.md#diagnose-a-failed-command),
capture standard error.

## Get help

Ask usage questions on [scverse Discourse](https://discourse.scverse.org/)
or [report a reproducible problem](https://github.com/scverse/spatialdata-io/issues).
Include the package and producer versions, a short directory tree, your
selection, the traceback or command diagnostic and the result you expected. Remove identifying
sample data, private paths and credentials before sharing.
