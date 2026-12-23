# Dataset paths and symlinks

## Choose the input directory

Pass the directory shown in the [reader guide](../../readers/index.md). A
relative file option starts there, even when you run Python or the CLI from
a different directory. For example, with `visium("dataset/outs", fullres_image_file="slide.tif")`
the reader looks for `dataset/outs/slide.tif`. If the slide is stored
elsewhere, pass its absolute path. Relative options and paths in the dataset's
metadata cannot use `..` to escape the dataset directory.

For readers that also accept a single scan, such as [CODEX](../../readers/codex.md)
and [Akoya QPTIFF](../../readers/akoya_qptiff.md), the scan's parent directory
serves as the input directory. A relative scan follows that directory’s
symlink policy. You can also supply an absolute scan path.

## Choose a path policy

Keep the default `path_policy="strict"` for ordinary datasets. Discovered files
and relative file options must stay inside the dataset directory after
following symlinks. You can still supply an absolute file option.

When a workflow stages data using symlinks, or git-annex or DVC stores the
files in a separate cache, check the targets first. For trusted inputs,
use `path_policy="relaxed"` to allow links to external files and directories.
For example, read a staged classic Visium experiment in Python.

```python
from spatialdata_io import visium

sdata = visium("dataset/outs", path_policy="relaxed")
```

To convert the same experiment from a shell, run the following command.

```bash
python -m spatialdata_io visium --input dataset/outs --output sample.zarr --path-policy relaxed
```

With relaxed paths, sample names and file types come from the names in the dataset,
including when a cache target has no suffix. Missing required files, dangling
links and unreadable input directories still raise errors. Readers skip macOS
AppleDouble companion files (`._*`).

## Choose the boundary for a directory override

In strict mode, a relative Visium `counts_source="staged/mex"` or Steinbock
`mask_directory="selected/masks"` can contain links to other files in the
same project. An absolute directory override, including a path starting
with `~/`, sets the boundary at the selected directory’s resolved location.
This lets you select a directory elsewhere while keeping its members together.

A MERSCOPE `vpt_directory` or unpacked Pyxa mosaic always has its own
boundary, even when selected with a relative path. For example, strict
mode rejects a link from a VPT count file back to the instrument counts.

With relaxed paths, a link can occur anywhere along a staged path, including
the `staged/` parent in `staged/mex`. Relative overrides still cannot use
`..` to leave the project.

## Keep multi-file OME-TIFF images together

```{important}
Some images, including certain Xenium morphology exports, store their channels
in separate OME-TIFF files that refer to each other by name. The TIFF reader
looks for the other files beside the **real target** of the first file. Separate
symlinks into a content-addressed cache can scatter those targets and cause a
`RasterFormatError` reporting a missing TIFF source.

Materialize the members as regular files together (for example, use
`git annex unlock` or a DVC copy link type). Alternatively, link the entire
directory with the original filenames intact and use `path_policy="relaxed"`.
```
