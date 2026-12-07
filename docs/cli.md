# Command-line reference

Run the CLI with the Python environment where you installed spatialdata-io.
List the available commands or inspect a reader's options with:

```bash
python -m spatialdata_io --help
python -m spatialdata_io xenium --help
```

Dataset commands take an input directory and write a SpatialData Zarr store.
The `atera` command opens the 2D focus image and cell labels by default. Use `--include-table` for sparse counts and `--morphology-3d-level 0` for the 3D stack at its finest XY resolution. [Atera reader guide](readers/atera.md)

For `merscope`, repeat `--polygon-z-layer` to request source outlines at specific planes. Mosaic planes are selected independently with `--z-layers`. [MERSCOPE reader guide](readers/merscope.md#cell-boundaries-and-coordinates)

CODEX and PhenoCycler also accept an individual scan as input. The `pyxa` command
accepts `--label-level` to write `cell_labels` on a native mosaic grid. The highest
label ID wins where outlines overlap at a voxel centre.
Readers with `--scale-factors` size their pyramids by chunks by default.
Pass `--scale-factors none` for one scale or repeat the option with integer
factors to specify each coarser level.
[Pyxa reader guide](readers/pyxa.md) · [Pyramid options](user/rasters.md)
The `generic` command takes a single file and can also append an element to a
store. For the expected input layout and interpretation of the output, see the
[reader guides](readers/index.md). For datasets stored with git-annex or DVC,
see [dataset paths and symlinks](user/paths.md).

```{eval-rst}
.. click:: spatialdata_io.__main__:cli
    :prog: python -m spatialdata_io
    :nested: full
```
