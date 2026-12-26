# Command-line interface (CLI)

```{index} !CLI, !command line
```

Run these commands in the Python environment where you
[installed spatialdata-io](../getting-started/installation.md#check-the-installation).

Reader commands convert local input to a SpatialData Zarr store. Choose a new
output directory. Only Generic can append to a compatible store.
The [experimental Atera writers](../writers/atera.md) write
individual Parquet or ZIP files instead.

[Find a command and its options](#commands-and-options) or [automate a batch](../user-guide/automation.md).

## Convert a dataset

[Download and extract the small Xenium experiment](../getting-started/first-conversion.md#get-the-experiment).
From the directory containing `mouse-ileum/`, save just the expression table
and its cell mask. Choose a new destination.

```bash
python -m spatialdata_io xenium --input mouse-ileum --output cells-cli.zarr \
    --elements table --elements cell_labels
```

After the command succeeds, verify the store in Python.

```python
from spatialdata import read_zarr
from spatialdata.models import get_table_keys

stored = read_zarr("cells-cli.zarr")
cells = stored.tables["table"]
print(cells.shape)
print(get_table_keys(cells))
```

The sample contains 23 cells and 5,006 features. The second line prints
`('cell_labels', 'region', 'label_id')`. Each row's `label_id` identifies a
cell in the `cell_labels` mask. The [full tutorial](../getting-started/first-conversion.md)
also reads images, boundaries and transcripts.
If you see `no parent found for` a label, [check its table link](../user-guide/troubleshooting.md#no-parent-found-for-a-label).

## Adapt the command to your files

Find the expected input layout in the [reader guides](../readers/index.md).
Use `--help` to list commands or see the options and defaults for one reader.

```bash
python -m spatialdata_io --help
python -m spatialdata_io visium-hd --help
```

Use `--elements` when you can choose products independently. Curio and
Generic have fixed outputs. [Compare selection modes](../user-guide/spatialdata/selection.md).

| Task | Command-line syntax |
| --- | --- |
| Choose the source and destination | Pass `--input` (`-i`) and `--output` (`-o`). Quote paths containing spaces. |
| Discover available outputs | Pass `--elements all` once, alone. Missing products are skipped. A present product with a missing dependency fails the conversion. |
| Select outputs | Repeat `--elements` once per product. The selection replaces the default set. Include any required target for a linked table. |
| Select an unlinked table | Atera, seqFISH and Xenium accept `--elements table --table-target none`. To keep the default link, use `--elements table --elements cell_labels`. |
| Set image chunks | Pass one size to apply to all axes or repeat the option in CYX order, for example `--chunks 1 --chunks 256 --chunks 256`. Volume commands also accept CZYX order. |
| Translate Python names | Use hyphens for command and option names. For example, `visium_hd` becomes `visium-hd` and `bin_sizes` becomes `--bin-sizes`. Keep values such as `cell_labels` unchanged. |
| Pass a sequence | Repeat the option for each value. For example, use `--bin-sizes 8 --bin-sizes 16` for two Visium HD resolutions in µm. |
| Choose resolution | Use `--scale-factors none` for one scale or repeat `--scale-factors 2` for successive reductions. See [raster options](../user-guide/spatialdata/rasters.md). |
| Read staged files | Relative overrides and discovered files resolve inside the dataset by default. Explicit absolute overrides may point elsewhere. See [paths and symlinks](../user-guide/spatialdata/paths.md) before using `--path-policy relaxed`. |

Most dataset commands take a directory. [CODEX](../readers/codex.md) and
[Akoya QPTIFF](../readers/akoya_qptiff.md) also accept individual scans.
[Generic](../readers/generic.md#coordinate-systems-and-stores) takes a single
file and requires `--coordinate-system`. Use `--append` with Generic to add
an unused key to an existing store.

```{important}
Keep the input available until the command finishes. In a script or workflow,
publish the output only on exit status zero. A failed write can leave a
partial store. [Troubleshoot a conversion](../user-guide/troubleshooting.md)
```

## Diagnose a failed command

The CLI writes diagnostics to standard error. Click returns status `2`
when it rejects the command syntax or an option value. A format or
filesystem error during conversion returns status `1` with the reason and
any source notes. Other failures can also return `1` and include a Python
traceback. Keep stderr with the failed sample's logs.

Use the exit status to decide whether to publish a result. For recovery
that depends on the kind of failure, use the [Python exceptions](api.md#format-errors).
The wording of stderr can change.

## Output encoding

Commands that write images or labels accept `--raster-compressor CODEC LEVEL`.
Choose `lz4` or `zstd` and an integer from `0` to `9`. The setting applies to
every image and label at every pyramid level. Omit it to use the SpatialData
writer default.

Commands that write shapes accept `--shapes-geometry-encoding wkb` or
`--shapes-geometry-encoding geoarrow`. SpatialData defaults to WKB for
compatibility with GeoParquet readers. GeoArrow can promote polygons to
multipolygons within a mixed geometry column. Choose this option when your
downstream tools support GeoArrow.

For example, write the full tutorial dataset with Zstandard compression
and the default shape encoding.

```bash
python -m spatialdata_io xenium -i mouse-ileum -o compressed.zarr --raster-compressor zstd 3
```

With Generic, the compression flag applies to images and the geometry flag
applies to GeoJSON. When appending, the option applies to the new element.

## Commands and options

```{contents}
:local:
:depth: 1
:backlinks: none
:class: command-index
```

```{eval-rst}
.. click:: spatialdata_io.__main__:cli
    :prog: python -m spatialdata_io
    :nested: full
    :hide-header:
```
