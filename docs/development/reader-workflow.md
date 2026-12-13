# From a reader selection to a Zarr store

Suppose a workflow needs expression and a circle for each cell. The
[Xenium reader](../readers/xenium.md) can return just those two elements.
The table normally annotates a mask, so select its target explicitly.

```python
from spatialdata_io import xenium

cells = xenium("outs", elements=("table", "cell_circles"), table_target="cell_circles")
```

## Follow the inputs

Trace `src/spatialdata_io/readers/xenium/` in dependency order.

1. **Validate the request.** `_reader.py` checks that `table_target` is among
   the requested elements. Omitting `cell_circles` here would fail before
   opening the dataset.
2. **Resolve the sources.** `_layout.discover_layout()` reads the experiment
   declaration, binds the family-specific column types and selects a
   `TableSource` with a cells file and count matrix. The same cells file
   supplies both the table annotations and the circle geometry. There is
   no need to open a morphology TIFF or read any mask pixels.
3. **Check identity.** `_counts.py` decodes the sparse expression and its
   axes. `_tables.reconcile_cells()` checks the cell IDs against the matrix
   barcodes and any selected native identities. Equal row counts alone could
   hide a different population.
4. **Build the target.** `_geometry.make_circles()` uses the cell centroids
   and chooses a radius of `sqrt(cell_area / π)` in micrometres. The shape
   index identifies cells. Multiple nuclei belonging to one cell would be
   unsuitable as a one-to-one target.
5. **Link and assemble.** `_tables.py` finalizes the annotations and links
   the table to `cell_circles` through `region` and `cell_id`. `_reader.py`
   assembles the result and records metadata and provenance. The Python
   call returns without writing any files.

## Discover products in a variable bundle

Use `xenium("outs", elements="all")` or `--elements all` for a conversion
whose outputs can vary with the bundle. A cells file supplies circles.
Together with a count matrix it also supplies a table. Without a cells
file, the matrix can still supply axes for transcripts. Native archive
metadata determines whether the masks are usable. The table still needs
its chosen target. Keep the explicit selection above when a downstream
task depends on those two exact products.

## Run a workflow task

Use the following shell command as the body of a script or a Nextflow task.
Stage the complete dataset directory as `outs`, install `spatialdata-io` in
the task environment and declare `cells.zarr` as the output directory.
Keep the sample ID alongside the task input and output. Every task can use
the same keys in its own store.

```bash
python -m spatialdata_io xenium \
    --input "outs" --output "cells.zarr" \
    --elements table --elements cell_circles \
    --table-target cell_circles
```

The command in `_cli/commands/xenium.py` translates the repeatable options
and calls the same reader. Writer options apply to `write()`. Keep the
input accessible until writing finishes, since lazy tasks can reopen files.
For a staged directory containing links to external files, review the
[path policy](../user/paths.md) before choosing `--path-policy relaxed`.
A missing requested product fails the task. Propagate its exit status.

## Check the stored result

Open the store in the task directory. The table must reference the actual
circle keys, including after serialization.

```python
from spatialdata import read_zarr
from spatialdata.models import get_table_keys

stored = read_zarr("cells.zarr")
table = stored.tables["table"]
assert get_table_keys(table) == ("cell_circles", "region", "cell_id")
assert set(table.obs["cell_id"]) == set(stored.shapes["cell_circles"].index)
```

The corresponding workflow in `tests/integration/readers/xenium/test_cli.py`
also selects secondary analysis and verifies that the metadata survives a
round trip. See [reader design](readers.md) and [testing](testing.md).
