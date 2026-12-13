(from-a-reader-selection-to-a-zarr-store)=
# Trace a reader from Python to Zarr

Follow one selection through a reader, its command and the saved result.
Use a [development checkout](contributing.md#installing-dev-dependencies)
with test dependencies. This example creates its input locally. For a first
conversion without a checkout, use the [sample dataset tutorial](../getting-started/first-conversion.md).

## Run the reader offline

Suppose a workflow needs expression and a circle for each cell. The
[Xenium reader](../readers/xenium.md) can return just those two elements.
The table normally annotates a mask, so select its target explicitly.

### Create a synthetic export

Start Python with `uv run --no-sync python` at the repository root.
Use a fresh `reader-demo` directory. The fixture writer creates a small
Xenium Onboard Analysis 3.0 bundle and returns the expected identifiers.

```python
from pathlib import Path

from spatialdata_io import xenium
from tests.integration.readers.xenium._fixtures import XOA_3_0, write_xenium_bundle

demo = Path("reader-demo")
demo.mkdir()
bundle = write_xenium_bundle(demo / "outs", XOA_3_0)
cells = xenium(demo / "outs", elements=("table", "cell_circles"), table_target="cell_circles")
assert list(cells.tables["table"].obs["cell_id"]) == list(bundle.cell_ids)
print(sorted(cells.shapes))
```

You should see `['cell_circles']`. The identifiers come from the fixture,
so the check can catch an incorrect mapping even if both the table and
the circles use the same wrong IDs.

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

### Discover products in a variable bundle

Use `xenium(demo / "outs", elements="all")` or `--elements all` for a conversion
whose outputs can vary with the bundle. A cells file supplies circles.
Together with a count matrix it also supplies a table. Without a cells
file, the matrix can still supply axes for transcripts. Native archive
metadata determines whether the masks are usable. The table still needs
its chosen target. Keep the explicit selection above when a downstream
task depends on those two exact products.

## Run a workflow task

Run the matching command in a shell at the repository root. For a
[Nextflow task](../user-guide/automation.md#stage-a-nextflow-task), substitute
the staged input path and declare the Zarr directory as the task output.

```bash
python -m spatialdata_io xenium \
    --input reader-demo/outs --output reader-demo/cells.zarr \
    --elements table --elements cell_circles \
    --table-target cell_circles
```

The command in `_cli/commands/xenium.py` translates the repeatable options
and calls the same reader. Writer options apply to `write()`. Keep the
input accessible until writing finishes, since lazy tasks can reopen files.
For a staged directory containing links to external files, review the
[path policy](../user-guide/spatialdata/paths.md) before choosing `--path-policy relaxed`.
A missing requested product fails the task. Propagate its exit status.

### Check the stored result

Back in the same Python session, check that the command preserved the
counts, observation order and links to the circles.

```python
from spatialdata import read_zarr
from spatialdata.models import get_table_keys

stored = read_zarr(demo / "cells.zarr")
table = stored.tables["table"]
assert table.obs_names.equals(cells.tables["table"].obs_names)
assert table.var_names.equals(cells.tables["table"].var_names)
assert (table.X != cells.tables["table"].X).nnz == 0
assert get_table_keys(table) == ("cell_circles", "region", "cell_id")
assert set(table.obs["cell_id"]) == set(stored.shapes["cell_circles"].index)
print(get_table_keys(table))
```

The expected result is `('cell_circles', 'region', 'cell_id')`.
When adapting the test, choose a known source ID and check where it lands
in the target. For lazy label images, check a small region around a known
pixel instead of loading the entire mask.

The corresponding workflow in `tests/integration/readers/xenium/test_cli.py`
also selects secondary analysis and verifies that the metadata survives a
round trip. See [reader design](readers.md) and [testing](testing.md).
