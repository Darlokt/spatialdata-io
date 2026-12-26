# Trace a reader from Python to Zarr

Create a small Xenium export, read expression and one circle per cell in
Python, then run the same selection through the CLI. Reopen the store and
check a known cell's position, counts and link.

Use a [development checkout](contributing.md#installing-dev-dependencies)
with test dependencies. For a first conversion without a checkout,
try the [sample dataset tutorial](../getting-started/first-conversion.md).

## Run the reader offline

The [Xenium table](../readers/xenium.md#selecting-elements) normally links
to `cell_labels`. To link it to circles instead, request `cell_circles`
in `elements` and set `table_target="cell_circles"`.

### Create a synthetic export

From the repository root, start `uv run --no-sync python`. Keep this
session open for the final check. Use a fresh `reader-demo` directory.
The fixture writes four cells in the Xenium Onboard Analysis 3.0 layout.

```python
from pathlib import Path

from spatialdata_io import xenium
from tests.integration.readers.xenium._fixtures import XOA_3_0, write_xenium_bundle

demo = Path("reader-demo")
demo.mkdir()
bundle = write_xenium_bundle(demo / "outs", XOA_3_0)
cells = xenium(
    demo / "outs",
    elements=("table", "cell_circles"),
    table_target="cell_circles",
)
assert cells.tables["table"].obs["cell_id"].tolist() == list(bundle.cell_ids)
print(sorted(cells.shapes))
```

Expect `['cell_circles']`. The IDs come from the fixture, so the assertion
catches an incorrect mapping even when both outputs agree with each other.

## Follow the inputs

Trace this call in `src/spatialdata_io/readers/xenium/`.

| Where | What happens for this selection |
| --- | --- |
| `_reader._validate_selection()` | Omitting `cell_circles` while targeting it would fail before opening the dataset. |
| `_layout.discover_layout()` | The fixture's experiment format version `5.0.0` selects the polygon-set family. A `TableSource` pairs `cells.parquet` with `cell_feature_matrix.h5`. |
| `_reader._segmentation()` | The optional `cells.zarr.zip` supplies IDs and summaries for the table. Mask pixels and morphology TIFFs stay unread. |
| `_reader._read_expression()` and `_tables.reconcile_cells()` | Read the cells once for both outputs. Decode sparse counts and require the same IDs in order across cells, barcodes and the native store. |
| `_geometry.make_circles()` | Index vendor centroids by `cell_id`. A radius of `sqrt(cell_area / π)` in µm preserves the measured area. |
| `_tables.TableData.assemble()` | Finalize observations and check the link against the circle index. `_reader.py` assembles the result and records provenance. |

### Discover products in a variable bundle

Use `elements="all"` or `--elements all` when the set of outputs may vary.
Cells supply circles. Cells plus a count matrix also select a table, which
still needs its target. A matrix alone can supply axes for transcripts.
Keep the explicit selection when downstream tasks depend on exactly two
outputs. See [partial exports](../readers/xenium.md#xenium-ranger-and-stripped-deposits).

## Run a workflow task

In a second terminal at the repository root, use the same environment.
If the virtual environment is inactive, prefix the command with
`uv run --no-sync`. The Python read left the destination free.

```bash
python -m spatialdata_io xenium \
    --input reader-demo/outs --output reader-demo/cells.zarr \
    --elements table --elements cell_circles \
    --table-target cell_circles
```

`src/spatialdata_io/_cli/commands/xenium.py` translates the repeated
`--elements` flags into a sequence and calls the same reader. Writer
options go to `write()`.

For a [Nextflow task](../user-guide/automation.md#stage-a-nextflow-task),
substitute the staged path and declare the Zarr directory as output.
Keep inputs available until writing finishes. Check the
[path policy](../user-guide/spatialdata/paths.md) for external symlinks.
Propagate a nonzero exit status and publish the store only on success.

### Check the stored result

Return to the first Python session. The first fixture cell is centred at
XY (6, 5) in morphology pixels. At 0.2125 µm per pixel, its circle centre
should be (1.275, 1.0625) in `global` µm. Look it up by the fixture ID.

```python
import numpy as np
from scipy.sparse import csr_array
from spatialdata import read_zarr
from spatialdata.models import get_table_keys
from spatialdata.transformations import get_transformation

stored = read_zarr(demo / "cells.zarr")
table = stored.tables["table"]
circles = stored.shapes["cell_circles"]
assert table.obs_names.equals(cells.tables["table"].obs_names)
assert table.var_names.equals(cells.tables["table"].var_names)
assert (table.X != cells.tables["table"].X).nnz == 0
assert (table.X != csr_array(bundle.expected_expression())).nnz == 0
assert get_table_keys(table) == ("cell_circles", "region", "cell_id")
assert table.obs["cell_id"].tolist() == circles.index.tolist() == list(bundle.cell_ids)
centre = circles.geometry.loc[bundle.cell_ids[0]]
to_global = get_transformation(circles, to_coordinate_system="global")
xy = to_global.to_affine_matrix(("x", "y"), ("x", "y")) @ [centre.x, centre.y, 1]
np.testing.assert_allclose(xy[:2], [1.275, 1.0625])
print(get_table_keys(table))
```

Expect `('cell_circles', 'region', 'cell_id')`. The first name identifies
the target. The others name observation columns. For a lazy mask, check a
small crop around a known pixel.

Run the whole example offline with one test.

```bash
uv run --no-sync pytest -q --no-cov tests/integration/test_tutorials.py::test_developer_reader_workflow
```

For secondary analysis and metadata checks, see
`tests/integration/readers/xenium/test_cli.py`. For a new reader,
[test both guide tabs and the printed check](testing.md#test-a-reader-guide).
