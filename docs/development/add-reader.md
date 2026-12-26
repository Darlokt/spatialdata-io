# Add a reader for a new format

```{index} !add a reader, !write a reader, !new format, !contribute a reader, !custom reader
```

Start with one layout and a small export you can generate offline.
Follow [10x Visium](../readers/visium.md) from counts to a linked spot table.
Replace `my_format` and `my-format` below with your package and command names.

Check the [reader directory](../readers/index.md) and [open proposals](https://github.com/scverse/spatialdata-io/issues)
first. For a new version of a supported format, [extend its discovery](readers.md#bind-format-differences-at-discovery).
For a standalone image or GeoJSON, try [Generic](../readers/generic.md).

## Run an existing reader test

[Set up the checkout](contributing.md#installing-dev-dependencies).
From the repository root, run the two Visium conversions.

```bash
uv run --no-sync pytest -q --no-cov tests/integration/readers/visium/test_reader.py::TestVisium::test_staged_cli_matches_python
```

Expect two passes. One case converts the default slide. The other selects
spots and two images while a third, unselected image is broken. Both move
the source before reopening the store. Start with the reader closest to
your format.

| Your export | Example under `src/spatialdata_io/` | What to follow |
| --- | --- | --- |
| Fixed linked pair | [Curio](../readers/curio.md) in `readers/curio/` | One H5AD supplies bead circles and expression. |
| Spots and previews | [Visium](../readers/visium.md#selecting-elements) in `readers/visium/` | One selector returns circles and a linked table. Preview images are independent. |
| Multichannel images | [MACSima](../readers/macsima.md) in `readers/macsima/` | Filter cycles and register planes before building the channels. |
| Multiple versions, counts and points | [Xenium](reader-workflow.md) in `readers/xenium/` | Discovery selects the schema. Parquet and CSV transcripts use the matrix axes. |

## Describe the input and expected result

Include a file tree, producer and version, format evidence and an example
call in the [feature request](https://github.com/scverse/spatialdata-io/issues/new?template=feature_request.yml).
Describe each output's [dependencies](readers.md#choose-how-callers-select-outputs),
units, axis order and transform direction.

The Visium fixture in `tests/integration/readers/visium/_fixtures.py`
writes a filtered matrix, four positions and two previews. By default
the reader requires spots and includes available previews.

| Product | Required inputs | Independent check |
| --- | --- | --- |
| `spots` | Counts, positions, scale factors and a library ID from the HDF5 file in this fixture | Three matrix barcodes give three circles and three rows. The fourth position has no counts. |
| `hires_image` | High-resolution PNG and scale factors | One preview pixel spans two full-resolution pixels. |
| `lowres_image` | Low-resolution PNG and scale factors | One preview pixel spans four full-resolution pixels. |

### Experimental readers

Discuss experimental status if evidence covers only a limited or evolving
export. Substitute `experimental/` for `readers/` in the source package
and both test trees below. CLI and guide locations stay the same.
Use the same implementation and test standards.

## Create the package and matching tests

Start with `_fixtures.py`, `test_reader.py`, `__init__.py` and `_reader.py`.
Add other modules as needed. A format with spots and images might use this tree.

```text
src/spatialdata_io/
├── readers/my_format/
│   ├── __init__.py          # public exports
│   ├── _reader.py           # my_format(), option checks and assembly
│   ├── _layout.py           # Element, layout records and discover_layout()
│   ├── _images.py           # preview images and their transforms
│   ├── _geometry.py         # spot circles on the shared grid
│   ├── _schemas.py          # field types and validity rules
│   └── _tables.py           # table loading, alignment and linkage
└── _cli/commands/my_format.py

tests/
├── unit/
│   ├── readers/my_format/
│   │   ├── __init__.py
│   │   ├── test_reader.py   # invalid option combinations before I/O
│   │   ├── test_layout.py   # file selection and overrides
│   │   ├── test_images.py   # axes and calibration
│   │   ├── test_geometry.py # spot coordinates and radii
│   │   ├── test_schemas.py  # field and identifier rules
│   │   └── test_tables.py   # sparse storage, row order and links
│   └── cli/commands/test_my_format.py
└── integration/readers/my_format/
    ├── __init__.py
    ├── _fixtures.py         # deterministic export writers
    ├── test_reader.py       # public reads, examples and CLI round trips
    └── test_data.py         # only for registered downloads

docs/readers/my_format.md
```

### Write the first test

Start with one product and a known landmark. Run this example with
the Visium fixture or substitute your own reader, files and expected values.

```python
from __future__ import annotations

from pathlib import Path

from spatialdata.models import get_table_keys

from spatialdata_io import visium
from tests.integration.readers.visium._fixtures import write_spots


def test_spots(tmp_path: Path) -> None:
    write_spots(tmp_path)
    result = visium(tmp_path, elements=("spots",))
    assert not result.images
    table = result.tables["table"]
    circles = result.shapes["spot_circles"]
    assert get_table_keys(table) == ("spot_circles", "region", "spot_id")
    assert table.obs["spot_id"].tolist() == circles.index.tolist() == ["barcode-a", "barcode-b", "barcode-c"]
    assert table["barcode-a", "gene-a"].X[0, 0] == 1
    assert circles.geometry.loc["barcode-a"].coords[0] == (20, 10)
```

The position file gives row 10 and column 20. The circle must use XY
order. Checking a count for the same barcode also catches a row swap
that leaves the IDs unchanged.

### Expose the function

Define `my_format()` in `_reader.py` with the [public signature and defaults](readers.md#public-python-api).
In `src/spatialdata_io/readers/my_format/__init__.py` export only the public operation.

```python
"""Read a My Format export."""

from __future__ import annotations

from spatialdata_io.readers.my_format._reader import my_format

__all__ = ["my_format"]
```

Before testing the public import, [export the function](readers.md#expose-document-and-verify-the-reader)
from the lazy package root for a stable reader or from
`spatialdata_io.experimental` for an experimental reader. Then run the
test from the repository root as you implement the read.

```bash
uv run --no-sync pytest -q --no-cov tests/integration/readers/my_format/test_reader.py
```

## Split the work between modules

For a complete single-output implementation, [build a mask reader](implementation/rasters.md#write-a-small-mask-reader).
For the spot selection above, follow these steps in `readers/visium/`.

1. In `_reader.py`, [validate the selection](readers.md#choose-how-callers-select-outputs).
   Reject a counts override for a preview-only request before opening any files.
2. Call `_layout.discover_layout()` once. The `SpatialLayout` for this
   selection holds a `SpotSource` and the [validated path](implementation/contracts.md#resolve-artifacts)
   to the scale factors. Leave the preview pixels unread.
3. Build one `Grid` from the scale factors, dataset ID and any calibrated
   spacing. A selected preview and the circles must agree on this grid.
4. In `_tables.build_spots()`, align positions to matrix barcodes. Use the
   same ordered XY centres for `_geometry.make_circles()` and the table.
   [Link the table once](implementation/tables.md#choose-the-table-target)
   using the final circle index.
5. In `_reader.py`, assemble the selected elements and
   [record provenance](implementation/contracts.md#read-metadata-and-attach-provenance).

[Report errors](implementation/contracts.md#errors-and-warnings) at the source.
For other layouts see [module responsibilities](readers.md#implement-one-path-from-layout-to-result)
and [shared utilities](implementation/contracts.md#choose-a-shared-utility).

## Connect Python to the command line

In `_cli/commands/my_format.py` import the reader inside `my_format_command`.
Use [shared Click decorators](readers.md#match-the-cli-to-the-python-reader)
to translate repeatable options. Pass writer options only to `write()`.
[Register the reader](readers.md#expose-document-and-verify-the-reader)
in Python, the CLI, pytest and the docs. Declare direct dependencies in
`pyproject.toml`. Import optional packages inside the feature that needs them.

To try the same spot selection from the repository root, create a fresh
`visium-demo` directory. The earlier pytest run used a temporary directory.

```bash
uv run --no-sync python - <<'PYTHON'
from pathlib import Path
from tests.integration.readers.visium._fixtures import write_spots

root = Path("visium-demo/outs")
root.mkdir(parents=True)
write_spots(root)
PYTHON
uv run --no-sync python -m spatialdata_io visium \
    -i visium-demo/outs -o visium-demo/spots.zarr --elements spots
```

The store should contain only `table` and `spot_circles`.

## Verify the result

- [Test one fixture per supported layout](testing.md#organize-reader-tests).
  Break a selected file and check the failure. Break an unselected file
  and check that the requested outputs still match.
- [Test both guide tabs and the printed check](testing.md#test-a-reader-guide).
  [Reopen the CLI store](reader-workflow.md#check-the-stored-result)
  and compare keys, values, units, order and links with the fixture.
- [Check command help and typed arguments](testing.md#check-reader-registration).
  Verify a nonzero exit on failure.

## Before opening a pull request

- [ ] Link the issue, specification and tested layouts. State limitations and any scientific changes.
- [ ] Confirm exports, CLI defaults and [at least 90% branch-aware reader coverage](testing.md#verify-a-reader-change).
- [ ] Add [tested public examples](testing.md#test-public-api-examples), [module docstrings](readers.md#write-module-docstrings), a [reader guide](readers.md#write-a-reader-guide), API and navigation entries, and a changelog entry.
- [ ] Run [repository checks](testing.md#run-the-broader-checks) and [build the docs](contributing.md#building-the-docs-locally). Report which tests and datasets you used.

## Share example data

Keep synthetic tests offline. [Register public data](datasets.md#register-a-dataset)
for independent checks. Record source, licence, producer version and checksums.
With permission, use the [SpatialData Submissions community](https://zenodo.org/communities/scverse-spatialdata-submissions/)
to publish a sample.

### Large public datasets

Prefer a representative subset or an opt-in fixture. See
[spatialdata-sandbox](https://github.com/giovp/spatialdata-sandbox) for
full download and conversion scripts.

### When only private data is available

The project needs a maintainable public example. If a launch is imminent,
[contact the maintainers privately](https://scverse.zulipchat.com/#narrow/channel/443514-spatialdata-dev)
to arrange review. Keep private data and credentials out of issues and commits.

## Related contributions

[Add a converter](readers.md#add-a-converter) or [report a reader bug](contributing.md#report-a-reader-bug).
