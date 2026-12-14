(contributing-readers-and-converters)=
# Add a reader for a new format

```{index} !add a reader, !write a reader, !new format, !contribute a reader, !custom reader
```

A dataset reader maps one export to a `SpatialData` object. Start with one
documented layout and a small input you can generate offline. This guide
uses `my_format` for the Python package and `my-format` for the command.

- [See the source and test tree](#create-the-package-and-matching-tests) and [how the modules work together](#split-the-work-between-modules).
- [Choose option names and defaults](readers.md#name-and-order-options) and [find shared utilities](implementation/contracts.md#choose-a-shared-utility).
- [Write a working mask reader](implementation/rasters.md#write-a-small-mask-reader) in one Python session.

Check the [reader directory](../readers/index.md) and [open proposals](https://github.com/scverse/spatialdata-io/issues).
For another version of a supported format, [extend its discovery](readers.md#bind-format-differences-at-discovery).
For a standalone image or GeoJSON, try [Generic](../readers/generic.md).

(adding-a-new-reader)=
## Run an existing reader test

[Set up the checkout](contributing.md#installing-dev-dependencies). From
the repository root, run the ISS conversion in
`tests/integration/experimental/iss/test_cli.py`.

```bash
uv run --no-sync pytest -q --no-cov tests/integration/experimental/iss/test_cli.py -k test_conversion
```

Expect two passing cases. One converts the whole field through a staged
symlink. The other reads a mask and its table while the unselected image
is broken. Both move the input before reopening the store.

| If your format has… | Start in `src/spatialdata_io/` | Look for |
| --- | --- | --- |
| A fixed linked pair | [Curio](../readers/curio.md) in `readers/curio/` | One H5AD supplies bead circles and expression. |
| Selectable rasters and a table | [ISS](../readers/iss.md) in `experimental/iss/` | One mask supplies pixels and the ID range for a table. |
| Multiple versions, counts and points | [Xenium](reader-workflow.md) in `readers/xenium/` | Discovery binds the schema. Points and tables share the original matrix axes. |

(the-specification)=
(supported-technologies-and-specifications)=
## Describe the input and expected result

In the [feature request](https://github.com/scverse/spatialdata-io/issues/new?template=feature_request.yml),
include a file tree, producer and version, specification or observed export,
and one example call. Write one row per product before deciding how many
modules to create. For example, the [ISS field](../readers/iss.md#supported-layouts)
requires all three products by default.

| Output key | Evidence of presence | Other requirements | Independent check |
| --- | --- | --- | --- |
| `fullres_image` | `raw.ome.tif` | Same YX grid as the mask when paired | Known intensity in a named channel |
| `cell_labels` | `label.ome.tif` | Lossless integer mask | Label 7 at row 2, column 3 |
| `table` | `iss.h5ad` | Selected `cell_labels` | Observation order 7, 2 and target key `cell_labels` |

The IDs above come from the synthetic fixture. Label 11 has no table row.
That catches both positional joins and an incorrect requirement that every
mask object have expression. Also specify coordinate units, axis order,
transform direction and which products can be omitted.
[Choose selectors and output names](readers.md#public-python-api).

### Experimental readers

Discuss experimental status if evidence covers only a limited or evolving
export. Use `experimental/` in place of `readers/` in the **source package
and both test trees** below. Keep CLI and guide locations unchanged.
Use the same implementation and test standards.

(reader-architecture)=
## Create the package and matching tests

For a reader like ISS, start with `_fixtures.py` and a failing public
read in the integration suite. Create only the modules needed for the
format. Each testable `_module.py` has a matching `test_module.py`.

```text
src/spatialdata_io/
├── readers/my_format/
│   ├── __init__.py          # public exports
│   ├── _reader.py           # my_format(), option checks and assembly
│   ├── _layout.py           # Element, layout records and discover_layout()
│   ├── _rasters.py          # image and mask on a shared grid
│   ├── _schemas.py          # field types and validity rules
│   └── _tables.py           # table loading, alignment and linkage
└── _cli/commands/my_format.py

tests/
├── unit/
│   ├── readers/my_format/
│   │   ├── __init__.py
│   │   ├── test_reader.py   # invalid option combinations before I/O
│   │   ├── test_layout.py   # file selection and overrides
│   │   ├── test_rasters.py  # axes, calibration and mask dtype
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

In `readers/my_format/__init__.py`, expose the function under the package
name. Keep implementation helpers private.

```python
"""Read a My Format export."""

from __future__ import annotations

from spatialdata_io.readers.my_format._reader import my_format

__all__ = ["my_format"]
```

Use absolute imports, `from __future__ import annotations`, concrete
types and [module docstrings](readers.md#write-module-docstrings).
Declare direct runtime imports in `pyproject.toml`. Keep optional dependencies
inside the feature that needs them.

(implement-the-first-working-conversion)=
## Split the work between modules

For the mask and table selection, the reader calls discovery and two
builders. Each imports only the helpers it needs. Keep shared utilities
independent of individual readers.

```text
Python caller or CLI command
└── _reader.my_format()
    ├── _layout.discover_layout() → paths
    ├── _rasters.read_rasters()   → image
    ├── _tables.read_table()      → _schemas, table
    └── provenance.set_reader_provenance(result.attrs, ...)
```

1. **Validate the request** in `_reader.py`. Use the shared [selection and
   raster options](readers.md#public-python-api). Reject a table without
   its required target before opening the root.
2. **Resolve inputs once** in `_layout.py`. Return a frozen, slotted record
   with [validated paths](implementation/contracts.md#resolve-artifacts).
   For the mask and table selection, leave the intensity file untouched.
   Use separate layout records when a mode changes which inputs must exist.
3. **Build the target** in `_rasters.py`. Return the lazy mask and its
   native dtype. The reader passes the dtype and emitted key to
   `_tables.py`. That module can check the ID range without reopening
   the TIFF or computing its pixels. The following lines from ISS show
   exactly which inputs cross that boundary.

   ```{literalinclude} ../../src/spatialdata_io/experimental/iss/_reader.py
   :language: python
   :start-at: tables["table"], duplicates = read_table(
   :end-before: if duplicates:
   :dedent: 8
   ```
4. **Build the table** in `_tables.py`. Call `_schemas.py` for field rules.
   Align observations and features before filtering. Finalize annotations,
   normalize owned expression and [link the table once](implementation/tables.md#choose-the-table-target).
5. **Assemble and return** in `_reader.py`. Add [provenance](implementation/contracts.md#read-metadata-and-attach-provenance).
   Report any collected warnings after successful assembly.

[Report errors and warnings](implementation/contracts.md#errors-and-warnings)
where the cause is known. A required output must never disappear silently.

If two outputs need the same data, read it once and pass the relevant
values to both builders. In Curio, `_tables.build_beads()` reads the H5AD,
then passes positions and IDs to `_geometry.make_circles()`. Neither
builder imports the public reader. For versioned declarations, multiple
count sources, transcripts or transforms, see the [module responsibility table](readers.md#implement-one-path-from-layout-to-result).
Keep vendor meaning local and [reuse the shared decoders](implementation/contracts.md#choose-a-shared-utility).

(updating-the-cli-for-readers-and-converters)=
## Connect Python to the command line

Follow the [registration table](readers.md#expose-document-and-verify-the-reader)
for package exports, command discovery, pytest markers and documentation.
Import the reader inside `my_format_command`. Translate options with the
[shared Click decorators](readers.md#match-the-cli-to-the-python-reader)
and call `write()` on the returned object.

For example, the following command corresponds to
`iss("field", elements=("cell_labels", "table"))` followed by a write.

```bash
python -m spatialdata_io iss -i field -o cells.zarr \
    --elements cell_labels --elements table
```

(what-to-test)=
(testing-multiple-versions)=
(testing-auxiliary-functions)=
(testing-that-the-visualization-and-table-annotations-are-correct)=
## Verify the result

- Write one synthetic fixture per supported layout under `tmp_path`.
  [Test each rule at its owner](testing.md#organize-reader-tests).
  Include malformed selected input and a broken **unselected** file.
- Compare a known pixel, vertex or centroid with its source ID. Check
  exact keys, values, units, order and links in Python and after a real
  CLI conversion. [See the complete round trip](reader-workflow.md).
- Check `--help`, typed arguments and a nonzero exit on failure. Run
  [registration checks](testing.md#check-reader-registration) and
  [focused checks with coverage](testing.md#verify-a-reader-change).

(wrap-up-checklist)=
## Before opening a pull request

- [ ] Link the issue, specification and tested layouts. State limitations and any changes to scientific interpretation.
- [ ] Verify exports, CLI defaults, examples and at least 90% branch-aware reader coverage.
- [ ] Add [tested docstrings](testing.md#test-public-api-examples), a [reader guide](readers.md#write-a-reader-guide), API and navigation entries, and a changelog entry.
- [ ] Run [repository checks](testing.md#run-the-broader-checks) and [build the docs](contributing.md#building-the-docs-locally). Report which tests and datasets you used.

(adding-tests-small-data-vs-real-data)=
(download-and-contribute-test-data)=
(when-small-public-test-datasets-are-available)=
(the-importance-of-public-data-and-permissive-licenses)=
## Share example data

Keep synthetic tests offline. [Register public data](datasets.md#register-a-dataset)
for independent checks. Record source, licence, producer version and checksums.
With permission, use the [SpatialData Submissions community](https://zenodo.org/communities/scverse-spatialdata-submissions/)
to publish a sample.

(folder-structure)=
(the-download-py-script)=
(the-to-zarr-py-script)=
(when-only-real-large-public-data-is-available)=
### Large public datasets

Prefer a representative subset or an opt-in fixture. See
[spatialdata-sandbox](https://github.com/giovp/spatialdata-sandbox) for
full download and conversion scripts.

### When only private data is available

The project needs a maintainable public example. If a launch is imminent,
[contact the maintainers privately](https://scverse.zulipchat.com/#narrow/channel/443514-spatialdata-dev)
to arrange review. Keep private data and credentials out of issues and commits.

(adding-a-new-converter)=
(add-a-converter)=
(bug-tracking)=
(report-a-reader-bug)=
## Related contributions

[Add a converter](readers.md#add-a-converter) or [report a reader bug](contributing.md#report-a-reader-bug).
