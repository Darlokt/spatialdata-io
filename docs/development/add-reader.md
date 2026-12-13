(contributing-readers-and-converters)=
# Add a reader for a new format

```{index} !add a reader, !write a reader, !new format, !contribute a reader, !custom reader
```

A dataset reader turns an instrument or pipeline export into a `SpatialData`
object. Start with one documented layout and a small input you can generate
in a test. You can develop and test the reader offline.

Check the [reader directory](../readers/index.md) and [open proposals](https://github.com/scverse/spatialdata-io/issues)
first. If a reader already handles this technology, [extend its layout detection](readers.md#bind-format-differences-at-discovery).
For a standalone TIFF or GeoJSON, try the [generic reader](../readers/generic.md).
For a translation between data models, see [converters](#add-a-converter).

(adding-a-new-reader)=
## Run an existing reader test

[Set up your checkout](contributing.md#installing-dev-dependencies), then run
this example from the repository root.

```bash
uv run --no-sync pytest -q --no-cov tests/integration/readers/curio \
    -k test_staged_cli_matches_python
```

This test creates a three-bead sample, runs the CLI with and without analysis
reports, reopens the stores and compares them with Python results. It also
checks a staged symlink. You should see one passing test without downloading data.

Choose the closest example for your format. Source paths are relative to
`src/spatialdata_io/`.

| Your input | Reader package | What to look for |
| --- | --- | --- |
| H5AD with coordinates | `readers/curio/` | How `_layout.py` selects companion files and `_tables.py` links beads to circles. [Curio outputs](../readers/curio.md#output) |
| TIFF image, mask and optional table | `experimental/iss/` | How to select products and check the table target without loading the mask. [ISS inputs](../readers/iss.md#input) |
| Multiple export versions or output choices | `readers/xenium/` | [Follow a selection through Python, the CLI and a reopened store](reader-workflow.md). |

(the-specification)=
(supported-technologies-and-specifications)=
## Describe the input and expected result

Open a [feature request](https://github.com/scverse/spatialdata-io/issues/new?template=feature_request.yml)
or comment on the existing issue. Include a small directory tree, the producer
and version, a link to the specification or release notes, and one example of
what a user should be able to read. Identify required files and optional
companions. If the specification is unpublished, describe what you observed
and [contact the maintainers](#when-only-private-data-is-available) about access.

Write down one result you can verify independently. For example, if the
first expression row belongs to cell `42`, which mask pixel should contain
`42`? Which coordinates refer to pixels, and which to micrometres? Use
different cell IDs and row numbers so a positional join would fail the test.
See [coordinate systems](../user-guide/spatialdata/coordinates.md) and [choosing test cases](testing.md#choose-cases-that-distinguish-behavior).

### Experimental readers

If the layout is still evolving or the evidence covers only a limited export,
discuss experimental status in the issue. Document the supported subset and
test it just as you would a stable reader. Experimental readers use
`spatialdata_io.experimental` and identify themselves in CLI help and the
[reader directory](../readers/index.md#experimental-readers).

(reader-architecture)=
## Implement the first working conversion

Use a short Python name such as `my_format`. Its CLI spelling is `my-format`.
The paths below use `readers/` for stable readers. For experimental readers,
replace that directory with `experimental/` in the reader source and tests.
Both use the same CLI and documentation directories.

1. **Write a fixture and a failing test.** In `tests/integration/readers/my_format/_fixtures.py`,
   generate the smallest valid export under pytest's `tmp_path`. In `test_reader.py`,
   call the public reader and check exact keys, values, units and IDs. Add a
   separate case for a missing required file. See [test layout](testing.md#organize-reader-tests).
2. **Read the input.** Create `src/spatialdata_io/readers/my_format/`.
   Define `my_format(path, *, ...)` in `_reader.py` and export it from
   `__init__.py`. Validate options, resolve the selected files once and build
   the elements. [Reader design](readers.md#public-python-api)
   covers signatures, [output choices](readers.md#choose-how-callers-select-outputs)
   and [module layout](readers.md#implement-one-path-from-layout-to-result).
3. **Check the relationships.** Use the [shared file and error utilities](implementation/contracts.md).
   Follow [rasters and geometry](implementation/rasters.md) for axes, transforms
   and lazy pixels, or [tables and points](implementation/tables.md) for sparse
   expression, identifiers and linkage. Attach provenance and return the
   `SpatialData` object. Let the caller choose where to write it.
4. **Expose the reader.** Follow the [export steps](readers.md#expose-document-and-verify-the-reader).
   Add its name to `STABLE` or `EXPERIMENTAL` in `tests/_readers.py` and
   declare the matching pytest marker in `pyproject.toml`. This makes
   `-m "my_format and not data"` select the reader's offline tests.

(updating-the-cli-for-readers-and-converters)=
## Connect Python to the command line

Add `src/spatialdata_io/_cli/commands/my_format.py` and register
`my_format_command` in `src/spatialdata_io/_cli/__init__.py`. Import the
reader inside the command. Follow the [CLI mapping](readers.md#match-the-cli-to-the-python-reader)
and put argument translation tests in `tests/unit/cli/commands/test_my_format.py`.

Add an offline CLI test that writes to a new directory and reopens it.
Compare the stored elements and links with the Python selection from the
same fixture. See [registration and alignment checks](testing.md#check-reader-registration).

(what-to-test)=
(testing-multiple-versions)=
(testing-auxiliary-functions)=
(testing-that-the-visualization-and-table-annotations-are-correct)=
## Verify the result

- Run [focused tests and coverage](testing.md#verify-a-reader-change).
  Include one synthetic fixture per supported layout. Exercise malformed
  inputs at their parser and interactions between products in integration tests.
- Check a known landmark, transformed extent or mask pixel and compare
  annotations with source values. For example, see
  `test_registered_vertices_fall_on_their_mask_pixels` in
  `tests/integration/readers/xenium/test_reader.py`.
- Inspect an overlay with [spatialdata-plot](https://spatialdata.scverse.org/projects/plot/en/stable/)
  or [napari-spatialdata](https://spatialdata.scverse.org/projects/napari/en/stable/)
  where useful. Turn discrepancies into numerical regression tests.

(adding-tests-small-data-vs-real-data)=
(download-and-contribute-test-data)=
(when-small-public-test-datasets-are-available)=
(the-importance-of-public-data-and-permissive-licenses)=
## Share example data

Prefer a small public example with documented permission to share it.
Record its source, licence, producer version and checksums when
[registering the dataset](datasets.md#register-a-dataset).
Use `test_data.py` for checks against real exports. Keep the synthetic
tests runnable without downloads. If you have permission to publish the
data, the [SpatialData Submissions community](https://zenodo.org/communities/scverse-spatialdata-submissions/)
can host an example.

(folder-structure)=
(the-download-py-script)=
(the-to-zarr-py-script)=
(when-only-real-large-public-data-is-available)=
### Large public datasets

If practical, share a representative subset. For a large download,
use an opt-in fixture. For a full public workflow, contribute scripts to
[spatialdata-sandbox](https://github.com/giovp/spatialdata-sandbox) under
`<technology>_<version>_io/`. Use `download.py` to fetch the input into
`data/` and `to_zarr.py` to read it, write `data.zarr` and reopen the store.
Declare any extra dependencies in `requirements.txt` or inline script metadata.

### When only private data is available

The project cannot maintain readers that depend on permanently private
examples. If a launch is imminent and the data will become public, contact
the maintainers privately via [Zulip](https://scverse.zulipchat.com/#narrow/channel/443514-spatialdata-dev)
to arrange review through a private repository or private Zenodo submission.
Keep private data and access credentials out of issues and commits.

(wrap-up-checklist)=
## Before opening a pull request

- [ ] Link the issue, specification and tested layouts. State any limitations.
- [ ] Verify the Python exports, CLI options and [registration tests](testing.md#check-reader-registration).
- [ ] Test Python and CLI round trips, failure cases and [at least 90% branch-aware reader coverage](testing.md#verify-a-reader-change).
- [ ] Add [executable docstring examples](testing.md#test-public-api-examples), a [reader guide](readers.md#document-the-public-contract), and entries in the API, directory and sidebar.
- [ ] Run the [repository checks](testing.md#run-the-broader-checks) and [build the docs](contributing.md#building-the-docs-locally). Report which tests and datasets you used.

(adding-a-new-converter)=
## Add a converter

A converter translates between data representations, for example
[legacy spatial AnnData](../user-guide/spatialdata/legacy_anndata.md) and SpatialData. Describe
both models and any information lost in the conversion. Follow the
[converter guidance](readers.md#add-a-converter) and test
each supported direction.

(bug-tracking)=
## Report a reader bug

[Report the issue](https://github.com/scverse/spatialdata-io/issues/new?template=bug_report.yml)
with a minimal call, a public sample or synthetic fixture, producer version,
expected result and traceback. In the session where you reproduced it, run

```python
import spatialdata_io
import session_info2

print(session_info2.session_info(dependencies=True))
```
