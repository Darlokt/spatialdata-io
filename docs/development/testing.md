# Test reader changes

```{index} !test a reader, !reader tests, !reader coverage, !test a new reader
```

For a first run, [try one offline conversion](add-reader.md#run-an-existing-reader-test).
For your own reader, [check registration](#check-reader-registration) and
[run its tests and coverage](#verify-a-reader-change) before the full suite.

## Organize reader tests

```text
tests/
├── unit/
│   ├── readers/<reader>/test_<module>.py
│   └── cli/commands/test_<reader>.py
└── integration/readers/<reader>/
    ├── _fixtures.py
    ├── test_reader.py
    └── test_data.py
```

For experimental readers, use `experimental/` in place of `readers/` in
both test trees. The CLI test stays in `unit/cli/commands/`.
Mirror each testable module, for example `_schemas.py` in `test_schemas.py`.
Group related cases by operation. Use temporary files for isolated parser
tests. Keep deterministic writers in `_fixtures.py`, public workflows and
CLI round trips in `test_reader.py` and independent checks against downloaded
sources in `test_data.py`. Create files only where there is behavior to test.
A substantial command workflow can have its own `test_cli.py`. Group larger
sets of related workflows by operation, such as Xenium segmentation or
Visium count sources. Keep the primary public read in `test_reader.py`.

Keep writer validation in `tests/unit/writers/<format>/test_<module>.py` and writer
round trips in `tests/integration/writers/<format>/test_<module>.py`. Test conversions
in `tests/integration/converters/test_<converter>.py`. Import native dataset
fixtures from the reader's `_fixtures.py` so both directions exercise the
same layout. For format-specific modules outside the reader directories,
set the reader marker explicitly, for example `pytestmark = pytest.mark.atera`.

The collection hook assigns `unit` and `integration` from the directory
below `tests/`. It assigns reader markers in `readers/<reader>/`,
`experimental/<reader>/` and `unit/cli/commands/test_<reader>.py`. It assigns
`cli` under `unit/cli/` and in integration `test_cli.py` files. Mark CLI
cases in mixed integration modules explicitly. In shared parametrized tests,
attach reader marks to individual cases. Mark shared format suites for each
reader they cover, as in the Explorer tests for Xenium and Atera.

The `require_test_dataset` fixture supplies the `data` marker, including
through other fixtures. Mark individual expensive cases with `slow` so
`-m "data and not slow"` selects quicker downloaded-data checks.
Run tests with shared resources or process-global state serially unless the
runner isolates them.

## Choose cases that distinguish behavior

For each case, identify the plausible mistake it would catch. Keep a
synthetic workflow per supported layout. Exercise a shared behavior on
representative inputs and add combinations where the options interact.
For example, mask selection needs coverage of each mask and of a combined
read. Repeating all three choices for every release adds little when the
mask layout is unchanged.

Prefer a fixture where two plausible interpretations give different answers.
For Xenium, swap two mask labels independently of the cell order and check
the table, nucleus owners and a known mask pixel. Sequential labels would
also pass an implementation that used the row number as the label.

Test a malformed field at its parser. Let the shared utility tests cover
generic decoder rules. Add an integration case when selection,
filtering, deferred execution or persistence changes what the caller observes.
When fixing a bug, extend the closest relevant test if it can distinguish
the failure. Remove redundant cases when consolidating code. Keep assertions
about values, errors and I/O guarantees independent of private call order. Avoid snapshots of type annotations,
forwarding calls or the error order of unrelated invalid options.

### Validate inputs and results

Test invalid inputs at the boundary that owns them. A discovery test can
exercise absent, ambiguous, wrong-kind and escaping paths. Schema tests can
cover reordered, duplicate, missing, null, nonfinite and overflowing fields.
Integration tests should verify exact element names, axes, values, dtypes,
feature and channel order, coordinate systems, transforms and linkage.

For raster changes, verify zero decoded pixel tasks during construction and a
bounded partial read from a compressed tiled or stripped fixture. Include
graph serialization and resource closure where the change affects them.
For large point sources, test projection and deferred row validation. For
expression, assert the expected canonical sparse-array storage without
densifying the input, then verify exact expression and independent target
IDs. For changes to annotation storage, exercise H5AD or Zarr round trips
and check values, missingness, ordering and linkage.

### Distinguish format versions

For metadata-driven readers, make two independent changes to the fixture.
First, change the reported producer or format version while retaining its
layout and scientific contract. Check output values and the actual recorded
provenance. Second, keep a known version but change a required encoding,
unit or ID representation. Check that the selected product rejects the
incompatible field with artifact context. For a documented version-specific
interpretation, exercise both families with distinct expected values.
Xenium's integer and encoded cell IDs make this distinction observable
through table-to-mask linkage. For a filename revision, exercise a consistent
new suffix, a competing file for one role, and a mismatched selection.
Round-trip the detected version along with the numerical output.
For multichannel data, vary names, cardinality and storage order and assert
that each output label travels with its own pixels. [Reader discovery](readers.md#bind-format-differences-at-discovery)

## Test public API examples

Run the public reader, standalone helper and converter examples with pytest.
Sphinx renders the same docstrings for the API reference. The examples share
a namespace within one function and run in order. Each function starts with
a fresh temporary directory. The test supplies the files named in the
examples so that no download or local dataset is needed.

```bash
uv run --no-sync pytest --no-cov -m "integration and not data" -k test_docstring_
uv run --no-sync pytest --no-cov -m "curio and integration" -k test_docstring_
```

Add a `test_docstring_<public_name>` test to the function's integration
suite. Use the existing fixture writer and pass the function itself to
`run_docstring`. For example, the Curio examples use a Seeker sample with
analysis reports.

```python
def test_docstring_curio(tmp_path: Path, run_docstring: RunDocstring) -> None:
    sample = tmp_path / "sample"
    sample.mkdir()
    write_curio(sample, analysis=True)
    run_docstring(curio)
```

Import `RunDocstring` from `tests.integration._docstrings` under
`TYPE_CHECKING`. For a converter that takes an in-memory object, describe
the input in the docstring and pass it by name, for example
`run_docstring(from_legacy_anndata, adata=adata)`. Keep imports in the
public example itself. Check each operation's result and avoid skips.
Failures report the source line and the difference between expected and
actual output. The runner compares text exactly, including the distinction
between `True` and `1`.

## Check reader registration

Run these checks when you add a reader or change its public options.
The collection check scans the whole offline suite without running it.

```bash
uv run --no-sync pytest -q --no-cov tests/unit/test_init.py tests/unit/experimental/test_package.py \
    tests/unit/cli/test_package.py tests/unit/cli/test_cli_alignment.py
uv run --no-sync pytest --collect-only -q --no-cov -m "not data" --check-reader-collection
```

| Symptom | What to check |
| --- | --- |
| No tests selected for a reader | Put the Python name in `STABLE` or `EXPERIMENTAL` in `tests/_readers.py`. Declare it under `[tool.pytest].markers` in `pyproject.toml`. Check the test directory names above. |
| Import or export mismatch | Follow the [export steps](readers.md#expose-document-and-verify-the-reader). Keep experimental exports in the same order as `EXPERIMENTAL` and mark the shared experimental package test for the new reader. |
| Command absent from help | Import and register it in `src/spatialdata_io/_cli/__init__.py`. Use the hyphenated name. Include “experimental” in the short help for experimental readers. |
| CLI options differ from Python | Check option order, defaults and writer-only flags in `tests/unit/cli/test_cli_alignment.py`. The cases come from `tests/_readers.py`. Update `_SHAPES_COMMANDS` for shape writers. Check the expectations for fixed outputs, raster options and file inputs against the actual format. |
| Missing offline CLI command, alignment or workflow tests | Check the reader marker on each case. Add translation tests in `tests/unit/cli/commands/` and a real conversion in integration tests. Mark it `@pytest.mark.cli` in a mixed module. A test using `require_test_dataset` only runs in the data suite. |
| Missing offline docstring test | Use the exact public function name after `test_docstring_` and request the `run_docstring` fixture as shown below. |

## Verify a reader change

Run from the repository root. Replace `curio` with the Python name of your
reader. For an experimental reader, set `group=experimental`. Include only
the test directories you created.

```bash
reader=curio
group=readers
set -- "src/spatialdata_io/$group/$reader" "src/spatialdata_io/_cli/commands/$reader.py" \
    "tests/unit/$group/$reader" "tests/integration/$group/$reader" "tests/unit/cli/commands/test_$reader.py"
uv run --no-sync ruff check --no-fix "$@"
uv run --no-sync ruff format --check "$@"
uv run --no-sync pyrefly check "$@"
uv run --no-sync pytest -m "$reader and not data"
uv run --no-sync python -m tests.check_reader_coverage "$reader"
```

Include modified CLI and test modules in the static checks. For an API
change, also [check reader registration](#check-reader-registration).
Compare omitted options against the Python signature. Use a real CLI
conversion to verify a meaningful selection and reopen the store to check
the resulting elements and links. Stage the dataset under a different
working directory. If relative overrides are supported, put a conflicting
name in the working directory to catch accidental path resolution there.
Check failure status for a missing required product. Reuse the same small
fixture for Python and CLI so their selections can be compared directly.

Pytest includes branch-aware coverage and missing-line output by default.
Each reader requires at least 90% targeted branch-aware coverage. The check
uses the previous pytest run and includes the reader package and command.
It also covers the Generic converter and both Atera writers and their
export commands. Run the check immediately after the targeted
tests. CI also checks each reader separately against the full offline run.
Use missed branches to find untested decisions. A case that only repeats an
existing guarantee or forces an impossible private state adds little value.

Review the [module docstrings](readers.md#write-module-docstrings) alongside
their tests. Trace a representative source artifact to the documented output
and check that the fixtures cover the stated interpretation and failure cases.

## Measure performance changes

Measure performance changes on identical, representative inputs before and
after the change, in the same environment and after verifying numerical
equivalence. Record input dimensions, projection, chunk or batch sizes, wall
time, peak memory, and task count or bytes read where available.
Time reader construction, an off-origin crop, or a full write according to
the workflow the change affects. State which operation was timed and whether
the cache was warm. For a table parser, compare aligned identifiers and CSR
values and indices row by row. Equal totals can hide a row or feature swap.

For an indexed, derived raster, measure the first index build and a read that
reuses it. For a viewport, count candidate polygons or bytes fetched as well
as output chunks. Compare voxel owners and any ambiguity flags against
point-in-polygon tests on the source geometry. For a persistence check,
write a small result, take the sources and cache out of reach, and reopen it.
Time an actual `SpatialData.write()` when reporting full-store performance.
The writer can evaluate shared tasks separately for each element.

## Test against a public dataset

Use the [test dataset guide](datasets.md) to find a registered fixture, install
it locally, and run a data-backed test. The guide also covers registering a new
source and verifying the layout from a clean download.

## Run tests offline

Run pytest from the repository root after
[installing development dependencies](contributing.md#installing-dev-dependencies).
This selects unit and synthetic integration tests without downloading datasets.

```bash
uv run --no-sync pytest -m "not data" --check-reader-collection
uv run --no-sync python -m tests.check_reader_coverage
```

Use `--check-reader-collection` for the whole offline suite. It checks for
an offline docstring test per public function and for command translation,
shared CLI alignment and CLI integration coverage per reader. Omit the flag
for focused runs.

## Run the broader checks

```bash
uv run --no-sync prek run --all-files
uv run --no-sync pytest -n 6
```

Run serially if the selected tests share resources that cannot be isolated.
Use `-m "not data"` where optional datasets are unavailable. To run the
local Hatch matrix, use `uvx hatch test --all`. Pytest retains temporary
directories for failed tests. To inspect a passing test's files, pass
`-o tmp_path_retention_policy=all`.

The [test workflow](https://github.com/scverse/spatialdata-io/blob/main/.github/workflows/test.yaml)
runs the offline suite and per-reader coverage check on Python 3.12 and
3.14. A separate Python 3.14 job runs the default downloaded-data tests.
Scheduled runs also test the data on Python 3.12 and run an advisory
offline job with pre-release dependencies on Python 3.14. Codecov receives
the two stable Python 3.14 reports under the `offline` and `data` flags.
