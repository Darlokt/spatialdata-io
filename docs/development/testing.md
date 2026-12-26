# Test reader changes

```{index} !test a reader, !reader tests, !reader coverage, !test a new reader
```

After [setting up the checkout](contributing.md#installing-dev-dependencies),
run these commands from the repository root. Replace `curio` in both
commands with the reader's Python name, such as `visium_hd`.

```bash
uv run --no-sync pytest -m "curio and not data"
uv run --no-sync python -m tests.check_reader_coverage curio
```

Run the coverage check immediately after pytest, before another run
replaces the data. Each reader needs **at least 90% branch-aware coverage**
including its command. Use missed branches to identify untested behavior.

| What changed? | Next check |
| --- | --- |
| New reader or option | [Check registration, CLI help and test collection](#check-reader-registration) |
| Parser, selection or layout | [Choose a case that exposes the difference](#choose-cases-that-distinguish-behavior) |
| Example | [Run a docstring](#test-public-api-examples) or [compare the two guide tabs](#test-a-reader-guide) |
| Command or writer | [Reopen a CLI conversion](#verify-a-cli-conversion) |
| Ready for review | [Check the changed files](#verify-a-reader-change) and [run the broader checks](#run-the-broader-checks) |

## Organize reader tests

Start with the [source and test tree](add-reader.md#create-the-package-and-matching-tests).
Mirror a testable `_module.py` in `tests/unit/readers/my_format/test_module.py`.
Use `tests/integration/readers/my_format/` for workflows. For experimental
readers replace `readers/` with `experimental/` in both paths.

| Test location | What belongs there |
| --- | --- |
| Unit `test_reader.py` | Call the reader with incompatible options and a missing root. Assert an option error occurs first. |
| Unit `test_layout.py`, `test_version.py` | Create only the filenames and declarations needed to distinguish valid, missing, ambiguous and incompatible layouts. Check the selected paths, roles and version. |
| Unit `test_schemas.py` | Vary field names, order, types, nulls, range and uniqueness. Use tiny tables independent of element construction. |
| Unit builder tests such as `test_tables.py` | Check vendor-specific values, alignment, transforms and errors. Leave generic decoding cases to the shared suite. |
| `tests/unit/cli/commands/test_my_format.py` | Use `runner` and `mocker` to check CLI syntax, help, typed arguments and separation of writer options. Patch the reader where the command imports it. |
| Integration `_fixtures.py` | Generate a deterministic export under `tmp_path`. Return paths and independent expected values. Use local `conftest.py` for fixtures shared by several modules. |
| Integration `test_reader.py` | Exercise public reads, interacting selections, warnings, examples, real CLI writes and reopened stores. Split substantial CLI workflows into `test_cli.py`. |
| Integration `test_data.py` | Compare independently read values from a [registered dataset](datasets.md#use-the-fixture-in-a-test). Keep downloads optional. |

::::{dropdown} Test discovery within selected MACSima cycles

Cycle 2 of this [MACSima](../readers/macsima.md) export has no DAPI stain.
Discovery returns only the full-resolution image. Asking for DAPI explicitly
must fail, even though it exists in another cycle.

```{literalinclude} ../../tests/integration/readers/macsima/test_reader.py
:language: python
:pyobject: test_all_only_selects_available_nuclear_stains
```
::::

### Make tests discoverable

`tests/conftest.py` assigns `unit`, `integration` and reader markers
by path. Tests under `unit/cli/` and integration `test_cli.py` also get
`cli`. Add `@pytest.mark.cli` to CLI cases in mixed integration files.
Mark shared tests for each relevant reader, by case when parametrized.
`require_test_dataset` adds `data` even through other fixtures. Mark
expensive cases with `slow`.

## Choose cases that distinguish behavior

Use one small synthetic export per supported layout. Fix random seeds
and choose values that reveal plausible mistakes. For example, permute
mask IDs independently of table order. Check a known pixel and its linked
row. Combine options where they interact. For a regression, extend the
closest test that can catch the bug.

### Validate inputs and results

| Boundary | Cases to cover |
| --- | --- |
| Discovery | Missing, wrong-kind, ambiguous and escaping paths. Relative and absolute overrides. Broken unselected files. |
| Schema | Reordered, duplicate, missing, empty, null, nonfinite and overflowing fields. |
| Raster | [Zero eager pixel tasks and bounded crops](implementation/rasters.md#verify-a-bounded-image-read), distinct channel values, graph serialization and cleanup. |
| Points | Construction leaves large sources unread beyond metadata. Exercise projected fields and deferred validation. |
| Expression | Assert canonical `scipy.sparse.csr_array` storage in `X`. Compare `indptr`, `indices` and `data` with `numpy.testing`. Include a case that fails on densification. |
| Integration | Exact keys, axes, dtypes, order, values, missingness, coordinates, transforms and independent target IDs before and after persistence. |

### Test errors and warnings

Use `pytest.raises` with the specific exception type. Make one fact invalid
in a valid fixture so that an earlier, unrelated failure cannot satisfy
the test. Check each part of the diagnostic where it originates.

| Where | Evidence to keep |
| --- | --- |
| Validator | The failing field or relationship and a nearby valid case. Use a short message fragment when it distinguishes two failures of the same type. |
| Parser or file owner | Check the cause of a translated failure. For a preserved exception check identity, existing notes and cleanup. For path errors inspect `errno`, `filename` and, when relevant, `filename2`. |
| Reader | Check that the diagnostic identifies the right source and known version. For example, distinguish a missing position from a barcode in a filtered matrix that maps outside tissue. |
| Lazy task | Compute a valid selection, then trigger a deferred failure. Check the source and selection after worker transport without requiring a live traceback or cause to cross processes. |
| CLI | Check exit status, stderr and actionable details. A handled failure appears once. Unexpected errors remain visible. |

Search all source notes for the relevant fact. A decoder can add its own
notes first. Only test order when it matters, for example a preview of
invalid IDs in source order. Avoid matching entire sentences, translated OS
text or parser wording. Keep distinct parsing, cleanup and attribution cases
when removing tests that only check private formatting or forwarding.

Use `pytest.warns(UserWarning, match=...)` for a [documented fallback](implementation/contracts.md#errors-and-warnings).
Check the resulting data or transform too. For a summary of multiple events,
use `recwarn` to check that it appears once on success and never on failure.

::::{dropdown} Check the warning and the padded MACSima pixels

With no stage positions, the two planes share a top-left corner. Check
that the 8 × 15 and 12 × 10 planes retain their original pixels and that
zeros fill the gaps in the 12 × 15 image.

```{literalinclude} ../../tests/unit/readers/macsima/test_images.py
:language: python
:pyobject: test_different_sizes_without_positions_keep_top_left
```
::::

### Distinguish format versions

Change the version label alone, then change a required encoding, unit or
ID representation under a known label. Verify the [discovery decision](readers.md#bind-format-differences-at-discovery),
round-trip the detected version and check incompatible fields fail with
artifact context. For version-dependent behavior, give each family a
distinct expected result.

## Test public API examples

Add one offline `test_docstring_<public_name>` per reader, standalone
helper or converter. The `run_docstring` fixture executes a function's
examples in order in a fresh temporary directory. Generate the files
named by the examples and pass the function itself.

```bash
uv run --no-sync pytest --no-cov -m "integration and not data" -k test_docstring_
uv run --no-sync pytest --no-cov -m "curio and integration" -k test_docstring_
```

```{literalinclude} ../../tests/integration/readers/curio/test_reader.py
:language: python
:pyobject: test_docstring_curio
```

Import `RunDocstring` from `tests.integration._docstrings` under
`TYPE_CHECKING`. For a converter that takes an in-memory object, describe
the input in the docstring and pass it by name, for example
`run_docstring(from_legacy_anndata, adata=adata)`. In the docstring, import
the function and call it by its public name, for example
`from spatialdata_io import visium` followed by `visium("outs")`.
The runner looks for that name. Check the result and avoid skips.
Failures report the source line and the difference between expected and
actual output. The runner compares text exactly, including the distinction
between `True` and `1`.

## Test a reader guide

Check the [published example](readers.md#write-a-reader-guide) against
one synthetic export. A successful docs build can still leave users with
a broken command or a table linked to the wrong mask.

1. **Prepare the input.** Create the files under `tmp_path` with the names
   shown in the guide. Use `monkeypatch.chdir(tmp_path)` so relative paths
   work as printed.
2. **Run the Python tab.** Keep its store under a different name before
   running the CLI tab with the same destination. Run the inspection
   snippet and check the values it prints.
3. **Run the command.** Run the CLI tab as written or pass its arguments
   to the real Click command. Check the exit status and include the output
   on failure.
4. **Reopen both stores.** Move the source directory first. Check each
   store against the fixture, including the selected keys and a known
   link or landmark. Both tabs could agree on the same wrong answer.

For the [Visium quick conversion](../readers/visium.md#quick-conversion),
create `tmp_path / "outs"` and pass that directory to
[`write_spots()`](add-reader.md#write-the-first-test). Both stores should
contain `table`, `spot_circles`, `hires_image` and `lowres_image`. The
inspection should print `barcode-a 20.0 10.0`.

### Run selected examples from Markdown

`tests.integration._guides.run_guide` runs every fenced Python block on a
page in order, including alternative workflows. To run just the inspection
on a reopened store, pass the heading text and the variables it needs.

```python
from tests.integration._guides import run_guide

run_guide(
    "readers/visium.md",
    {"sdata": stored},
    heading="Inspect the result in Python",
)
```

With a heading, the helper runs the Python blocks directly under that
heading (`##` or deeper), stopping at the next heading. Test shell commands
separately. Update the test when moving a page or renaming a heading.

Run two examples offline. The Visium test runs the Python guide and checks
calibration. The Xenium test compares the Python and CLI stores from the
[home page](../index.md).

```bash
uv run --no-sync pytest -q --no-cov \
    tests/integration/readers/visium/test_reader.py::test_guide_calibration \
    tests/integration/test_tutorials.py::test_homepage_conversion
```

::::{dropdown} Compare both tabs on the home page

In `tests/integration/test_tutorials.py`, `_convert_both_tabs` runs the
Python blocks, renames the store and calls `_run_cli_example`. That helper
runs the first Bash block starting with `python -m spatialdata_io ` on
the page or under the specified heading.

```{literalinclude} ../../tests/integration/test_tutorials.py
:language: python
:pyobject: test_homepage_conversion
```
::::

## Check reader registration

Run these checks when you add a reader or change its public options.
The collection check scans the whole offline suite without running it.

```bash
uv run --no-sync pytest -q --no-cov tests/unit/test_init.py tests/unit/experimental/test_package.py \
    tests/unit/cli/test_package.py tests/unit/cli/test_cli_alignment.py
uv run --no-sync pytest --collect-only -q --no-cov -m "not data" --check-reader-collection
```

:::{dropdown} Troubleshoot a missing reader, command or test

| Symptom | What to check |
| --- | --- |
| No tests selected for a reader | Put the Python name in `STABLE` or `EXPERIMENTAL` in `tests/_readers.py`. Declare it under `[tool.pytest].markers` in `pyproject.toml`. Check the test directory names above. |
| Import or export mismatch | Follow the [export steps](readers.md#expose-document-and-verify-the-reader). Keep experimental exports in the same order as `EXPERIMENTAL` and mark the shared experimental package test for the new reader. |
| Command absent from help | Import and register it in `src/spatialdata_io/_cli/__init__.py`. Use the hyphenated name. Include “experimental” in the short help for experimental readers. |
| CLI options differ from Python | Check option order, defaults and writer-only flags in `tests/unit/cli/test_cli_alignment.py`. The cases come from `tests/_readers.py`. Add shape-producing commands to `_SHAPES_COMMANDS`. For fixed outputs, no rasters or volume chunks, review the expectations for Curio, Atera and Pyxa. For file inputs, update the scan cases in `tests/unit/cli/test_package.py`. |
| Missing offline CLI command, alignment or workflow tests | Check the reader marker on each case. Add translation tests in `tests/unit/cli/commands/` and a real conversion in integration tests. Mark it `@pytest.mark.cli` in a mixed module. A test using `require_test_dataset` only runs in the data suite. |
| Missing offline docstring test | Use the exact public function name after `test_docstring_` and request the `run_docstring` fixture as shown above. |
:::

## Verify a reader change

[Run the reader tests with coverage](#test-reader-changes), then check the
reader, command and tests together. Replace `curio` with the Python name.
For experimental readers set `group=experimental`. These commands use a
Bash array so the three tools check the same paths.

```bash
reader=curio
group=readers
files=(
    "src/spatialdata_io/$group/$reader"
    "src/spatialdata_io/_cli/commands/$reader.py"
    "tests/unit/$group/$reader"
    "tests/integration/$group/$reader"
    "tests/unit/cli/commands/test_$reader.py"
)
uv run --no-sync ruff check --no-fix "${files[@]}"
uv run --no-sync ruff format --check "${files[@]}"
uv run --no-sync pyrefly check "${files[@]}"
```

For `generic`, also check the Generic converter. For `atera`, include
the export command, writers and shared output module. These files count
towards coverage. For API changes [check registration](#check-reader-registration).

### Verify a CLI conversion

Use the same fixture for Python and a real command. Check defaults and,
for selectable products, an explicit selection. Stage the input in a different working directory,
including a conflicting filename to expose incorrect relative resolution.
Check that a missing required file fails with a nonzero exit status.
Move the input after writing, reopen the store and check values and links.
[Visium example](add-reader.md#run-an-existing-reader-test)

For `--elements all`, pass the result of an explicit Python selection to
`tests.integration._elements.check_all_products(command, root, output, expected)`.
Supply `format_version=` when the fixture declares a dataset format version.
Check native pixels, coordinates and identifiers on the returned store.

## Measure performance changes

Compare identical inputs in the same environment before and after a
performance-sensitive change. Verify values and aligned IDs first.
Measure construction, a small off-origin crop and a complete write as
applicable. Record dimensions, nonzeros, projected columns, chunk and
batch sizes, cache state, wall time, peak RSS, graph size, executed tasks
and bytes read where measurable. For a derived index compare first build
and reuse. [Benchmark commands](contributing.md#run-benchmarks)

## Test against a public dataset

[Install one registered fixture](datasets.md#download-a-dataset-and-run-its-tests)
and use `pytest -rs` to see why a test skipped. To cover a new export,
[register the source](datasets.md#register-a-dataset).

## Run tests offline

Run pytest from the repository root after
[installing development dependencies](contributing.md#installing-dev-dependencies).
This selects unit and synthetic integration tests without downloading datasets.

```bash
uv run --no-sync pytest -m "not data" --check-reader-collection
uv run --no-sync python -m tests.check_reader_coverage
```

Use `--check-reader-collection` for the whole offline suite. It checks for
an offline docstring test per registered public operation and for command translation,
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

:::{dropdown} What runs in CI?

The [test workflow](https://github.com/scverse/spatialdata-io/blob/main/.github/workflows/test.yaml)
runs the offline suite and per-reader coverage check on Python 3.12 and
3.14. A separate Python 3.14 job runs the default downloaded-data tests.
Scheduled runs also test the data on Python 3.12 and run an advisory
offline job with pre-release dependencies on Python 3.14. Codecov receives
the two stable Python 3.14 reports under the `offline` and `data` flags.
:::
