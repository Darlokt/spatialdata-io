# Contributing guide

```{index} !contribute, !contributing, !development setup, !build docs
```

- [Add a reader for a new format](add-reader.md) or [translate between data models](readers.md#add-a-converter).
- [Change an existing reader](implementation/index.md#change-a-reader) or [report a bug](#report-a-reader-bug).
- [Write and preview documentation](#writing-documentation).

Check [existing issues](https://github.com/scverse/spatialdata-io/issues) and
[open pull requests](https://github.com/scverse/spatialdata-io/pulls) for related
work. Describe the format, feature or failure in an issue before starting a
large change. For help with Git and pull requests, see the
[Scientific Python contributor tutorials](https://learn.scientific-python.org/development/tutorials/).

[hatch]: https://hatch.pypa.io/latest/

## Installing dev dependencies

Fork [spatialdata-io](https://github.com/scverse/spatialdata-io), clone your
fork and create a branch. Run the commands below from the repository root.
Use Python 3.12 or newer. The rest of the developer guides use uv.

:::::{tab-set}
::::{tab-item} uv
:sync: uv

[uv][] creates a project environment in `.venv`. Install the development and test dependency groups and select `.venv` as your interpreter in VS Code or your preferred editor. The `doc` group includes the tools to preview the site.

```bash
uv sync --group dev --group test --group doc
uv run --no-sync python -m spatialdata_io --help
uv run --no-sync python -c "import sys; print(sys.executable)"
```

::::

::::{tab-item} Hatch
:sync: hatch

[Hatch][] creates the development and test environments specified in `pyproject.toml`. To set up the checkout and locate the test environment for your editor, run:

```bash
hatch env create
hatch run python -m spatialdata_io --help
hatch env show -i
hatch env create hatch-test.py3.14-stable
hatch env find hatch-test.py3.14-stable
```

Select the returned environment's Python interpreter in your IDE. In VS Code, the [Hatch extension][hatch-code] lists environments under **Python Environment Managers**.

::::

::::{tab-item} Pip
:sync: pip

Create a virtual environment and install the checkout in editable mode. pip 25.1 and newer can install the dependency groups from `pyproject.toml`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e . --group dev --group test --group doc
```

Select `.venv` in your editor. On Windows, use `.venv\Scripts\activate` in Command Prompt.

::::
:::::

Hatch generates `src/spatialdata_io/_version.py` during installation and builds.
After switching branches or tags, refresh an editable install with
`uv sync --reinstall-package spatialdata-io --group dev --group test --group doc`.

[hatch-code]: https://marketplace.visualstudio.com/items?itemName=PyPA.hatch
[uv]: https://docs.astral.sh/uv/

## Writing tests

For readers, start with [the package and test tree](add-reader.md#create-the-package-and-matching-tests).
[Run the offline suite](testing.md#run-tests-offline) for the same
collection checks as CI. [Download a test dataset](datasets.md) only
when you need a real export.

For writers, put validation in `tests/unit/writers/<format>/test_<module>.py`
and round trips in `tests/integration/writers/<format>/test_<module>.py`.
Test converters in `tests/integration/converters/test_<converter>.py`.
Reuse the corresponding reader's `_fixtures.py` and mark format-specific
tests outside the reader directories, for example `pytestmark = pytest.mark.atera`.

### Continuous integration

GitHub Actions uses uv to resolve the dependency groups in `pyproject.toml`
on each clean checkout. The local `uv.lock` is ignored. See
[the test matrix](testing.md#run-the-broader-checks) for the Python versions,
downloaded-data tests and scheduled checks. Pull requests also check the
distributions, code style, typing and benchmark discovery.

## Run benchmarks

Install the `benchmark` group alongside your other groups. Check discovery
without datasets, record the machine details once, then try the import
benchmarks in the active checkout.

```bash
uv sync --group dev --group test --group doc --group benchmark
uv run --no-sync asv check --python=same
uv run --no-sync asv machine --yes
uv run --no-sync asv run --python=same --quick -b ImportBenchmark
```

Each import runs in a fresh interpreter. ASV times the statement after
interpreter startup. Omit `--quick` for repeated measurements.
For reader benchmarks, set the corresponding variable to an absolute path
and select one class with `-b`. Keep the same input for comparisons.

| Class | Environment variable | Required input |
| --- | --- | --- |
| `IOBenchmarkXenium` | `SPATIALDATA_IO_XENIUM_BENCHMARK` | XOA bundle with masks, both boundaries, transcripts and focus images. Explorer and analysis cases require their respective files. |
| `IOBenchmarkVisiumHD` | `SPATIALDATA_IO_VISIUM_HD_BENCHMARK` | Directory containing `binned_outputs` with filtered 8 µm counts, positions and scale factors. |
| `IOBenchmarkCosmx` | `SPATIALDATA_IO_COSMX_BENCHMARK` | Flat acquisition with counts, metadata, transcripts, composites and masks. |

For example, after [downloading](datasets.md) `xenium_prime_mouse_ileum`, run

```bash
export SPATIALDATA_IO_XENIUM_BENCHMARK="$PWD/data/Xenium_Prime_Mouse_Ileum_tiny_outs"
uv run --no-sync asv run --python=same -b IOBenchmarkXenium
```

Use `uv run --no-sync asv continuous -b ImportBenchmark main HEAD` to
compare committed revisions with separate builds. ASV uses Python 3.14
for these builds. Keep a local `main` branch for comparisons and
`uv run --no-sync asv publish`.

## Check code style and types

The project uses [prek](https://prek.j178.dev/) to run the hooks in
`.pre-commit-config.yaml`. The hooks use the tools in the checkout's
`.venv`, including when invoked through Hatch. Install the hooks once
to run them on commit. Review any automatic fixes and rerun the checks.

:::::{tab-set}
::::{tab-item} uv
:sync: uv

```bash
uv sync --group dev --group test --group doc
uv run --no-sync prek install
uv run --no-sync prek run --all-files
```
::::

::::{tab-item} Hatch
:sync: hatch

```bash
hatch run uv sync --no-active --group dev --group test --group doc
hatch run prek install
hatch run prek run --all-files
```
::::
:::::

For read-only checks, run the linter, formatter check and type checker. The configurations for Ruff and Pyrefly live in `pyproject.toml`.

:::::{tab-set}
::::{tab-item} uv
:sync: uv

```bash
uv run --no-sync ruff check --no-fix .
uv run --no-sync ruff format --check .
uv run --no-sync pyrefly check
```
::::

::::{tab-item} Hatch
:sync: hatch

```bash
hatch check code
hatch check fmt
hatch check types
```
::::
:::::

## Writing documentation

The folders under `docs/` follow the sidebar. Add a new page to its section's
toctree in `docs/index.md`. For **Implementation guides**, use
`docs/development/implementation/index.md`.
For a workflow specific to one reader, use that reader's toctree, as in
[Xenium](../readers/xenium.md).

| What changed | Where to update the docs |
| --- | --- |
| Reader input or output | [Reader guide](readers.md#write-a-reader-guide) in `docs/readers/`, [public docstring](readers.md#document-the-public-contract) and [executable examples](testing.md#test-public-api-examples) |
| Public names or CLI options | Update `docs/reference/api.md` for new or renamed functions. Document options in the public docstring and Click help. |
| Getting started | `docs/getting-started/` and the Getting started toctree in `docs/index.md` |
| User task | `docs/user-guide/` for automation and troubleshooting, or `docs/user-guide/spatialdata/` for shared conversion guidance |
| Contributor workflow | `docs/development/` and the relevant link in `docs/development/implementation/index.md` or `docs/index.md` |
| Shared reader utility | Explain reader usage in the [implementation guides](implementation/index.md), cross-module details in the [utility READMEs](https://github.com/scverse/spatialdata-io/blob/main/src/spatialdata_io/readers/_utils/README.md) and individual calls in their docstrings. |
| Project history or citations | `CHANGELOG.md` at the repository root or `docs/project/references.bib` |

Write [MyST Markdown](https://myst-parser.readthedocs.io/) pages and
[NumPy-style docstrings](https://numpydoc.readthedocs.io/page/format.html).
The site uses [scverse-doc](https://github.com/scverse/scverse-doc) for its
Sphinx theme and shared settings.
For links to external Python objects, check `intersphinx_mapping` in
`docs/conf.py`.

### Test a tutorial

For reader guides, [test both tabs and the inspection example](testing.md#test-a-reader-guide).
For other Markdown examples, follow
`tests/integration/test_tutorials.py` to run the published code against
a fixture in a temporary directory. If you add a [MyST-NB](https://myst-nb.readthedocs.io/)
notebook, rerun it before submitting and inspect the saved outputs.

### Building the docs locally

Build with warnings treated as errors, then open the generated HTML.
Use `-E` to rebuild the search index from all pages when checking navigation.

:::::{tab-set}
::::{tab-item} uv
:sync: uv

```bash
uv sync --group dev --group test --group doc
uv run --no-sync sphinx-build -M html docs docs/_build -W -E
uv run --no-sync python -m webbrowser -t docs/_build/html/index.html
```

::::

::::{tab-item} Hatch
:sync: hatch

```bash
hatch run docs:build -E
hatch run docs:open
```

::::

::::{tab-item} Pip
:sync: pip

```bash
source .venv/bin/activate
python -m sphinx -M html docs docs/_build -W -E
python -m webbrowser -t docs/_build/html/index.html
```

::::
:::::

Check the sidebar, search for your format and follow links from the reader
guide to the API and command options. Try the examples from the rendered
page. When moving a page or renaming a heading, update links throughout the
repository. Remove obsolete pages and anchors without adding redirects.

## Report a reader bug

[Report the issue](https://github.com/scverse/spatialdata-io/issues/new?template=bug_report.yml)
with a minimal call, public sample or fixture, producer version, expected
result and traceback. Collect package versions in the affected session.

```python
import spatialdata_io
import session_info2

print(session_info2.session_info(dependencies=True))
```

## Submit a pull request

Describe what changed and how you checked it. Link the issue, mention
changes to names, defaults or scientific interpretation, and update
`CHANGELOG.md` for user-facing changes. For a reader, use the
[submission checklist](add-reader.md#before-opening-a-pull-request).

## Publishing a release

### Updating the version number

Maintainers choose a `vX.Y.Z` tag and update `CHANGELOG.md`.
[Hatch VCS](https://github.com/ofek/hatch-vcs) derives the package version
from Git. The documentation displays the version installed in its build
environment. Build the distributions locally with `uv build` or `hatch build`
and check the release notes before tagging.

Publishing a [GitHub release](https://github.com/scverse/spatialdata-io/releases)
triggers the [PyPI publishing workflow](https://github.com/scverse/spatialdata-io/blob/main/.github/workflows/release.yaml).
