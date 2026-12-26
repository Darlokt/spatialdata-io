# Download and register test datasets

```{index} !test data, !download test data, !register a dataset
```

Use [offline tests](testing.md#run-tests-offline) for routine changes.
To check a reader against instrument output, download the smallest dataset
that covers the version or behavior you need. Pytest never downloads it for you.

## Download a dataset and run its tests

After [installing development dependencies](contributing.md#installing-dev-dependencies),
run these commands from the repository root. The first lists dataset keys,
groups, installation directories and sources. The next two fetch the tiny
Xenium Prime mouse ileum bundle and compare a window of morphology pixels
with the source TIFF.

:::::{tab-set}
::::{tab-item} uv
:sync: uv

```bash
uv run --no-sync python scripts/test_data_downloader --list
uv run --no-sync python scripts/test_data_downloader --dataset xenium_prime_mouse_ileum
uv run --no-sync pytest -rs tests/integration/readers/xenium/test_data.py \
    -k 'morphology_focus_reproduces and xenium_prime_mouse_ileum'
```

::::
::::{tab-item} Hatch
:sync: hatch

```bash
hatch run python scripts/test_data_downloader --list
hatch run python scripts/test_data_downloader --dataset xenium_prime_mouse_ileum
hatch test -- -rs tests/integration/readers/xenium/test_data.py \
    -k 'morphology_focus_reproduces and xenium_prime_mouse_ileum'
```

::::
:::::

Check that the download succeeded and pytest reports **one passing test**.
A skipped test can also exit successfully. For the [first conversion](../getting-started/first-conversion.md),
replace `mouse-ileum` with `data/Xenium_Prime_Mouse_Ileum_tiny_outs`.

| Goal | Downloader options |
| --- | --- |
| Fetch a whole group | `--group xenium`. Repeat `--dataset` or `--group` to combine selections in registry order. |
| Fetch all defaults | Omit selectors. Allow about 4.7 GiB for extracted data plus staging space. |
| Include opt-in data | Select a key or group explicitly. For example, `--group phenocycler_scans` downloads four scans totaling 5.1 GB. |
| Share data across checkouts | Pass `--output /path/to/test-data` and set `SPATIALDATA_IO_TEST_DATA_DIR=/path/to/test-data` for pytest. |

### Why did pytest skip my test?

Use `pytest -rs` to see the expected path. Compare it with the directory
on disk. Both tools default to `data/` under the working directory.
If you chose another location, give pytest the **parent** supplied to
`--output`. The fixture appends `extracted_dir` and any nested `test_path`
from `scripts/test_data_downloader/datasets.toml`. For example, seqFISH needs
`data/seqfish-2-test-dataset/instrument 2 official/`.

- **Missing directory.** The fixture skips. Check the key and both paths.
  `--list` shows `extracted_dir` only.
- **Empty or incomplete directory.** Pytest tries to read it. The downloader
  rejects empty input directories but reuses nonempty ones without rechecking
  contents. Use a fresh `--output` or add `--force` to replace a selected download.
- **Failed download.** Pooch verifies new downloads before installation.
  Fetch or extraction failures leave the existing dataset in place. The
  downloader attempts the remaining keys and reports failures with exit status 1.

Automated STOmics mouse demo downloads are paused pending permission.
Their tests accept existing `stereoseq_mouse_eyeball/` and
`stereoseq_mouse_kidney_saw7/` directories under the test data parent.
`--group stereoseq` fetches the two human thymus datasets from Zenodo.

## Register a dataset

Choose a stable URL or version-specific DOI. In
`scripts/test_data_downloader/datasets.toml`, add a `[[datasets]]` entry
beside the other datasets for the reader. Link the original dataset or
licence page in a comment. Record the producer, version and actual licence or
permission in `source`.

```{important}
Confirm permission for automated access. Check redistribution rights separately
before setting `include_in_artifact = true`. Leave it unset for direct downloads
only. Public access alone does not establish permission to redistribute.
[Sharing example data](add-reader.md#share-example-data)
```

The Xenium example uses the following entry from the registry.

```{literalinclude} ../../scripts/test_data_downloader/datasets.toml
:language: toml
:start-after: 10x Genomics Xenium 3.0.0 (5K) Mouse ileum, nuclear expansion
:end-before: 10x Genomics Xenium 4.0.0 (v1) Human ovary, nuclear expansion
```

- Choose a unique `key` and a reader `group`. Start each with a lowercase
  letter or digit. Subsequent characters can also include `_` and `-`.
- Give `extracted_dir` a unique, single directory name. Set `test_path`
  only for a nested input directory. Use relative paths without `..`.
- Set `opt_in = true` for large datasets requiring explicit selection.

Choose exactly one source form.

| Source | Fields | Example key |
| --- | --- | --- |
| ZIP | `url` and `known_hash`. Extraction preserves the hierarchy. | `seqfish` |
| DOI | Bare version `doi`. Pooch fetches and verifies every file in the published registry. | `macsima_omap10` |
| Selected files | One `[[datasets.assets]]` per `url`, with its own `known_hash` and unique relative `target` filename. For tar archives set `extract = true` and name the target directory (`"."` for the dataset root). | `visium_v2_1_mouse_brain` |

For each direct URL, calculate `known_hash` from the exact upstream bytes
before extraction. Compare with the publisher’s checksum when available.
This prints `sha256:` followed by 64 hexadecimal digits for a local file.

```bash
uv run --no-sync python -c 'import pooch, sys; print("sha256:" + pooch.file_hash(sys.argv[1]))' source.zip
```

:::{dropdown} Register a complete field from the start of a large file

For an unextracted asset, `prefix_bytes = N` requests the first `N` bytes.
Use a positive integer and hash exactly those bytes. The server must return
an unencoded HTTP 206 response covering bytes 0 through `N - 1`. Confirm
permission to share the subset and verify the last record and field population.
For example, `cosmx_lung5_rep2_fov1` combines four CSV prefixes with two
complete rasters for the same field.
:::

## Use the fixture in a test

Add the test to `test_data.py` in the [reader’s integration test directory](testing.md#organize-reader-tests).
The directory determines the reader marker. Requesting `require_test_dataset`
adds the `data` marker. Pass the registered key to get the reader input path.

```python
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from spatialdata_io import seqfish


def test_seqfish_roi_dimensions(require_test_dataset: Callable[[str], Path]) -> None:
    sdata = seqfish(
        require_test_dataset("seqfish"),
        elements=("table",),
        rois=("Roi1",),
        table_target=None,
    )
    assert sdata.tables["table_Roi1"].shape == (62, 12)
```

Compare scientific results against independently read source values where
possible. Keep the download read-only. Use `tmp_path` for preparation and
Zarr writes. Keep an offline synthetic fixture for each supported layout.

### Verify a new or updated entry

Validate the registry, install into a fresh directory and check that the
intended tests pass. Replace the key, test path and `-k` expression for your
case. The Xenium tests include the dataset key in their parameter IDs.

```bash
uv run --no-sync python scripts/test_data_downloader --list
uv run --no-sync pytest tests/unit/test_download_test_data.py
data_dir=$(mktemp -d)
uv run --no-sync python scripts/test_data_downloader --dataset xenium_prime_mouse_ileum --output "$data_dir"
SPATIALDATA_IO_TEST_DATA_DIR="$data_dir" uv run --no-sync pytest -rs \
    tests/integration/readers/xenium/test_data.py -k xenium_prime_mouse_ileum
```

Inspect the layout under `"$data_dir"`. Commit the manifest and tests only.

### Shared CI artifacts

The preparation workflow runs monthly and when the downloader, its registry,
`pyproject.toml` or the workflow itself changes on `main`.
It uses `--for-artifact` with an empty output directory. Only defaults
marked `include_in_artifact = true` enter `data-default-<manifest hash>`.
The [data test job](testing.md#run-the-broader-checks) looks for that artifact
from a successful preparation run on `main` and downloads any missing defaults
directly. Without a match it fetches all defaults.

:::{dropdown} Prepare selected datasets or check a smaller CI download

For manual preparation set `force_all` to false and supply `dataset_keys`
separated by spaces or commas. Explicit requests can include opt-in datasets.
Unapproved keys fail. The resulting `data-selected-<manifest hash>` artifact
is separate from the default one.

The shared artifact omits unused morphology stacks, transcript CSVs, HTML
reports and auxiliary archives from Xenium breast and lung bundles. Local ZIP
downloads retain these files. Allow about 4.2 GiB for extracted defaults
when using the artifact.
:::
