# Download and register test datasets

```{index} !test data, !download test data, !register a dataset
```

The repository uses small synthetic inputs for offline tests and public datasets
to check readers against real instrument output. For local development, download
the dataset that reproduces the format version or behavior you are changing.
The same registry supplies the data preparation job in CI.

## Download a dataset and run its tests

From the repository root, list registered keys, groups, installation directories
and sources. The following commands install the tiny Xenium Prime mouse ileum
bundle and check its morphology pixels against the vendor TIFF.

:::::{tab-set}
::::{tab-item} uv
:sync: uv

```bash
uv sync --group dev --group test --group doc
uv run --no-sync python scripts/test_data_downloader --list
uv run --no-sync python scripts/test_data_downloader --dataset xenium_prime_mouse_ileum
uv run --no-sync pytest tests/integration/readers/xenium/test_data.py -k 'morphology_focus_reproduces and xenium_prime_mouse_ileum'
```

::::
::::{tab-item} Hatch
:sync: hatch

```bash
hatch run python scripts/test_data_downloader --list
hatch run python scripts/test_data_downloader --dataset xenium_prime_mouse_ileum
hatch test -- tests/integration/readers/xenium/test_data.py -k 'morphology_focus_reproduces and xenium_prime_mouse_ileum'
```

::::
:::::

To follow the [first conversion](../getting-started/first-conversion.md) with this
download, substitute `data/Xenium_Prime_Mouse_Ileum_tiny_outs` for
`mouse-ileum` when running the reader from the repository root.

| Task | Downloader options |
| --- | --- |
| Fetch one dataset | `--dataset xenium_prime_mouse_ileum` |
| Fetch a reader's registered datasets | `--group xenium` |
| Combine selections | Repeat either option. The downloader takes their union in registry order. Without selectors it downloads datasets that are enabled by default. |
| Fetch large opt-in fixtures | Use `--group phenocycler_scans` for all four PhenoCycler whole-slide scans (5.1 GB), or `--dataset KEY` for one. Scheduled CI skips opt-in datasets. |
| Share downloads between checkouts | Pass `--output /path/to/test-data` and set `SPATIALDATA_IO_TEST_DATA_DIR=/path/to/test-data` for pytest. The default for both is `data/` from the repository root. |
| Refresh an existing dataset | Add `--force` to the selected download. By default the downloader checks that the reader's input directory exists and is nonempty, then reuses it without hashing its contents. |

Pooch verifies the download before installation. The downloader stages each
dataset under the output parent. A failed fetch or extraction leaves an
existing dataset in place. If several datasets are selected, the remaining
downloads are attempted and the command reports failed keys with exit status 1.

### Shared CI artifacts

The preparation workflow runs monthly and when the registry or preparation
code changes on `main`. It runs the downloader with `--for-artifact` in a
fresh directory. Only entries marked `include_in_artifact = true` qualify.
A manual selection produces a separate `data-selected-<manifest hash>`
artifact and rejects keys without sharing permission.

The integration job looks for a successful preparation run on `main` with
a matching `data-default-<manifest hash>` artifact. It then runs the normal
downloader for missing defaults. If there is no matching artifact, the job
downloads all defaults from their sources. Offline tests run independently.

Downloads of the STOmics mouse eyeball and kidney demos are paused pending
permission for automated access. Their tests still run when the test data
directory contains `stereoseq_mouse_eyeball/` or `stereoseq_mouse_kidney_saw7/`,
respectively. The two human thymus Stereo-seq datasets from Zenodo remain
available through the downloader.

The shared artifact omits unused morphology stacks, transcript CSVs, HTML
reports and auxiliary archives from the Xenium breast and lung bundles.
With the current registry, allow about 4.2 GiB for extracted default data
with the artifact or 4.7 GiB for a fresh direct download, plus space for
staging, the environment and temporary test files. Local downloads retain
the full ZIP contents. Existing directories are reused unless you pass
`--force`.

## Register a dataset

1. **Choose the evidence.** Identify the producer, format or software version,
   and behavior the example exercises. Prefer the smallest representative public
   release with a stable URL or version-specific DOI.

   ```{important}
   Include the original dataset or licence page in a manifest comment and
   record the actual licence or permission in `source`. CC BY 4.0 permits
   redistribution and adaptation with attribution. Public download access
   alone does not establish those permissions.
   [Example data and licensing](add-reader.md#share-example-data)
   ```

2. **Register the layout.** Add a `[[datasets]]` entry to
   `scripts/test_data_downloader/datasets.toml` alongside the other entries
   for the reader. A test refers to the stable `key`. The CLI also accepts
   the reader-oriented `group`. Both start with a lowercase letter or digit
   and may contain lowercase letters, digits, underscores and hyphens.
   Choose a unique key and a unique, single-component `extracted_dir`. For
   large fixtures that should require an explicit selector, set `opt_in = true`.
   Set `include_in_artifact = true` only after confirming permission to
   redistribute the files. Leave it unset for direct downloads only.
   Set `test_path` if the reader's input directory is nested inside it.
   Paths are relative and cannot contain `..`.
3. **Choose one source form** from the table below. For each direct URL,
   compute SHA-256 over the exact upstream bytes, before extracting or
   renaming anything. Compare with the publisher's checksum where available.
   Store the digest as `sha256:` followed by 64 hexadecimal characters.
4. **Check the installation and the reader.** Validate the whole manifest
   with `--list`, fetch the new key into a fresh directory, inspect the
   resulting layout, and run its integration test against that directory.
   Commit the manifest and tests. Downloaded files stay outside Git.

| Source form | Manifest fields and installation | Existing example |
| --- | --- | --- |
| One ZIP | Set `url` and `known_hash` on the dataset. Extraction keeps the ZIP's directory hierarchy. | `seqfish` sets `test_path = "instrument 2 official"` for its nested reader input. |
| DOI repository | Set `doi` to the bare version DOI. Pooch fetches every file and verifies it using the repository's published registry. | `macsima_omap10` uses `10.5281/zenodo.18196366`. |
| Selected files | Add one `[[datasets.assets]]` per URL with its own `known_hash` and unique relative `target`. By default this names a file. With `extract = true` it names the extraction directory for a tar archive. Use `target = "."` to extract at the dataset root. | `xenium_mouse_brain_subset` keeps selected outs members. `visium_v2_1_mouse_brain` combines individual downloads with an extracted tar archive. |

For direct assets that start with a complete field, `prefix_bytes = N`
selects the first `N` bytes of the upstream file. Use a positive integer and
hash exactly those bytes. The server must return an unencoded HTTP 206
response for bytes 0 through `N - 1`. A prefix cannot use `extract`.
Confirm the licence permits sharing the subset, verify the last record is
complete and test the field population. For example, `cosmx_lung5_rep2_fov1`
uses four CSV prefixes and two complete rasters for the same field.

For example, the registration for the small Xenium ZIP is complete with these fields:

```toml
[[datasets]]
key = "xenium_prime_mouse_ileum"
group = "xenium"
extracted_dir = "Xenium_Prime_Mouse_Ileum_tiny_outs"
source = "10x Genomics Xenium 3.0.0, CC BY 4.0"
url = "https://cf.10xgenomics.com/samples/xenium/3.0.0/Xenium_Prime_Mouse_Ileum_tiny/Xenium_Prime_Mouse_Ileum_tiny_outs.zip"
known_hash = "sha256:72dc2353825f6049959fa85e3c0617abd2a7cfb1c19531a2bba2d246fa276cd3"
```

For an asset update, verify the new URL and digest against the intended release
and repeat the fresh install. The command below prints a manifest-ready checksum
for a downloaded file, then exercises the manifest and reader. Substitute the
local filename, key and test selection for your source.

:::::{tab-set}
::::{tab-item} uv
:sync: uv

```bash
uv run --no-sync python -c 'import pooch, sys; print("sha256:" + pooch.file_hash(sys.argv[1]))' source.zip
data_dir=$(mktemp -d)
uv run --no-sync python scripts/test_data_downloader --list
uv run --no-sync python scripts/test_data_downloader --dataset xenium_prime_mouse_ileum --output "$data_dir"
uv run --no-sync pytest tests/unit/test_download_test_data.py
SPATIALDATA_IO_TEST_DATA_DIR="$data_dir" uv run --no-sync pytest -m 'xenium and data' -k xenium_prime_mouse_ileum
```

::::
::::{tab-item} Hatch
:sync: hatch

```bash
hatch run python -c 'import pooch, sys; print("sha256:" + pooch.file_hash(sys.argv[1]))' source.zip
data_dir=$(mktemp -d)
hatch run python scripts/test_data_downloader --list
hatch run python scripts/test_data_downloader --dataset xenium_prime_mouse_ileum --output "$data_dir"
hatch test -- tests/unit/test_download_test_data.py
SPATIALDATA_IO_TEST_DATA_DIR="$data_dir" hatch test -- -m 'xenium and data' -k xenium_prime_mouse_ileum
```

::::
:::::

## Use the fixture in a test

Mirror the reader namespace under `tests/integration/`, for example
`tests/integration/readers/xenium/` or `tests/integration/experimental/pyxa/`. The shared
`require_test_dataset` fixture resolves `extracted_dir/test_path` below the
test data parent, skips when that directory is absent and gives the test the
`data` marker through the collection hook. The test directory supplies the
reader marker. For example, the public seqFISH dataset has 62 cells and 12
features in its first ROI:

```python
from collections.abc import Callable
from pathlib import Path

from spatialdata_io import seqfish


def test_seqfish_roi_dimensions(require_test_dataset: Callable[[str], Path]) -> None:
    sdata = seqfish(require_test_dataset("seqfish"), elements=("table",), rois=("Roi1",), table_target=None)
    assert sdata.tables["table_Roi1"].shape == (62, 12)
```

The [Visium](../readers/visium.md) tests use
`visium_v2_1_cytassist_human_breast_cancer` to check how the reader
distinguishes a gene and two antibodies that share the name `PTPRC`.
The download includes the filtered matrix and spatial archive with both
preview images. It omits the full-resolution microscope image.

The [DBiT](../readers/dbit.md) E10 test checks the archived coordinate
identifiers against the source XY embedding. It uses the published paired
map to prepare nucleotide identifiers and two independent barcode axes in
a temporary directory. Only that prepared copy exercises the spot reader.

Compare scientific results with independently read source values where possible.
Use pytest's `tmp_path` for preparation or Zarr writes so tests can share a
read-only download. Keep an offline synthetic fixture for each supported layout.
The manifest records source terms for each dataset, and reader integration
tests specify which products and versions each fixture exercises. [Testing workflows](testing.md)
