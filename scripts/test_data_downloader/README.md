# Optional test-data downloader

Run the downloader from the repository root. List the registered keys and reader groups with either command:

```bash
uv run --isolated --only-group download python scripts/test_data_downloader --list
# or
hatch run python scripts/test_data_downloader --list
```

Replace `--list` with `--dataset KEY` or `--group GROUP` to install the
selection under `data/`. Large opt-in datasets require an explicit key or
group. The [dataset registry](datasets.toml) records the producer, version,
source terms and files for each entry.

Use `--for-artifact` in a fresh output directory to prepare only datasets
marked `include_in_artifact = true`. Downloads of the two STOmics mouse demos
are paused pending permission for automated access. Their tests still use
existing local copies.

Use `--isolated` after `uv run` to keep an existing project
environment intact when installing only the download group.

The [developer guide](../../docs/development/datasets.md) covers shared download
locations, checksum verification, registering a ZIP, DOI or selected files,
and running the integration tests against a fresh download.
