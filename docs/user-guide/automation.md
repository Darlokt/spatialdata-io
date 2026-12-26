# Automate conversions

First run one [command-line conversion](../reference/cli.md) and [check the saved store](spatialdata/saving.md).
Use one output directory per sample. Keep the sample ID in the directory
name so downstream tasks can use the same element keys across stores.

## Convert a batch in Bash

This script expects one or more Xenium sample directories, each containing
an `outs/` bundle. Run it from a working directory with space for the stores.

```bash
#!/usr/bin/env bash
set -eu

if [ "$#" -eq 0 ]; then
    echo "Usage: convert.sh SAMPLE_DIRECTORY ..." >&2
    exit 2
fi

mkdir -p results
for sample in "$@"; do
    name=$(basename "$sample")
    python -m spatialdata_io xenium \
        --input "$sample/outs" --output "results/$name.zarr" \
        --elements table --elements cell_labels
done
```

Save it as `convert.sh` and run `bash convert.sh run/slide1 run/slide2`.
Use distinct sample names and fresh destinations. Measure memory and disk
usage on one sample before running several conversions in parallel. Each successful command
saves the table and cell mask. If a command fails, the script stops.

### Retry one failed sample

A failed write can leave a partial store. After fixing the input, retry
only that sample with a fresh destination. For example, if `slide1` failed,
leave `results/slide1.zarr` untouched and run

```bash
python -m spatialdata_io xenium \
    -i run/slide1/outs -o results/slide1-retry.zarr \
    --elements table --elements cell_labels
```

[Verify the new store](spatialdata/saving.md#reopen-the-store) with
`read_zarr("results/slide1-retry.zarr")`. Use that path for downstream
tasks. Resume the batch with only the samples that have yet to run.

## Stage a Nextflow task

Pass one complete export directory per task. For the Xenium example, stage
the directory as `outs`, run the command below in an environment with
spatialdata-io installed and declare `cells.zarr` as a directory output.

```bash
python -m spatialdata_io xenium -i outs -o cells.zarr \
    --elements table --elements cell_labels
```

Carry the sample ID alongside the output when collecting results.
A symlink to the whole export works with the default
[strict path policy](spatialdata/paths.md#choose-a-path-policy). If individual
files link outside that directory, check their targets and use
`--path-policy relaxed` for trusted inputs. Keep linked files accessible
to workers and related OME-TIFF members together under their original names.

Publish outputs only after the task succeeds. [Check the saved table and its target](spatialdata/saving.md#check-a-linked-table) before combining samples.
