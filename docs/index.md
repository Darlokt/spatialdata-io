# <span class="visually-hidden">spatialdata-io</span><img class="home-wordmark dark-light" src="_static/img/spatialdata_io.svg" alt="">

Convert spatial omics datasets to [SpatialData](https://spatialdata.scverse.org/en/stable/tutorials/notebooks/notebooks/examples/intro.html) in Python or
from the command line. Save images, masks, transcripts and expression tables
together in a Zarr store.

:::{div} start-actions

```{button-ref} readers/index
:color: primary

Find a reader
```
```{button-ref} getting-started/conversion
:color: primary
:outline:

Convert your own dataset
```

:::

**No data yet?** [Create a two-channel TIFF locally](getting-started/first-image.md)
or [try the Xenium tutorial](getting-started/first-conversion.md) with a 12 MB download.

## Install spatialdata-io

Choose your package manager and use Python 3.12 or newer.

```{include} getting-started/installation.md
:start-after: <!-- install-tabs-start -->
:end-before: <!-- install-tabs-end -->
```

[Check your installation](getting-started/installation.md#check-the-installation) before converting your first dataset.

## Convert a dataset

For example, start with a [Xenium export](readers/xenium.md) in `outs/`.
Choose **one** method to save the expression table and cell mask. Keep
the input available until the write finishes and use a new destination.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import xenium

sdata = xenium(
    "outs",
    elements=("table", "cell_labels"),
)
sdata.write("sample.zarr")
```
:::
:::{tab-item} Command line
:sync: cli

```bash
python -m spatialdata_io xenium \
    -i outs -o sample.zarr \
    --elements table --elements cell_labels
```
:::
::::

[Reopen the store](user-guide/spatialdata/saving.md) in Python. You should see `table` under
Tables and `cell_labels` under Labels. Each table row's `label_id` identifies
the cell by its pixel value in the mask.

```python
from spatialdata import read_zarr

stored = read_zarr("sample.zarr")
print(stored)
```

If you see `no parent found for` a label, [check its table link](user-guide/troubleshooting.md#no-parent-found-for-a-label).

## Where to go next

- **Start from a file.** [Read an image or GeoJSON](readers/generic.md)
  or [import a spatial AnnData](user-guide/spatialdata/legacy_anndata.md#import-an-older-spatial-anndata).
- **Customize the conversion.** [Choose elements](user-guide/spatialdata/selection.md), look up
  [Python arguments](reference/api.md) or check [CLI options](reference/cli.md#commands-and-options).
- **Check the result.** [Inspect table links](user-guide/spatialdata/saving.md#check-a-linked-table), [check coordinates](user-guide/spatialdata/tables.md#check-coordinate-units-and-frames)
  or [troubleshoot a conversion](user-guide/troubleshooting.md).

## About the project

For analysis and visualization after conversion, see the
[SpatialData documentation](https://spatialdata.scverse.org/en/stable/).
To support a new format, [add a reader](development/add-reader.md).

If you use SpatialData in your work, please cite {cite:t}`marconatoSpatialDataOpenUniversal2024`.
spatialdata-io is part of [scverse](https://scverse.org/about/roles)
{cite:p}`Virshup_2023` and is fiscally sponsored by
[NumFOCUS](https://numfocus.org/project/scverse).

```{toctree}
:caption: Getting started
:hidden:
:maxdepth: 1

Installation <getting-started/installation>
getting-started/conversion
getting-started/first-conversion
TIFF image tutorial <getting-started/first-image>
```

```{toctree}
:caption: User guide
:hidden:
:maxdepth: 1

user-guide/spatialdata/selection
user-guide/spatialdata/paths
Image chunks and pyramids <user-guide/spatialdata/rasters>
user-guide/spatialdata/tables
user-guide/spatialdata/saving
AnnData import and export <user-guide/spatialdata/legacy_anndata>
user-guide/automation
Troubleshooting <user-guide/troubleshooting>
```

```{toctree}
:caption: Reference
:hidden:
:maxdepth: 1

Python API <reference/api>
Command line (CLI) <reference/cli>
```

```{toctree}
:caption: Readers
:hidden:
:maxdepth: 1

Find a reader <readers/index>
Akoya QPTIFF scans <readers/akoya_qptiff>
Atera <readers/atera>
CODEX Processor <readers/codex>
readers/cosmx
readers/curio
readers/dbit
Images and GeoJSON <readers/generic>
readers/iss
readers/macsima
readers/mcmicro
readers/merscope
readers/pyxa
readers/seqfish
readers/steinbock
readers/stereoseq
readers/visium
readers/visium_hd
readers/xenium
```

```{toctree}
:caption: Writers
:hidden:
:maxdepth: 1

writers/atera
```

```{toctree}
:caption: Development
:hidden:
:maxdepth: 3

Contributing <development/contributing>
Add a reader <development/add-reader>
Reader design <development/readers>
Implementation guides <development/implementation/index>
Worked example <development/reader-workflow>
Test a reader <development/testing>
Test datasets <development/datasets>
```

```{toctree}
:caption: Project
:hidden:
:maxdepth: 1

project/changelog
Bibliography <project/bibliography>
```
