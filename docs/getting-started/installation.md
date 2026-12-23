# Install spatialdata-io

Use Python 3.12 or newer. Choose the package manager you use for your analysis.
pip and uv install from [PyPI](https://pypi.org/project/spatialdata-io/).
Pixi and conda use [conda-forge](https://anaconda.org/conda-forge/spatialdata-io).

<!-- install-tabs-start -->
::::{tab-set}
:sync-group: environment

:::{tab-item} pip
:sync: pip

Activate your Python environment first.

```bash
python -m pip install spatialdata-io
```
:::
:::{tab-item} uv
:sync: uv

Run this from your uv project directory.

```bash
uv add spatialdata-io
```
:::
:::{tab-item} Pixi
:sync: pixi

Run this in a Pixi workspace that uses conda-forge.

```bash
pixi add spatialdata-io
```
:::
:::{tab-item} conda
:sync: conda

Activate your conda environment first.

```bash
conda install -c conda-forge spatialdata-io
```
:::
::::
<!-- install-tabs-end -->

## Check the installation

Run both commands in the environment where you installed spatialdata-io.
If you use uv or Pixi without activating the environment, prefix each
`python` command with `uv run` or `pixi run` in your project directory.

```bash
python -c "import spatialdata_io as io; print(io.__version__)"
python -m spatialdata_io --help
```

The first command prints the installed package version. The second lists the
available readers. In a notebook, run `import spatialdata_io as io` followed
by `print(io.__version__)` to check the version your kernel sees.

## Match the examples to your version

These pages were built for **{sub-ref}`release`**. For a published release,
use the [stable documentation](https://spatialdata.scverse.org/projects/io/en/stable/)
or choose the version matching your installation. Check the
[changelog](../project/changelog.md) when upgrading. Reader names, options,
element keys and metadata fields can change without a deprecation period.
Update scripts to use the documented names. For an existing store,
[check which version wrote it](../user-guide/troubleshooting.md#check-a-saved-result).

If you are following a development checkout, install that checkout from its
repository root in a separate environment.

```bash
python -m pip install -e .
```

Run the version check again. If a reader or option is missing,
[check the active environment](../user-guide/troubleshooting.md#check-the-active-environment).

## Choose your first read

- [Convert your own dataset](conversion.md).
- [Download and convert a small public dataset](first-conversion.md).
- [Create and convert a TIFF locally](first-image.md).
