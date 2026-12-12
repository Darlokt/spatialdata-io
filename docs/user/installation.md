# Install spatialdata-io

Use Python 3.12 or newer in a dedicated environment. Install the package
in the environment where you run your analysis.

```bash
python -m pip install spatialdata-io
```

## Check the installation

Run both commands with the same Python interpreter.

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
[changelog](../changelog.md) when upgrading. Reader names, options and output
keys can change between versions.

If you are following a development checkout, install that checkout from its
repository root in a separate environment.

```bash
python -m pip install -e .
```

Run the version check again. If a reader or option is missing,
[check the active environment](troubleshooting.md#check-the-active-environment).

## Choose your first read

- [Find a reader for your own experiment](../readers/index.md).
- [Download and convert a small public dataset](first-conversion.md).
- [Create and convert a TIFF locally](first-image.md).
