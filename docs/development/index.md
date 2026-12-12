# Development

For your first checkout, follow the [contributing guide](../contributing.md) to
install the tools and run the tests. If you need a real instrument dataset,
[start with one registered test dataset](datasets.md).

## Change a reader

[Reader design](readers.md) defines the [Python API](readers.md#public-python-api),
[product selection](readers.md#choose-how-callers-select-outputs),
[output keys](readers.md#name-the-returned-elements),
[module responsibilities](readers.md#implement-one-path-from-layout-to-result)
and [CLI conventions](readers.md#match-the-cli-to-the-python-reader).
[Follow a Xenium selection](reader-workflow.md) from a script or Nextflow
task through discovery, geometry, linkage and writing a Zarr store.

```{toctree}
:hidden:

../contributing
../contributing_io
readers
reader-workflow
```

## Implement reader outputs

Use [the shared utilities](contracts.md) for file discovery, errors, metadata and
provenance. Consult [rasters and geometry](rasters.md) for lazy pixel access,
transformations and invalid polygons. Use [tables and transcript points](tables.md)
for sparse counts, Arrow schemas, AnnData positions and region linkage.

```{toctree}
:hidden:

contracts
rasters
tables
```

## Check your change

[Download or register test data](datasets.md) for a public workflow, then use
[the testing guide](testing.md) to check the format contract.

```{toctree}
:hidden:

datasets
testing
```
