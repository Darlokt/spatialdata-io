# Cell-feature matrix {bdg}`Experimental`

Use {func}`~spatialdata_io.write_atera_cell_feature_matrix` to save a single
[Atera matrix archive](https://www.10xgenomics.com/support/software/atera-onboard-analysis/latest/analysis/output-zarr-cfmatrix).
The archive uses Atera barcodes, packed cell IDs and feature IDs to identify
the rows and columns. A table from a different platform may lack these identifiers.

For a [SpatialData store](../../readers/atera.md#quick-conversion), use
`sdata.write("sample.zarr")` or the `atera` command. Use this separate
exporter for a native Atera ZIP. The Python exporter can use the table
directly without first saving a SpatialData store.

## Write the archive

This example keeps all features, including controls, in source order.
Run it outside the original ROI directory and choose a new output file.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import atera, write_atera_cell_feature_matrix

data = atera("ROI", elements=("table",), table_target=None, feature_types="all")
write_atera_cell_feature_matrix(data, "cell_feature_matrix.zarr.zip")
```
:::
:::{tab-item} Command line
:sync: cli

```bash
python -m spatialdata_io atera -i ROI -o counts.zarr \
    --elements table --table-target none --feature-types all
python -m spatialdata_io write-atera-cell-feature-matrix \
    -i counts.zarr -o cell_feature_matrix.zarr.zip
```
:::
::::

## Use an existing table

Python also accepts the in-memory AnnData table directly. Keep the native
barcode and feature ID indexes, `obs["cell_id"]`, and the feature columns
listed under [AnnData tables](../../readers/atera.md#anndata-tables). If you normalized `X`,
select a raw count layer with `x_layer="counts"` or `--x-layer counts`.
Counts must be nonnegative integers that fit in int32.

## Choose the storage order

The default writes cell-major CSR. To write the optional
`csc_cell_feature_matrix.zarr.zip` from the same table, use
`major_axis="feature"` or `--major-axis feature`. Allow memory for the
additional CSC copy. Both files keep the same cell and feature order.
Each file contains only the selected table. The writer does not create an
ROI manifest or regenerate segmentation.

The writer batches the sparse buffers directly into one ZIP in a private
directory beside the destination. It publishes the file only after the
archive closes successfully. Choose a new filename. An existing file or
one created during export is left untouched.
