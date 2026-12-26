# Cell-feature matrix {bdg}`Experimental`

Use {func}`~spatialdata_io.write_atera_cell_feature_matrix` to export a
[native Atera ZIP](https://www.10xgenomics.com/support/software/atera-onboard-analysis/latest/analysis/output-zarr-cfmatrix).
To keep the table with its segmentation and images, [save a SpatialData store](../../readers/atera.md#quick-conversion).

## Write the archive

Start with an Atera ROI containing `experiment.spatial` and its count
matrix. Keep the original ZIP in place. Run the example outside the ROI
and choose a new output file on a filesystem that supports hard links.
Both methods keep all features, including controls, in source order.
The CLI also needs a fresh `counts.zarr` directory. Run the two commands
together so a failed read stops the export.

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
    --elements table --table-target none --feature-types all &&
python -m spatialdata_io write-atera-cell-feature-matrix \
    -i counts.zarr -o cell_feature_matrix.zarr.zip
```
:::
::::

The output `cell_feature_matrix.zarr.zip` contains one cell-by-feature
matrix. It keeps native identifiers and centroid columns. The archive
omits the SpatialData region, label ID, spatial embedding and any other
count layers. It does not create an ROI manifest or segmentation.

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

Existing files are left untouched. If a write fails, check the destination
directory, free space and hard-link support before retrying.
