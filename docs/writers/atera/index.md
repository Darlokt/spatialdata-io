# Atera {bdg}`Experimental`

Choose a writer based on the data you have and what you want to do next.
Both writers are experimental. Their options and output formats may change.

| Goal | Input | Output |
| --- | --- | --- |
| [Save a cell-feature matrix](cell-feature-matrix.md) | An Atera table in SpatialData or AnnData | A native Atera Zarr ZIP archive |
| [Prepare transcripts for Proseg](proseg.md) | An original Atera ROI with its transcript archive | A Parquet file for `proseg --xenium` |

Choose a new filename in an existing directory on a filesystem that supports
hard links. Both writers leave existing files untouched and publish the
output only after the export succeeds.

To convert an ROI to a SpatialData Zarr store, use the [Atera reader](../../readers/atera.md).

```{toctree}
:hidden:
:maxdepth: 1

cell-feature-matrix
proseg
```
