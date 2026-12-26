# Atera exports {bdg}`Experimental`

To save a focus image, cell mask and counts together, use the
[Atera reader](../readers/atera.md#selecting-elements) with
`elements=("morphology_focus", "cell_labels", "table")`.
For a single output file, choose the writer that matches your input.

| Goal | Start with | Output |
| --- | --- | --- |
| [Save a cell-feature matrix](#save-a-cell-feature-matrix) | An Atera table or an ROI with its manifest and count archive | Native Atera Zarr ZIP |
| [Prepare transcripts for Proseg](#prepare-transcripts-for-proseg) | An ROI with its manifest and transcript archive | Parquet file for `proseg --xenium` |

Both writers are experimental. They publish a file only after the export
succeeds and leave existing files untouched.

## Save a cell-feature matrix

Use {func}`~spatialdata_io.write_atera_cell_feature_matrix` for a
[native Atera ZIP](https://www.10xgenomics.com/support/software/atera-onboard-analysis/latest/analysis/output-zarr-cfmatrix).
Start with the region of interest (ROI) containing `experiment.spatial`
and the matrix ZIP it names. Both examples keep all features, including
controls, in source order. Run them outside the ROI and choose a new
file in a directory that supports hard links.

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

Choose a fresh `counts.zarr` directory. Run both commands together so a
failed conversion stops the export.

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

### Use an existing table

In Python, pass a SpatialData object or its AnnData table directly. On the
CLI, run just the second command with the path to your existing SpatialData
Zarr store. Keep the native
barcode and feature ID indexes, `obs["cell_id"]`, and the feature columns
listed under [AnnData tables](../readers/atera.md#anndata-tables). If you normalized `X`,
select a raw count layer with `x_layer="counts"` or `--x-layer counts`.
Counts must be nonnegative integers that fit in int32.

Check any annotations you added before exporting. The writer includes
extra `obs` and `var` columns. Plain text columns must contain only strings.
Missing values in plain text, integer or boolean columns prevent export.
Embeddings in `obsm` and `varm` must be numeric, two-dimensional NumPy arrays.
The writer skips `obsm["spatial"]`.

For a column of repeated labels such as `review_status` with values
`"yes"`, `"no"` and missing entries, use a categorical column to preserve
the missing entries. Work on a copy of the annotated table in `data`.

```python
from spatialdata_io import write_atera_cell_feature_matrix

export = data.tables["table"].copy()
export.obs["review_status"] = export.obs["review_status"].astype("category")
write_atera_cell_feature_matrix(export, "reviewed.zarr.zip")
```

### Choose the storage order

The default writes cell-major CSR. To write the optional
`csc_cell_feature_matrix.zarr.zip` from the same table, use
`major_axis="feature"` or `--major-axis feature`. Allow memory for the
additional CSC copy. Both files keep the same cell and feature order.

## Prepare transcripts for Proseg

Use {func}`~spatialdata_io.write_atera_proseg` on the original ROI to
recover storage tile names and native transcript IDs when present.
Keep `experiment.spatial` and the transcript ZIP it names together.
You can omit the count matrix, images and segmentation archives.
Choose a new Parquet file in a directory that supports hard links.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import write_atera_proseg

write_atera_proseg("ROI", "transcripts.parquet")
```
:::
:::{tab-item} Command line
:sync: cli

```bash
python -m spatialdata_io write-atera-proseg -i ROI -o transcripts.parquet
```
:::
::::

Check the exported row count and fields before running segmentation.
This reads only the Parquet metadata.

```python
import pyarrow.parquet as pq

metadata = pq.read_metadata("transcripts.parquet")
print(metadata.num_rows, metadata.schema.names)
```

Expect one row per molecule, including controls and low-quality detections.

### Run Proseg

With [Proseg](https://github.com/dcjones/proseg/tree/v3.2.0#xenium) installed
separately, use its Xenium input preset.

```bash
proseg --xenium transcripts.parquet --output-spatialdata refined.zarr
```

### What the Parquet file contains

The file keeps source order. Proseg applies its own filters. The file preserves
XYZ in µm, quality scores, feature names and the nucleus overlap flag.
This flag tells Proseg which assigned molecules lie inside a nucleus.
Unassigned cells use `UNASSIGNED`. Other cell IDs are exact decimal strings.
`fov_name` identifies a storage tile. If any populated tile lacks native
transcript IDs, `transcript_id` is the zero-based row number across all tiles.
Keep the original coordinates for registration because Proseg normalizes Z.
