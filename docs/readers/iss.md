# In situ sequencing (ISS, experimental)

The experimental reader {func}`spatialdata_io.experimental.iss` imports an
image, its segmentation and an H5AD expression table from an in situ
sequencing workflow. You specify the three files because ISS pipelines have
no common layout or format version.

## Input

Pass a dataset directory and specify all three files. Set `raw_image_file`
and `labels_file` to TIFF-family rasters and `table_file` to an H5AD. Use
`instance_key` if mask IDs are stored in a column rather than the observation
index. See [Required files](#required-files).

```python
from spatialdata_io.experimental import iss

sdata = iss("dataset", raw_image_file="raw.tiff", labels_file="labels.tiff", table_file="cells.h5ad")
table = sdata.tables["table"]
first_cell_counts = table[:1].X
```

## Output

| Element | Contents |
| --- | --- |
| `images["<dataset_id>_raw_image"]` | Lazy `c, y, x` image with source channel order and dtype. |
| `labels["<dataset_id>_labels_image"]` | Lazy `y, x` segmentation with source integer dtype. Zero denotes background. |
| `tables["table"]` | H5AD table in source observation and feature order, linked to the labels. |

The default `dataset_id` is `"region"`. Raster axes come from TIFF metadata.
For an ambiguous raw image, supply `data_axes` as one string such as `"CYX"`.
Grayscale images receive one channel and singleton nonspatial axes can be
removed. Declared RGB(A) samples use `r, g, b` (and `a` for declared alpha).
Other channels take OME names or IDs when available, otherwise positions.

Complete OME X and Y physical sizes on the raw image map both rasters to
`global` in micrometres without moving the origin. OME sizes that the mask
declares must agree. With incomplete calibration, or if `data_axes` moves
X or Y, both rasters use `image_pixels`.

The image and labels use the shared `(1, 1024, 1024)` and `(1024, 1024)`
output chunks, respectively. Automatic sizing gives the image and mask the
same level shapes and spatial chunks. With a 64-bit mask, both rasters stay
single-scale to preserve exact IDs and a common grid. Keep TIFF files
available until lazy computation or writing is complete.
See [raster options](../user/rasters.md).

### AnnData tables

| AnnData field | Contents |
| --- | --- |
| `X`, optional `layers["counts"]` | Eager, finite CSR expression or counts. |
| `obs_names`, `var_names` | Source observation and feature names in source order. Duplicate feature names are made unique. |
| `obs["region"]` | Categorical target name `<dataset_id>_labels_image`. |
| `obs["instance_id"]` or `obs[instance_key]` | Positive label value. By default, the reader derives uint64 IDs from observation names consisting of ASCII digits, allowing leading zeros. `instance_key` uses a unique, non-null integer column instead. |
| `obsm["spatial_source"]` | Original `obsm["spatial"]`, when available, with unspecified units and axes. |

Other source annotations and layers are retained, with a warning if a name
needs sanitizing. Duplicate sparse entries are summed and reported. Integer
overflow promotes to a supported floating dtype only if exact. IDs must fit
the label dtype. Label pixels remain lazy, so the reader does not scan the mask
for membership.

## Required files

```text
dataset/
├── raw.tiff     # raw_image_file
├── labels.tiff  # labels_file
└── cells.h5ad   # table_file
```

Rasters are TIFF-family files (`.tif`, `.tiff` or `.btf`), each with one
series read at full resolution. Relative paths resolve from the dataset root
and absolute file paths can be external. See [dataset paths](../user/paths.md).

```{warning}
Images and masks must already share a pixel grid. The reader checks their YX
dimensions and relies on the caller to establish their registration.
```

## Command line

```bash
python -m spatialdata_io iss --input dataset --output sample.zarr \
  --raw-image-file raw.tiff --labels-file labels.tiff --table-file cells.h5ad
```
