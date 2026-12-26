# Convert a sample dataset

Learn how to read a dataset into SpatialData, inspect the link between
cell counts and a segmentation mask, and save and reopen a Zarr store.

This tutorial uses a small Xenium experiment. For [your own dataset](conversion.md),
choose the [reader for your format](../readers/index.md) and check its output
names. The steps to save and reopen the store are the same across dataset readers.

[Install spatialdata-io](installation.md) and start in an empty working
directory. To run the conversion in a shell, follow the
[command-line example](../reference/cli.md) after extracting the sample.

## Get the experiment

Download the **mouse ileum, nuclear expansion** example from the Xenium
Onboard Analysis 3.0 collection. 10x Genomics distributes this 12 MB ZIP
under CC BY 4.0. It contains three small tissue patches sampled across two
fields of view. [10x Genomics example datasets](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/resources/xenium-example-data)

```bash
curl --fail --location --output mouse-ileum.zip \
  https://cf.10xgenomics.com/samples/xenium/3.0.0/Xenium_Prime_Mouse_Ileum_tiny/Xenium_Prime_Mouse_Ileum_tiny_outs.zip &&
python -m zipfile -e mouse-ileum.zip mouse-ileum
```

You can also download the ZIP in a browser and extract it into `mouse-ileum/`.
That directory should contain `experiment.xenium`, `cell_feature_matrix.h5`,
`cells.zarr.zip`, and `morphology_focus/`.

```{important}
Leave the inner Zarr ZIPs in place.
```

## Read the cells and find their segmentation

Run the Python examples in order. Pass the directory containing
`experiment.xenium` to the Xenium reader. This experiment's morphology image
has several resolutions. Inspect the axes at [native resolution](../user-guide/spatialdata/rasters.md#select-the-base-array)
using `scale0`.

```python
from spatialdata_io import xenium

sdata = xenium("mouse-ileum")
cells = sdata.tables["table"]
print(cells.shape)
print(cells.obs["region"].unique().tolist())
print(sdata.images["morphology_focus"]["scale0"]["image"].dims)
```

The output gives the table shape, the linked segmentation and the image axes.

```text
(23, 5006)
['cell_labels']
('c', 'y', 'x')
```

`cells` is an AnnData table, the annotated matrix used across scverse
{cite:p}`Virshup_2023`. Its 23 rows are cells and its 5,006 columns are
features. `cells.X` contains sparse counts. The `region` column tells you
which segmentation the table annotates. A row's `label_id` is the integer
value of that cell in `sdata.labels["cell_labels"]`. See the first three
identifiers and their XY centroids in micrometres.

```python
print(cells.obs[["region", "label_id"]].head(3))
print(cells.obsm["spatial"][:3])
```

In this example, the first cell is `akkfpngo-1`. Its label is `1` and
its centroid is approximately (422.65, 287.56) µm. Use the label to find
the cell in the mask. Below you can [check its position](#locate-a-cell-in-its-mask)
against the saved pixels.

## Write and reopen the experiment

Choose a fresh output directory. If you have already run this example,
open the existing store directly or change the destination in both calls.

```{important}
The morphology image and segmentation masks are lazy. Keep the extracted
dataset available while you write the store.
```

```python
from spatialdata import read_zarr
from spatialdata.models import get_table_keys

sdata.write("mouse-ileum.zarr")
restored = read_zarr("mouse-ileum.zarr")
reloaded_cells = restored.tables["table"]

assert get_table_keys(reloaded_cells) == ("cell_labels", "region", "label_id")
print(reloaded_cells.shape)
print(sorted(restored.labels))
assert reloaded_cells.obs_names.equals(cells.obs_names)
assert (reloaded_cells.X != cells.X).nnz == 0
```

You now have a `mouse-ileum.zarr/` directory containing the cells, images,
labels, shapes and transcript points together. The reopened table has the
same 23 cells and count values, and the masks are `cell_labels` and
`nucleus_labels`. In a new Python session you can start directly with
`read_zarr("mouse-ileum.zarr")`.

If you see `no parent found for` a label while reopening, see
[how to check the mask and its table link](../user-guide/troubleshooting.md#no-parent-found-for-a-label).

### Locate a cell in its mask

This optional check works in a fresh session with just the saved store.
Look up the pixel containing the first cell's centroid. The table gives **x, y** in
micrometres. The mask uses **row, column** in pixels. Invert the mask's
transformation to go from the `global` frame to the native grid.

```python
import numpy as np
from spatialdata import read_zarr
from spatialdata.transformations import get_transformation
from xarray import DataTree

stored = read_zarr("mouse-ileum.zarr")
table = stored.tables["table"]
mask = stored.labels["cell_labels"]
pixels = mask["scale0"]["image"] if isinstance(mask, DataTree) else mask

to_global = get_transformation(mask, to_coordinate_system="global")
to_pixels = to_global.inverse().to_affine_matrix(("x", "y"), ("x", "y"))
x_um, y_um = table.obsm["spatial"][0]
x, y, _ = to_pixels @ [x_um, y_um, 1]
column, row = np.floor([x, y]).astype(int)
if not (0 <= row < pixels.sizes["y"] and 0 <= column < pixels.sizes["x"]):
    raise ValueError("Centroid outside the cell mask")
label = pixels.isel(y=row, x=column).to_numpy().item()
print(row, column, label, table.obs["label_id"].iloc[0])
```

You should see `1353 1988 1 1`. Pixel centres on this grid start at
(0.5, 0.5), so rounding down selects the pixel containing the position.
Only the selected pixel's chunk needs to load from the store.

The two labels agree for this cell. A centroid can fall outside an
irregular cell. Use the [region and instance ID](../user-guide/spatialdata/tables.md#which-spatial-element-does-a-row-describe)
to identify the cell in that case.

## Explore the saved experiment

- [Inspect the features and table links](../user-guide/spatialdata/tables.md).
- [Check coordinate units and frames](../user-guide/spatialdata/tables.md#check-coordinate-units-and-frames).
- [Read a small window of pixels](../user-guide/spatialdata/rasters.md#select-the-base-array).
- [Check the saved versions or troubleshoot a conversion](../user-guide/troubleshooting.md).

For a smaller selection, check the [Xenium input requirements](../readers/xenium.md).
For a different instrument, [find its reader](../readers/index.md).
