# Reader tables and coordinates

Each table is an AnnData object. Rows in `obs` can represent spots, beads, bins,
cells or nuclei. An image-only read can have no table. The [reader guides](../../readers/index.md) identify each
table, its measured population, feature order, annotations and spatial targets.

Open the [tutorial store](../../getting-started/first-conversion.md#write-and-reopen-the-experiment)
to see the cells and the first few gene names. For another dataset, choose
one of the keys printed by `list(stored.tables)`.

```python
from spatialdata import read_zarr

stored = read_zarr("mouse-ileum.zarr")
print(list(stored.tables))
table = stored.tables["table"]
print(table.shape)
print(table.var_names[:4].tolist())
```

This table has 23 cells and 5,006 features. Its first four genes are
`A1cf`, `A2m`, `Aatf` and `Abca1`.

## Which spatial element does a row describe?

A linked row identifies an object by **region and instance ID together**.
The region names the target element. The instance ID is a value in a label
image or an index in a collection of shapes or points. Use
`get_table_keys()` with a linked table to find the relevant columns.

```python
from spatialdata.models import get_table_keys

target, region_key, instance_key = get_table_keys(table)
print(target)
print(table.obs[[region_key, instance_key]].head(3))
```

For the tutorial, the target is `cell_labels`. The first cell has
`label_id` 1. [Locate its centroid in the mask](../../getting-started/first-conversion.md#locate-a-cell-in-its-mask)
to see how the ID relates to the pixel values.

Unlinked tables can still contain measurements and positions. For linked
tables, keep string IDs such as `"007"` and `"7"` distinct. Numeric IDs can
repeat across regions. For example, a [CosMx](../../readers/cosmx.md)
cell ID is local to one field of view.

A known pixel checks one object. To check every linked row, compare the
IDs for each region with the nonbackground values in its native mask.
This can require reading the entire mask. A mask can contain extra objects.

To change a link or join tables after conversion, see
[SpatialData's annotation guide](https://spatialdata.scverse.org/en/stable/tutorials/notebooks/notebooks/examples/tables.html).

## Where to find annotations and positions

| AnnData field | What it tells you |
| --- | --- |
| `obs` and `var` | One row per observation or feature, in the order of `X`. The guide for each reader identifies the source of the index, annotations and any additional expression layers. |
| `obsm["spatial"]` | Physical positions, when established for every row. This is an `(n_obs, 2)` float64 array in **x, y order and micrometres**. |
| `obsm["spatial_pixels"]`, `obsm["spatial_grid"]` | Native positions with known pixel or grid semantics, where supplied. Some readers keep native XY in `obs` instead. |
| `obsm["spatial_source"]` | An imported position array whose original meaning or units could not be verified. Its values, shape and dtype are preserved. |
| `uns["spatialdata_io_positions"]` | The meaning, units and frame of declared positions. If the entry has a `frame_key`, look up each row's frame in that `obs` column. |
| `uns["spatialdata_attrs"]` | For a linked table, the target element names and the columns identifying each row's region and instance. |
| `uns["spatial"]` | May hold legacy library metadata such as Visium scale factors. Use the position declaration to determine coordinate units. |

## Check coordinate units and frames

Check what the positions represent before measuring distances.
For images and masks, [check raster calibration](rasters.md#check-raster-calibration).
With the Xenium store from the [homepage](../../index.md#convert-a-dataset)
or tutorial open as `stored`, inspect the declaration for `obsm["spatial"]`.

```python
table = stored.tables["table"]
description = table.uns["spatialdata_io_positions"]["coordinates"]["spatial"]
print(description["position"], description["units"], description["frame"])
```

Expect `vendor cell centroid micrometer global`. If the declaration has
`frame_key` instead of `frame`, [select one frame](legacy_anndata.md#choose-a-frame-for-spatial-analysis)
using the named observation column. A region identifies a target element.
Several regions can share a frame.

- **No physical XY.** Check the native positions above. [Classic Visium](../../readers/visium.md#coordinates-and-transformations)
  keeps spot centres in full-resolution pixels. A matching original OME-TIFF
  with equal X and Y pixel sizes can add micrometres. [Visium HD](../../readers/visium_hd.md#coordinates-and-transformations)
  uses the manufactured 2 µm grid. A table with only some rows calibrated
  omits physical XY.
- **Several samples.** Two frames named `global` can have different origins.
  Check a known landmark before overlaying samples. See SpatialData's
  [transformations and coordinate systems](https://spatialdata.scverse.org/en/stable/tutorials/notebooks/notebooks/examples/transformations.html).
- **After registration.** Stored positions are snapshots. Changing a transform
  leaves the table arrays unchanged. [Export new centroids](legacy_anndata.md#recalculate-positions-after-registration)
  to use the current geometry. A standalone AnnData export can use
  `obsm["spatial"]` for pixels or micrometres.

## Expression and counts

When a reader returns expression, `table.X` is an eager SciPy CSR sparse
array with observations as rows and features as columns. The acquisition
determines whether the values are molecule counts, marker intensities or
imported analysis results.

```{warning}
A vendor total in `obs` can cover a different population or feature set from
`X`, for example after feature selection.
Check the reader guide before using a source summary as a library size.
```

### Raw-count precision

:::{dropdown} Check integer limits and duplicate entries

For seqFISH, MERSCOPE, CosMx, Pyxa, raw Stereo-seq and the 10x-backed readers,
completed integer counts use float32 through 2²⁴ and float64 through 2⁵³.
Larger integer results raise an error to avoid rounding. Data already stored
in floating point are validated at their available precision. Related count
arrays, such as MERSCOPE genes and blanks or Stereo-seq expression and exon
counts, share a dtype.

Curio, DBiT, ISS, Steinbock and Stereo-seq analysis can import expression
matrices with repeated entries for a row and feature. Those contributions add.
Integer data retain their dtype when the sums fit, or promote to a floating
dtype that preserves all values exactly. A warning identifies affected inputs
and dtype changes. Processed expression keeps its scientific meaning even
when its values are signed or fractional.

:::

## Saving a table

```{important}
Use SpatialData Zarr to retain a table, its target elements and their
transformations together. An H5AD file stores the table, annotations and
embeddings. Any retained region names still refer to the source targets.
```

Reopening a store can return a SciPy sparse matrix instead of the sparse array
returned by the reader. Reading back categorical text can also change its
missing-value sentinel while preserving category membership and order.

For examples of saving an independent H5AD, importing an older image library
or exporting positions from linked shapes, see [Work with AnnData tables](legacy_anndata.md).
