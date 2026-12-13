# What a reader table contains

Start with `list(sdata.tables)` to see which tables the reader returned. Each
table is an AnnData object. Rows in `obs` can represent spots, beads, bins,
cells or nuclei. Some tables contain only channel metadata, and an image-only
read can have no table. The [reader guides](../../readers/index.md) identify each
table, its measured population, feature order, annotations and spatial targets.

Open the [tutorial store](../../getting-started/first-conversion.md#write-and-reopen-the-experiment)
to see the cells and the first few gene names. For another dataset, choose
one of the keys printed by `list(sdata.tables)`.

```python
from spatialdata import read_zarr

sdata = read_zarr("mouse-ileum.zarr")
print(list(sdata.tables))
table = sdata.tables["table"]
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
`label_id` 1. [Locate its centroid in the mask](coordinates.md#locate-a-cell-in-its-mask)
to see how the ID relates to the pixel values.

A table without a link can still contain useful measurements and positions.
Check the reader's output before looking up an instance. Keep string IDs
such as `"007"` and `"7"` distinct. Numeric IDs can repeat in different regions.

| Reader | What to match |
| --- | --- |
| [Curio](../../readers/curio.md) and [DBiT](../../readers/dbit.md) | Match `bead_id` to `spot_circles` or the complete `spot_id`, including its suffix, to `spot_squares`. |
| [CosMx](../../readers/cosmx.md) | A linked `cell_ID` is local to a field of view. Select `table` and `cell_labels` together for mask linkage. |
| [seqFISH](../../readers/seqfish.md#anndata-tables) | `instance_id` identifies an object in the selected ROI labels, boundaries or circles. With `table_target=None`, the table retains IDs and physical centroids without a region link. |
| [Pyxa](../../readers/pyxa.md) | The expression table links to `cell_centroids`. A `cell_id` can occur on many slice polygons or molecules. With derived labels, use `label_id` for voxel values. |
| [ISS](../../readers/iss.md) and [Steinbock](../../readers/steinbock.md) | Choose the H5AD and the mask from the same segmentation. Readers leave pixels lazy, so they cannot confirm every ID is present. ISS masks can include extra cells. |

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

A [standalone legacy export](legacy_anndata.md) can also use `spatial` for
pixel XY. Check the position declaration before measuring distances.

For example, a Xenium table stores vendor centroids in `obsm["spatial"]`.
Classic Visium always stores spot centres in `obsm["spatial_pixels"]`. When
the original image supplies isotropic OME spacing on the Space Ranger grid,
the table also stores those centres in micrometres in `obsm["spatial"]`.
[Coordinate systems and calibration](coordinates.md)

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

(persistence-ownership-and-numerical-limits)=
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
