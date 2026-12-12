# What a reader table contains

Start with `list(sdata.tables)` to see which tables the reader returned. Each
table is an AnnData object. Rows in `obs` can represent spots, beads, bins,
cells or nuclei. Some tables contain only channel metadata, and an image-only
read can have no table. The [reader guides](../readers/index.md) identify each
table, its measured population, feature order, annotations and spatial targets.

For [ISS](../readers/iss.md), `obs["label_id"]` links rows to `cell_labels`.
The mask can also contain cells omitted from expression. The caller verifies
membership because reading the table leaves mask pixels lazy.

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

[seqFISH](../readers/seqfish.md#anndata-tables) links each ROI table by
`instance_id` to its selected labels, boundaries or circles. With
`table_target=None` it keeps the original IDs and physical centroids
without a region link.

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

[DBiT](../readers/dbit.md) preserves H5AD row order. Match each row to
`spot_squares` by its full `spot_id`, including any suffix. The discrete
`array_B` and `array_A` columns are one-based. The `spatial_grid` embedding
holds the corresponding XY centres.

## Which spatial element does a row describe?

For a linked table, `table.uns["spatialdata_attrs"]` identifies the region and
instance columns. The region names the target element, for example a label
image. The instance ID selects the object within it, for example a label
value. The **pair** identifies the object. Two samples can use the same numeric
label in different images. Keep source string identifiers as strings so that
values such as `"007"` remain distinct from `"7"`.

For [Steinbock](../readers/steinbock.md#selecting-elements), choose the H5AD
and the segmentation that produced it together. Pixel membership is unchecked.

In [Curio Seeker](../readers/curio.md), `bead_id` links each expression row
to one capture bead in `spot_circles`. Optional analysis adds annotations
without changing the bead order or target.

In [CosMx](../readers/cosmx.md), `cell_ID` can repeat across fields of view.
Select `table` and `cell_labels` together to link each row to its FOV mask.
A table without masks keeps `fov` and `cell_ID` and omits `region`.

In a [Stellaromics Pyxa region](../readers/pyxa.md), the unique index of the 3D
`cell_centroids` points is the expression table's target. The `cell_id` on
slice polygons and transcript points can occur many times. Use it to look up
the source cell for each geometry or molecule. When both `cells` and `cell_labels` are selected,
`table.obs["label_id"]` maps positive raster values to those same cells.

Inspect a linked table in Python:

```python
table = next(iter(sdata.tables.values()))
linkage = table.uns["spatialdata_attrs"]
print(table.obs[[linkage["region_key"], linkage["instance_key"]]].head())
```

A target name establishes linkage. Distance measurements also require
[coordinate units and frames](coordinates.md). Group rows by the declared
frame when analysing independent samples. Label pixels remain lazy, so reading
the table does not enumerate IDs by scanning a label image.

(persistence-ownership-and-numerical-limits)=
## Saving a table

```{important}
Use SpatialData Zarr to retain a table, its target elements and their
transformations together. An H5AD file stores the table, annotations and
embeddings. Any retained region names still refer to the source targets.
```

Deserialization can return a SciPy sparse matrix instead of the sparse array
returned by the reader. Reading back categorical text can also change its
missing-value sentinel while preserving category membership and order.

For examples of saving an independent H5AD, importing an older image library
or exporting positions from linked shapes, see [Work with AnnData tables](legacy_anndata.md).
