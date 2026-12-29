# Pyxa {bdg}`Experimental`

The {func}`spatialdata_io.experimental.pyxa` reader opens one Stellaromics Pyxa
region. Use [centroids](#anndata-tables) to query expression
in 3D, [outlines](#coordinates-and-transformations) to inspect cell geometry
and [labels](#derived-3d-labels) to look up the cell at a voxel.

## Input

Pass a region directory. The default read requires only matching
`cell_by_gene_v<N>.csv` and `cell_metadata_v<N>.csv` files.
The examples below use the manufacturer's
[`xsmall` crop](https://huggingface.co/datasets/Stellaromics/demo/tree/4f1fae7db120a0f8f98fa4173832740e3213e148/xsmall),
with the files under `region/`. For a larger region with Studio annotations,
see the [workshop example](#open-the-stellaromics-workshop-export).

## Quick conversion

Choose one method and a new output directory.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import experimental

cells = experimental.pyxa("region")
cells.write("sample.zarr")
```
:::
:::{tab-item} Command line
:sync: cli

```bash
python -m spatialdata_io pyxa -i region -o sample.zarr
```
:::
::::

This links `table` to the XYZ points in `cell_centroids`.
See the {option}`command options <python -m spatialdata_io pyxa --input>`.

### Inspect the result in Python

After a CLI conversion, [reopen the store](../user-guide/spatialdata/saving.md#reopen-the-store) as `cells`.

```python
table = cells.tables["table"]
print(table.shape)
```

For `xsmall`, expect 187 cells and 241 features. For an image alone, select
`elements=("mosaic_image",)` and supply only the mosaic.

## Selecting elements

| Selector | Exact elements | Meaning |
| --- | --- | --- |
| `cells` (default) | `tables["table"]` and `points["cell_centroids"]` | Sparse RNA expression linked to one XYZ point per cell in global µm. |
| `transcripts` | `points["transcripts"]` | Lazy XYZ molecule records in global µm. |
| `cell_boundaries` | `shapes["cell_boundaries"]` | One native XY outline per source row with signed `ZIndex`. A cell ID may repeat. |
| `cell_footprints` | `shapes["cell_footprints"]` | Native XY union per represented cell, indexed by `cell_id` in first appearance order. |
| `mosaic_image` | `images["mosaic_image"]` | Lazy unsigned integer image in CZYX order with source channel names and order. |
| `cell_labels` | `labels["cell_labels"]` | Lazy uint32 ZYX volume sampled from the outlines. |

[Explicit selections](../user-guide/spatialdata/selection.md) replace the default.
Set `analysis=True` with `cells` to add Studio clusters and UMAP coordinates.

```{warning}
With segmentation and a mosaic, `elements="all"` also builds labels.
One invalid outline can stop the read, even outside the image. Select
`cell_boundaries` alone to inspect outlines or use `invalid_geometries="drop"`
to omit affected cells from segmentation while keeping their counts and centroids.
Label creation holds polygons in memory even before any voxels load.
```

To save cells, the image and labels together, supply both cell CSVs,
segmentation Parquet and the mosaic. This example samples the finest stored
grid. For large volumes, consider a coarser native `label_level`, which can
miss small cells. Choose `image_level` independently.

```python
from spatialdata_io.experimental import pyxa

region = pyxa(
    "region",
    elements=("cells", "mosaic_image", "cell_labels"),
    invalid_geometries="drop",
    image_level=0,
    label_level=0,
)
region.write("python-region.zarr")
```

## Output

### AnnData tables

`tables["table"].X` is a sparse CSR array with cells in count-file order and
features in header order. It retains zero-count cells and blank probes.
`points["cell_centroids"]` contains the XYZ centroids in `global` micrometres, in
metadata-file order. The table keeps this target when you add other elements.

| AnnData field | Contents |
| --- | --- |
| `obs_names`, `obs["cell_id"]` | Original cell IDs. Use them to align the table with the centroid index. |
| `obs["region"]` | The table's linkage target, `cell_centroids`. |
| `var_names` | Gene and probe names from the count-file header. |
| `obsm["spatial"]`, `obs["Z_um"]` | XY centroids and depth in `global` micrometres. |
| `obs["X_pixels"]`, `obs["Y_pixels"]`, `obs["Z_pixels"]`, `obs["Volume_um3"]`, `obs["ROI"]`, `obs["FOV"]` | Native pixel coordinates, vendor cell volume in µm³, ROI and field of view. |
| `obs["Cluster"]`, `obsm["X_umap"]` | With `analysis=True`, original cluster names and three UMAP coordinates. Cells filtered by Studio retain their expression and have a missing cluster and three NaNs in the embedding. |
| `obs["label_id"]` | Stable positive label ID for each cell when both `cells` and `cell_labels` are selected, including cells with zero sampled voxels. |

Cell order can differ between files. Match by ID before using expression
in centroid order. For other panels replace `Abtb3` with a name from `table.var_names`.

```python
import spatialdata as sd

by_centroid = sd.match_table_to_element(cells, "cell_centroids")
abtb3 = by_centroid[:, ["Abtb3"]].X  # sparse column in centroid order
```

This 3D box selects 44 cells in `xsmall`. The query tests **centroid**
membership and retains each selected cell’s full expression row.

```python
import numpy as np

crop = cells.query.bounding_box(
    axes=("x", "y", "z"),
    min_coordinate=np.array([900.0, -5140.0, 20.0]),
    max_coordinate=np.array([1000.0, -5040.0, 50.0]),
    target_coordinate_system="global",
)
print(crop.tables["table"].n_obs)
```

## Supported layouts

In a flat export, selected files sit beside each other.

```text
region/
├── cell_by_gene_v1.csv
├── cell_metadata_v1.csv
├── cell_assigned_gene_v1.csv             # optional molecules
├── pyxa_studio_v1.csv                    # optional clusters and embedding
├── segmentation_geometries_v1.parquet    # optional segmentation
└── mosaic_3d.ome.zarr.zip                # optional image, also accepted unpacked
```

In an instrument export the same files are arranged under two directories.

```text
region/
├── ag_output/
│   ├── cell_by_gene_v1.csv
│   ├── cell_metadata_v1.csv
│   ├── cell_assigned_gene_v1.csv          # optional
│   ├── pyxa_studio_v1.csv                 # optional
│   └── segmentation_geometries_v1.parquet # optional
└── Region/mosaic/mosaic_3d.ome.zarr/      # optional, also accepted zipped
```

Choose one layout and revision for selected RNA and segmentation files.
The [Stellaromics demo](https://huggingface.co/datasets/Stellaromics/demo)
shows flat `v1` exports. Synthetic fixtures also exercise the instrument
layout and other numeric suffixes. The suffix identifies a set of files.
The reader checks the selected fields and relationships for every suffix
and rejects competing revisions. The mosaic has its own OME-NGFF version.

- Cells require the count matrix and metadata with FOV, ROI, volume and
  XYZ in pixels and µm. Studio annotations also require `pyxa_studio`.
- Transcripts need `cell_assigned_gene`, the count header and matching IDs
  in both cell files. Without `cells`, expression values are skipped.
- Segmentation needs metadata IDs and paired coordinates, plus `cell_id`,
  signed int64 `ZIndex` and binary WKB `geometry` in Parquet. Plane outlines
  also require boolean `Border` and text `FOV` and `ROI`.

Set `mosaic_source` to choose among stores or use a different mosaic. Relative paths
start at the input directory. You can pass `ag_output/` directly with an
absolute mosaic path. Image-only discovery checks both locations. Other reads
use the RNA layout. [Strict paths](../user-guide/spatialdata/paths.md) keep
metadata and chunks inside an unpacked store.

## Coordinates and transformations

The segmentation and mosaic use separate grids. Paired centroid coordinates
establish segmentation spacing. With calibrated XY, shapes map to `global`
in µm. Otherwise they stay in `segmentation_pixels`. When calibrated,
`Z_um = (ZIndex + 0.5) * spacing_z` gives plane centres. The reader checks that every centroid
on an axis agrees with one positive scale through the origin. A constant
coordinate cannot establish spacing on that axis. Contradictions fail.
The through-origin calibration and half-open plane intervals are reader
policies for interpreting the paired coordinates and signed plane indices.

For calibrated XY, transform the first represented plane to µm.

```python
import spatialdata as sd

from spatialdata_io.experimental import pyxa

region = pyxa("region", elements=("cell_boundaries",))
planes = region.shapes["cell_boundaries"]
first_slice = planes.loc[planes["ZIndex"] == planes["ZIndex"].min()]
outlines_um = sd.transform(first_slice, to_coordinate_system="global")
```

Outlines keep holes, disconnected parts and source row numbers, including
gaps after drops. Footprints of distinct cells may overlap.

Each mosaic level has its own origin and spacing. Voxel index `i` maps to
`origin + i * spacing` in global µm. For intrinsic SpatialData coordinate
`u`, use `origin + (u - 0.5) * spacing`. The mosaic can exclude parts of cells.

### Import metadata

Check `region.attrs["spatialdata_io"]` on a read that includes the mosaic grid.
For missing unit names the reader warns and assumes µm following the
[Stellaromics crop script](https://huggingface.co/datasets/Stellaromics/demo/blob/4f1fae7db120a0f8f98fa4173832740e3213e148/scripts/make_xsmall.py#L88-L104).
Only then does `dataset.assumed_micrometre_axes` appear (`["z", "y", "x"]`
for `xsmall`). `format_version` records the selected RNA or segmentation
suffix and is absent for mosaic-only reads.

## Transcript assignments and segmentation

### Transcript records

Each event retains XYZ in µm, `Gene`, `cell_id`, native pixel coordinates,
ROI and FOV in file order. `assigned` is false for IDs ending in `_-1`.
The count header supplies the full gene panel, including unobserved genes.

```{warning}
Two cells can overlap even on the same segmentation plane. The export can
then contain the same gene at identical XYZ coordinates with two different
cell IDs. Both records contribute to their respective cells. Deduplicating
by gene and position would change the counts. Use the exported assignments to
reproduce the cell-by-gene counts.
```

### Invalid outlines

`invalid_geometries="keep"` preserves source outlines. Use `"raise"` to report
invalid geometry or `"drop"` to exclude every plane of the affected cell.
Footprints need a usable polygonal union. Labels require valid retained outlines.

### Derived 3D labels

`cell_labels` requires verified segmentation spacing on all three axes and
a mosaic grid. Labels alone need no image pixels. IDs are one-based ranks of
original cell IDs in lexicographic order, stable across levels. Select `cells`
as well for the lookup in `obs["label_id"]`. The table stays linked to centroids.

In `xsmall`, this finest-grid lookup returns `Region_3666`, `Region_3666` and
`Region_3641`. Two outlines cover the middle centre and `Region_3666` has
the higher label ID.

```python
from spatialdata_io.experimental import pyxa

region = pyxa("region", elements=("cells", "cell_labels"), scale_factors=())
labels = region.labels["cell_labels"]

cells_by_label = region.tables["table"].obs.set_index("label_id")
window = {"z": 12, "y": 35, "x": slice(26, 29)}
values = labels.isel(window).to_numpy()
cell_ids = cells_by_label.loc[values[values > 0], "cell_id"]
print(cell_ids.tolist())
```

Each centre samples the plane with native Z interval `[k, k+1)`. Interiors
and boundaries, including hole boundaries, count as covered. Hole interiors
are empty. **The highest label ID wins overlaps.** Zero means no coverage.
Cropping, coarse sampling, overlap and excluded geometry can leave cells
without voxels. For shared occupancy use each cell’s original outlines.

### CSV input details

:::{dropdown} Check CSV fields and numeric values

Headers must be unique. When both are needed, count and metadata files must each contain one row per
cell and the same set of cell IDs. In the counts file, each column besides
`cell_id` is a feature. Blank names, NUL characters, fields from the
metadata, Studio, transcript and segmentation schemas, and the derived
names `assigned`, `region` and `label_id` are rejected as features.
The count header is the only panel declaration. An unfamiliar numeric
annotation can therefore look like a gene. Check `table.var_names` against
your panel when the exporter changes.
Each count record must fit in 1 MiB. See [raw-count precision](../user-guide/spatialdata/tables.md#raw-count-precision).
Named annotation fields may be reordered. Required values must be present,
coordinates finite and volumes nonnegative. Text IDs preserve leading zeros
and literal strings such as `NA`.

Numeric fields allow surrounding spaces and tabs. Integer fields accept hexadecimal and reject `2.0`, `+1` and digit
separators. Hexadecimal values in the signed transcript field `Z_pixels`
follow int64 wrap semantics. Transcript row and assignment errors appear
when you read or write the affected rows.
The transcript feature `__UNKNOWN_CATEGORIES__` is reserved.
:::

### Segmentation and mosaic files

:::{dropdown} Check segmentation and mosaic storage

Segmentation requires planar WKB and an explicit null CRS in
[GeoParquet 1.x](https://geoparquet.org/releases/v1.1.0/#version-compatibility).
The required `geometry_types` list can be empty (unknown) or contain
`Polygon`, `MultiPolygon` or both, without duplicates. Every decoded geometry
must be a 2D polygon of an allowed type. The reader uses the actual
outlines for bounds because a crop can retain the parent region’s bounding box.

The mosaic is an OME-NGFF 0.5 Zarr v3 group, unpacked or in a ZIP with
unique, stored and unencrypted group and selected array headers. The ZIP
can have a single `.ome.zarr/` wrapper. A root group and a wrapped group in
the same ZIP are ambiguous. Image reads also require stored,
unencrypted pixel members for the selected image array. The TCZYX array
has one time point. The reader requires an explicit inline scale followed
by an inline translation for each selected level. A transform cannot also
point to an external vector. Different selected levels must use distinct
array paths. Each image channel needs a distinct, nonblank OMERO name
without NUL characters. The published crops have one `DAPI` channel.
Labels require only the registered grid and accept any valid source dtype without reading mosaic
pixels or channel names.
:::

## Performance and memory

Metadata, selected counts and shapes load into memory. A region can contain
millions of slices. Request just footprints for a projection and allow space
in the temporary directory (`TMPDIR`). Keep mosaic pixels and transcript CSVs
available through computation or writing.

Images and labels share spatial [chunk sizes](../user-guide/spatialdata/rasters.md).
Explicit scale factors reduce Z, Y and X and must leave each axis nonempty.
For measurements use `scale_factors=()` or the [base array](../user-guide/spatialdata/rasters.md#select-the-base-array).

## Save cells and an overlay on the command line

Write the same cells, image and labels to a new store.

```bash
python -m spatialdata_io pyxa -i region -o cli-region.zarr \
    --elements cells --elements mosaic_image --elements cell_labels \
    --invalid-geometries drop --image-level 0 --label-level 0
```

Use `--scale-factors none` for native-only overlays, equivalent to
`scale_factors=()` in Python.

## Inspect Studio annotations

Use the full cell table for label lookups so you can also identify cells
that Studio filtered out.

### Open the Stellaromics workshop export

Download the `colon/` files listed in the [workshop build script](https://github.com/stellaromics/pyxa_scverse_demo/blob/9187dd9ba2af2a1b9766f2d892ce5cb9987d5d98/build_colon_a2.py#L49-L76).
Pass the `colon/` directory within the snapshot as `region_path`. For linked Hugging Face
cache snapshots use `path_policy="relaxed"`. Locally downloaded files can use strict paths.
This region has invalid outlines. To run the preceding CLI conversion on
`colon/`, keep `--invalid-geometries drop`, add `--analysis` for Studio and
use `--path-policy relaxed` for linked snapshots.

:::{dropdown} Find cells in a saved label volume, including cells filtered by Studio

```python
import numpy as np
import spatialdata as sd
from xarray import DataTree

from spatialdata_io.experimental import pyxa

region_path = "path/to/snapshot/colon"
region = pyxa(
    region_path,
    elements=("cells", "mosaic_image", "cell_labels"),
    analysis=True,
    invalid_geometries="drop",
    path_policy="relaxed",
)
region.write("colon.sdata.zarr")
reopened = sd.read_zarr("colon.sdata.zarr")

table = reopened.tables["table"]
studio_cells = table.obs["Cluster"].notna().to_numpy()
studio_expression = table[studio_cells].copy()

labels = reopened.labels["cell_labels"]
if isinstance(labels, DataTree):
    labels = labels["scale0"].to_dataset()["image"]

window = {"z": 0, "y": slice(0, 128), "x": slice(0, 128)}
values = labels.isel(window).to_numpy()
ids = np.unique(values[values > 0])
by_label = table.obs.set_index("label_id")
cells_in_window = by_label.loc[ids, ["cell_id", "Cluster"]]
print(cells_in_window.head())
```

Choose a window that intersects the tissue to see cells.
The saved expression table remains linked to the XYZ centroids.
:::

## References

- [Stellaromics example regions and export files](https://huggingface.co/datasets/Stellaromics/demo)
- [Stellaromics workshop script](https://github.com/stellaromics/pyxa_scverse_demo/blob/9187dd9ba2af2a1b9766f2d892ce5cb9987d5d98/build_colon_a2.py)
- [OME-NGFF 0.5 multiscales](https://ngff.openmicroscopy.org/0.5/#multiscale-md)
- [GeoParquet 1.1 specification](https://geoparquet.org/releases/v1.1.0/)
