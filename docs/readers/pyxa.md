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

Choose one method and a new output directory. Keep the input available
until writing finishes.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io.experimental import pyxa

cells = pyxa("region")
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
[Reopen the store](../user-guide/spatialdata/saving.md) or check the
{option}`command options <python -m spatialdata_io pyxa --input>`.

### Inspect the result in Python

Continue with `cells` from the Python tab.

```python
table = cells.tables["table"]
print(table.shape)
```

For `xsmall`, expect 187 cells and 241 features. For an image alone, select
`elements=("mosaic_image",)` and supply only the mosaic.

## Output

| Selector | Exact elements | Meaning |
| --- | --- | --- |
| `cells` (default) | `tables["table"]` and `points["cell_centroids"]` | Sparse RNA expression linked to one XYZ point per cell in global µm. |
| `transcripts` | `points["transcripts"]` | Lazy XYZ molecule records in global µm. |
| `cell_boundaries` | `shapes["cell_boundaries"]` | One native XY outline per source row with signed `ZIndex`. A cell ID may repeat. |
| `cell_footprints` | `shapes["cell_footprints"]` | Native XY union per represented cell, indexed by `cell_id` in first appearance order. |
| `mosaic_image` | `images["mosaic_image"]` | Lazy unsigned integer image in CZYX order with source channel names and order. |
| `cell_labels` | `labels["cell_labels"]` | Lazy uint32 ZYX volume sampled from the outlines. |

### Import metadata

`sdata.attrs["spatialdata_io"]` identifies the reader and package version.
`format_version` gives the revision suffix of the selected RNA or
segmentation files, including for labels alone. A mosaic-only read omits it.
The image's C axis preserves the OMERO channel labels in source order.

When an image or label grid lacks spatial units, the reader warns once and
lists the affected axes in
`sdata.attrs["spatialdata_io"]["dataset"]["assumed_micrometre_axes"]`.
For example, the `xsmall` mosaic gives `["z", "y", "x"]`. The reader omits
`dataset` when all spatial units are declared or no mosaic grid is used.
Check the [unit assumption](#coordinates-and-transformations) before using
overlays or sampling labels.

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
in centroid order. The `xsmall` panel includes `Abtb3`. For a different
panel, choose a name from `table.var_names`.

```python
import spatialdata as sd

by_centroid = sd.match_table_to_element(cells, "cell_centroids")
abtb3 = by_centroid[:, ["Abtb3"]].X  # sparse column in centroid order
```

For a 3D selection, query the centroid-linked data. The following box selects
44 cells in the manufacturer's `xsmall` crop. A cell is included
when its **centre** falls inside the box. The returned table keeps its complete
expression row.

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

To use a mosaic stored elsewhere, set `mosaic_source` for images or labels.
Relative paths start at the input directory. You can also pass `ag_output/`
directly and supply an absolute mosaic path. Discovery matches each table or
segmentation role followed by `_v`, ASCII digits and its file extension.
Backup filenames and versions of unselected products are ignored.
Competing filenames for a selected role and mixed selected versions raise
errors. The selected filenames establish the recorded export profile.

The reader accepts a common numeric suffix when the selected artifacts follow
the RNA layout described here. The published examples have suffix `v1`.
The count file defines the feature panel. The geometry uses native
segmentation pixels and integer Z slices.
These are conventions of the export. A column name or a GeoParquet null CRS
alone cannot identify a change in those meanings. The molecule file contains
observed genes, so it cannot identify panel genes with zero observations.
The RNA revision and the mosaic's OME-NGFF version are independent.
[Stellaromics workshop example](https://github.com/stellaromics/pyxa_scverse_demo/blob/9187dd9ba2af2a1b9766f2d892ce5cb9987d5d98/build_colon_a2.py) · [Dataset path options](../user-guide/spatialdata/paths.md)

Image-only discovery checks both mosaic locations. A mixed request uses the
location associated with the selected RNA layout. Competing stores require
an explicit override. With the default `path_policy="strict"`, metadata and
chunks in an unpacked mosaic must resolve inside that store, even when
its directory is selected with a relative override.
Use `"relaxed"` for staged symlinks to external files.

## Selecting elements

With `elements="all"`, discover compatible RNA exports, segmentation planes and
footprints, and the mosaic. Labels require both segmentation and a mosaic grid. An
image can stand alone. Use `analysis=True` separately to include Studio
annotations.

Omit `elements` for the cell pair alone. An explicit sequence replaces the
default. Select each product once. A missing selected artifact fails the read.
To save expression with a registered image and labels, include the
segmentation Parquet file and mosaic alongside both cell CSVs. This
conversion samples the finest stored grid. It excludes invalid cells from
the labels and keeps their expression. For a full region, check the
[memory requirements](#performance-and-memory) before choosing a grid.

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

- **Cells** require the full count matrix and primary metadata, including
  FOV, ROI, volume and paired XYZ coordinates. `analysis=True` also requires
  `pyxa_studio` and is valid only with `cells`.
- **Transcripts** require `cell_assigned_gene`, the complete count header and
  matching IDs in counts and cell metadata. Without cells the reader scans
  both ID columns and checks row widths, skipping expression values.
- **Segmentation** requires metadata IDs, paired XYZ in pixels and µm,
  and `cell_id`, signed int64 `ZIndex` and binary WKB `geometry` in the
  Parquet file. Only plane shapes also require boolean `Border`, `FOV`
  and `ROI`. Labels additionally require the mosaic grid.
- **Rasters** default independently to the finest stored level (0).
  `image_level` requires `mosaic_image` and `label_level` requires
  `cell_labels`, even for zero. Explicit chunks, a mosaic override and
  nondefault scale factors require a raster. A nondefault geometry
  policy requires a segmentation product.

## Coordinates and transformations

The segmentation and mosaic have separate pixel grids. The reader verifies
segmentation spacing against centroids reported in both pixels and micrometres.
When both XY scales can be established, the shapes have a transform to
`global`. Otherwise they retain the `segmentation_pixels` frame. When Z spacing
can be established, `Z_um` gives each plane centre as
`(ZIndex + 0.5) * spacing_z`. A constant coordinate cannot establish spacing
on that axis, and contradictory coordinates raise an error.

For `xsmall`, select all outlines on the first represented segmentation
plane and transform their native XY vertices to micrometres. This example
requires calibrated XY and a mosaic with a stored level 1.

```python
import spatialdata as sd

from spatialdata_io.experimental import pyxa

region = pyxa("region", elements=("cell_boundaries", "mosaic_image"), image_level=1)
planes = region.shapes["cell_boundaries"]
first_slice = planes.loc[planes["ZIndex"] == planes["ZIndex"].min()]
outlines_um = sd.transform(first_slice, to_coordinate_system="global")
```

Slice outlines retain holes, disconnected parts, `Border`, `FOV` and `ROI`
in source order. Their zero-based source row index keeps gaps after drops.
Footprints of distinct cells can overlap. Segmentation requires planar WKB
with an explicit null CRS in a [GeoParquet 1.x](https://geoparquet.org/releases/v1.1.0/#version-compatibility)
file.

The mosaic is an OME-NGFF 0.5 Zarr v3 group, unpacked or in a ZIP with
unique, stored and unencrypted group and selected array headers. The ZIP
can have a single `.ome.zarr/` wrapper. Image reads also require stored,
unencrypted pixel members for the selected image array. The TCZYX array
has one time point. Each channel needs a distinct, nonempty OMERO name.
The published mosaics have one `DAPI` channel. Labels require only the
registered grid and accept any valid source dtype without reading mosaic
pixels or channel names.

Each selected level has its own origin and voxel spacing. At array index
`i`, the voxel centre is `origin + i * spacing` in global micrometres.
Some Pyxa mosaics omit the spatial unit names but supply scale and
translation. The [Stellaromics crop script](https://huggingface.co/datasets/Stellaromics/demo/blob/4f1fae7db120a0f8f98fa4173832740e3213e148/scripts/make_xsmall.py#L88-L104)
uses these values directly with bounds in micrometres. The reader converts
both scale and translation on axes with declared units and assumes
micrometres on the [remaining axes](#import-metadata). Segmentation pixels
have their own spacing. The image can exclude parts of retained cells.

At intrinsic SpatialData coordinate `u` the transform to global µm is
`origin + (u - 0.5) * spacing` on each axis.

## Format-specific behavior

### Transcript records

Use `elements=("transcripts",)` to read `points["transcripts"]`. Each point
preserves one exported transcript record, with XYZ in global micrometres,
its `Gene`, the original `cell_id`, native pixel coordinates, ROI and FOV.
The boolean `assigned` distinguishes vendor-assigned records from those
with an ID ending in `_-1`. Dask reserves the feature name
`__UNKNOWN_CATEGORIES__` for transcript reads.

```{warning}
Two cells can overlap even on the same segmentation plane. The export can
then contain the same gene at identical XYZ coordinates with two different
cell IDs. Both records contribute to their respective cells. Deduplicating
by gene and position would change the counts. Use the exported assignments to
reproduce the cell-by-gene counts.
```

Transcript records load on demand in file order. Keep the CSV available until
computation or writing finishes. [Stellaromics example data](https://huggingface.co/datasets/Stellaromics/demo)

### Invalid outlines

The default `invalid_geometries="keep"` preserves source polygons. Use
`"raise"` to report invalid input or `"drop"` to exclude every plane and the
footprint of an affected cell. Selected cells remain in the expression table. If a
footprint cannot be formed, select `"cell_boundaries"` to inspect the original geometry.

### Derived 3D labels

Select `cell_labels` and optionally set `label_level` to sample the source outlines on one native mosaic grid.
The reader needs the segmentation Parquet, mosaic metadata and verified
segmentation spacing on all three axes. You can request labels alone, overlay
them on the same mosaic level or choose a different level for the image.
Each volume carries its own transform to global micrometres.

Three adjacent finest-level voxels in the manufacturer's `xsmall` crop
illustrate how to look up a cell. In order of increasing X, their labels
identify `Region_3666`, `Region_3666` and `Region_3641`. Two outlines cover
the middle centre, where `Region_3666` has the higher label ID. These voxel
indices refer to the [base array](../user-guide/spatialdata/rasters.md#select-the-base-array).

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

`cell_labels` holds uint32 values in `z, y, x` order. Each voxel centre
samples the source plane whose native Z interval is `[k, k+1)`. The reader
tests coverage against the original XY coordinates of every polygon component.
The polygon interior, outer boundary and hole boundaries count as covered.
Hole interiors are empty. When multiple cells cover a centre, the highest
numeric `label_id` wins regardless of whether the centre falls on a boundary
or in an interior. Zero means no eligible cell covers the centre.

For per-cell occupancy that includes centres shared with neighbouring cells,
select `cell_boundaries` and sample each cell's native outlines. Use the
exported transcript assignments for per-cell RNA counts.

Positive label IDs are the one-based ranks of the original cell IDs in
lexicographic order. The mapping is stable across levels. Cropping, coarse
sampling, overlap and exclusion of invalid outlines can leave a cell without
voxels. A standalone label raster contains no string ID lookup. Select `cells`
as well to retain every centroid, expression row and `obs["label_id"]`.
Label sampling requires valid source outlines. With `invalid_geometries="drop"`,
an invalid outline on any plane excludes the whole cell from segmentation,
even when the invalid plane lies outside the selected grid.

### CSV input details

Headers must be unique. When both are needed, count and metadata files must each contain one row per
cell and the same set of cell IDs. In the counts file, each column besides
`cell_id` is a feature. Empty names, NUL characters and known annotation headers
(including `label_id`) are rejected. Unfamiliar headers are treated as
features. Counts are nonnegative integers stored exactly in
float32 up to 2²⁴ and float64 up to 2⁵³. Each count record must fit in 1 MiB.
Named annotation fields may be reordered. Required values must be present,
coordinates finite and volumes nonnegative. Text IDs preserve leading zeros
and literal strings such as `NA`.

Numeric fields allow surrounding spaces and tabs. Integer fields accept hexadecimal and reject `2.0`, `+1` and digit
separators. Hexadecimal values in the signed transcript field `Z_pixels`
follow int64 wrap semantics. Transcript row and assignment errors appear
when you read or write the affected rows.

## Performance and memory

Metadata, selected expression and shapes load into memory. Keep the mosaic
and transcript CSV available for lazy reads until computation or writing
finishes. Once you reopen the written store, its data are independent of
the source export.

Labels require memory for the polygons even before reading any voxels.
A coarser native `label_level` can reduce memory use but may miss cells.
Image and label chunks share spatial sizes. Explicit scale factors
reduce Z, Y and X at each step and must leave at least one voxel on
each axis. Use `scale_factors=()` for a single scale. For a pyramid, use
the [base array](../user-guide/spatialdata/rasters.md#select-the-base-array) at `scale0`
for measurements on the selected native grid.

```{warning}
Shapes are eager and a full region can have millions of slices. Request only
footprints if that is the representation you need. For large footprint reads,
allow space in the system temporary directory or set `TMPDIR` to a filesystem
with sufficient free space.
```

## CLI examples

As an alternative to the Python conversion, write the same linked cells,
image and labels to a new store.

```bash
python -m spatialdata_io pyxa -i region -o cli-region.zarr \
    --elements cells --elements mosaic_image --elements cell_labels \
    --invalid-geometries drop --image-level 0 --label-level 0
```

Use `--scale-factors none` for native-only overlays, equivalent to
`scale_factors=()` in Python.

### Open the Stellaromics workshop export

Download the `colon/` files listed in the [workshop build script](https://github.com/stellaromics/pyxa_scverse_demo/blob/9187dd9ba2af2a1b9766f2d892ce5cb9987d5d98/build_colon_a2.py#L49-L76).
Pass the `colon/` directory within the snapshot as `region_path`. Hugging Face
cache snapshots can link to files outside the snapshot. `path_policy="relaxed"`
allows those links. An export downloaded directly into a local directory can
use the default path policy. The workshop colon segmentation contains
invalid outlines. Use `invalid_geometries="drop"` when requesting labels.
To reproduce the following example on the command line, point `--input` at
`colon/`, choose a fresh output and add `--analysis` to include the Studio
report. For linked snapshots also add `--path-policy relaxed`.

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
cells_in_window = table.obs.set_index("label_id").loc[ids, ["cell_id", "Cluster"]]
```

Choose a window that intersects the tissue to see cells. The window lookup
uses the original table so it can also identify cells that Studio filtered out.
The saved expression table remains linked to the XYZ centroids.

## References

- [Stellaromics example regions and export files](https://huggingface.co/datasets/Stellaromics/demo)
- [Stellaromics workshop script](https://github.com/stellaromics/pyxa_scverse_demo/blob/9187dd9ba2af2a1b9766f2d892ce5cb9987d5d98/build_colon_a2.py)
- [GeoParquet 1.1 specification](https://geoparquet.org/releases/v1.1.0/)
