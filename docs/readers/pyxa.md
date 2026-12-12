# Stellaromics Pyxa

{func}`spatialdata_io.experimental.pyxa` reads one Stellaromics region. Use the
cell centroids for expression queries, the native outlines for per-cell
geometry and the mosaic grid for registered 3D images and labels.

## Input

Pass a region directory. The default read requires only matching
`cell_by_gene_v<N>.csv` and `cell_metadata_v<N>.csv` files.
The published [Stellaromics examples](https://huggingface.co/datasets/Stellaromics/demo)
use `v1`. For an image alone, the mosaic is sufficient.

```python
from spatialdata_io.experimental import pyxa

cells = pyxa("region")
table = cells.tables["table"]
```

## Output

| Selector | Exact elements | Meaning |
| --- | --- | --- |
| `cells` (default) | `tables["table"]` and `points["cell_centroids"]` | Sparse RNA expression linked to one XYZ point per cell in global µm. |
| `transcripts` | `points["transcripts"]` | Lazy XYZ molecule records in global µm. |
| `cell_boundaries` | `shapes["cell_boundaries"]` | One native XY outline per source row with signed `ZIndex`. A cell ID may repeat. |
| `cell_footprints` | `shapes["cell_footprints"]` | Native XY union per represented cell, indexed by `cell_id` in first appearance order. |
| `mosaic_image` | `images["mosaic_image"]` | Lazy unsigned integer image in CZYX order with source channel names and order. |
| `cell_labels` | `labels["cell_labels"]` | Lazy uint32 ZYX volume sampled from the outlines. |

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
[Stellaromics workshop example](https://github.com/stellaromics/pyxa_scverse_demo/blob/9187dd9ba2af2a1b9766f2d892ce5cb9987d5d98/build_colon_a2.py) · [Dataset path options](../user/paths.md)

Image-only discovery checks both mosaic locations. A mixed request uses the
location associated with the selected RNA layout. Competing stores require
an explicit override. The default `path_policy="strict"` checks containment.
Use `"relaxed"` for staged symlinks to external files. Result attributes
record the reader and package version. Only RNA selections record an export
revision.

## Selecting elements

Omit `elements` for the cell pair alone. An explicit sequence replaces the
default. Select each product once. A missing selected artifact fails the read.
The following conversion includes Studio annotations and keeps expression
for cells whose segmentation is invalid.

```python
from spatialdata_io.experimental import pyxa

region = pyxa(
    "region",
    elements=("cells", "mosaic_image", "cell_labels"),
    analysis=True,
    invalid_geometries="drop",
    image_level=0,
    label_level=0,
)
region.write("region.zarr")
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

Slice outlines retain holes, disconnected parts, `Border`, `FOV` and `ROI`
in source order. The index is the zero-based source row number, including gaps after drops. Footprints of distinct cells can overlap. The published mosaic
examples have one `DAPI` channel.

For example, select all outlines on the first represented segmentation plane
and transform their native XY vertices to micrometres for an overlay.

```python
region = pyxa("region", elements=("cell_boundaries", "mosaic_image"), image_level=1)
planes = region.shapes["cell_boundaries"]
first_slice = planes.loc[planes["ZIndex"] == planes["ZIndex"].min()]
outlines_um = sd.transform(first_slice, to_coordinate_system="global")
```

Segmentation uses planar, explicitly CRS-free WKB from the GeoParquet 1.x family. Other encodings and geographic coordinates require a different interpretation. [GeoParquet compatibility](https://geoparquet.org/releases/v1.1.0/#version-compatibility)

The segmentation and mosaic have separate pixel grids. The reader verifies
segmentation spacing against centroids reported in both pixels and micrometres.
When both XY scales can be established, the shapes have a transform to
`global`. Otherwise they retain the `segmentation_pixels` frame. When Z spacing
can be established, `Z_um` gives each plane centre as
`(ZIndex + 0.5) * spacing_z`. A constant coordinate cannot establish spacing
on that axis, and contradictory coordinates raise an error.

The mosaic is an OME-NGFF 0.5 Zarr v3 group, unpacked or in a ZIP with
unique, stored and unencrypted group and selected array headers. The ZIP
can have a single `.ome.zarr/` wrapper. Image reads also require stored,
unencrypted pixel members for the selected image array. Each image level has its own origin and
voxel spacing. At array index `i` the voxel centre is `origin + i * spacing`
in global micrometres. The public crops use micrometres even where the axis
unit is implicit, and their images can exclude parts of retained cells. Keep
the source mosaic available for lazy pixel reads. The TCZYX array has one time point. The image requires a distinct, nonempty OMERO name for each channel.
Label sampling uses the registered mosaic grid and accepts any valid source
dtype. The label path needs neither mosaic pixels nor channel names.
[Stellaromics crop coordinates](https://huggingface.co/datasets/Stellaromics/demo/blob/4f1fae7db120a0f8f98fa4173832740e3213e148/scripts/make_xsmall.py)

At intrinsic SpatialData coordinate `u` the transform to global µm is
`origin + (u - 0.5) * spacing` on each axis.

## Format-specific behavior

### Transcript records

Use `elements=("transcripts",)` to read `points["transcripts"]`. Each point
preserves one exported transcript record, with XYZ in global micrometres,
its `Gene`, the original `cell_id`, native pixel coordinates, ROI and FOV.
The boolean `assigned` distinguishes vendor-assigned records from those
with an ID ending in `_-1`.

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
indices refer to the [base array](../user/rasters.md#select-the-base-array).

```python
region = pyxa("region", elements=("cells", "cell_labels", "mosaic_image"), scale_factors=())
labels = region.labels["cell_labels"]

cells_by_label = region.tables["table"].obs.set_index("label_id")
window = {"z": 12, "y": 35, "x": slice(26, 29)}
values = labels.isel(window).to_numpy()
cell_ids = cells_by_label.loc[values[values > 0], "cell_id"]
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
Typed uint64 buffers can occupy up to eight times the block size.
Named annotation fields may be reordered. Required values must be present,
coordinates finite and volumes nonnegative. Text IDs preserve leading zeros
and literal strings such as `NA`.

Numeric fields follow Arrow's CSV grammar. Surrounding spaces and tabs are
accepted. Integer fields accept hexadecimal and reject `2.0`, `+1` and digit
separators. Hexadecimal values in the signed transcript field `Z_pixels`
follow int64 wrap semantics. Transcript row and assignment errors appear
when the affected partition is read.

## Performance and memory

Metadata, selected expression and shapes are eager. Image pixels and
transcript partitions remain path-backed. Keep those inputs available until
computation or writing finishes. The reader opens inputs read-only.

Requesting labels scans the segmentation once. If you also
request shapes, they reuse the same decoded batches. The label graph keeps
original geometry for the selected grid in memory. Its memory use depends on
the number and size of candidate polygons. On the 492,155-cell colon export,
the serialized label graph occupied 6.35 GB at native level 0 and 148 MB at
level 6 with `invalid_geometries="drop"`. Sampling and writing also require
working memory.

Voxel sampling starts on compute or write. The reader samples the internal
8 × 256 × 256 voxel tiles needed for the requested output chunks on the
selected grid.
To make a self-contained store, call `region.write("region.zarr")`. The stored
labels reopen independently of the source export.

The default `scale_factors="auto"` uses the output chunks to size the pyramid.
Pass `scale_factors=(2, 2)` to generate two coarser scales from each requested
raster. Each element becomes a multiscale tree with its selected native level
at `scale0`, retaining its original coordinates. SpatialData's
models apply each factor to Z, Y and X, averaging intensities and sampling the
labels with nearest-neighbour interpolation. Nonempty factors
require a selected raster and must leave at least one voxel on every
spatial axis. Generated scales are lazy. With `scale_factors=()` each
selected raster is a single-scale array.

`chunks` sets output chunking for images and labels. Both use the same
spatial sizes. By default these are (8, 256, 256) in ZYX with one channel per image chunk. The mosaic is decoded in its native logical chunks.
[Raster options](../user/rasters.md)

```{warning}
Shapes are eager and a full region can have millions of slices. Request only
footprints if that is the representation you need. For large footprint reads,
allow space in the system temporary directory or set `TMPDIR` to a filesystem
with sufficient free space.
```

## CLI examples

Repeat `--elements` for the same selection as the Python conversion above.

```bash
python -m spatialdata_io pyxa -i region -o region.zarr \
    --elements cells --elements mosaic_image --elements cell_labels \
    --analysis --invalid-geometries drop --image-level 0 --label-level 0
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
For linked snapshots add `--path-policy relaxed` to the command above.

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
