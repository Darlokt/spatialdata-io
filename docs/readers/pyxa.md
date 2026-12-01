# Stellaromics Pyxa RNA

{func}`spatialdata_io.experimental.pyxa` reads one 3D RNA region from a Stellaromics
versioned Pyxa RNA export. By default it returns the cell-by-gene counts and one XYZ centroid
per cell, linked by the original `cell_id`. Use these two elements to look up
expression or select cells by location. You can also read individual molecules,
Pyxa Studio annotations, segmentation polygons, volumetric cell labels and the registered mosaic image.
[Stellaromics example regions](https://huggingface.co/datasets/Stellaromics/demo)

```python
from spatialdata_io.experimental import pyxa

cells = pyxa("region")
table = cells.tables["table"]
```

## Input layouts

Pass the directory for one region. In a flat export the two required CSV files
sit beside any optional files.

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

To use a mosaic stored elsewhere, set `mosaic_path` when selecting an image or label level.
Relative paths start at the input directory. You can also pass `ag_output/`
directly and supply an absolute mosaic path. Discovery matches each table or
segmentation role followed by `_v`, ASCII digits and its file extension.
Backup filenames and versions of unselected optional products are ignored.
Competing filenames for a selected role and mixed selected versions raise
errors. The selected filenames establish the recorded export profile.

The reader accepts a common numeric suffix when the selected artifacts follow
the RNA layout described here. The published examples have suffix `v1`.
The dedicated count file defines every column other than `cell_id` as a
feature. The geometry uses native segmentation pixels and integer Z slices.
These are conventions of the export. A column name or a GeoParquet null CRS
alone cannot identify a change in those meanings. The molecule file contains
observed genes, so it cannot identify panel genes with zero observations.
The RNA revision and the mosaic's OME-NGFF version are independent.
[Stellaromics workshop example](https://github.com/stellaromics/pyxa_scverse_demo/blob/9187dd9ba2af2a1b9766f2d892ce5cb9987d5d98/build_colon_a2.py) · [Dataset path options](../user/paths.md)

## Cell expression and molecules

`tables["table"].X` is a sparse CSR array with cells in count-file order and
features in header order. It retains zero-count cells and blank probes.
`points["cell_centroids"]` contains the XYZ centroids in global micrometres, in
metadata-file order. Use the cell IDs to align the two. Adding molecules,
shapes, voxel labels or an image to the import preserves the expression table's link to centroids.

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

The table also stores XY centroids in `obsm["spatial"]`, depth in
`obs["Z_um"]`, and the vendor's pixel coordinates, cell volume, ROI and FOV in
`obs`. With `include_studio=True`, `obs["Cluster"]` contains the original
cluster names and `obsm["X_umap"]` the three embedding coordinates. Cells
filtered out by Studio retain their expression, with a missing cluster and
three NaNs in the embedding.

Use `include_transcripts=True` to read `points["transcripts"]`. Each point
preserves one exported transcript record, with XYZ in global micrometres,
its `Gene`, the original `cell_id`, native pixel coordinates, ROI and FOV.
The boolean `assigned` distinguishes vendor-assigned records from those
with an ID ending in `_-1`. Use the exported assignments to reproduce the cell-by-gene counts.
Two cells can overlap even on the same segmentation plane. The export can
then contain the same gene at identical XYZ coordinates with two different
cell IDs. Both records contribute to their respective cells. Deduplicating
by gene and position would change the counts. Transcript records load on
demand in file order. Keep the CSV available until computation or writing
finishes. [Stellaromics example data](https://huggingface.co/datasets/Stellaromics/demo)

## Segmentation and the mosaic image

Choose a representation according to the spatial question.

| To work with | Select | Result |
| --- | --- | --- |
| The cell outline at one source depth | `boundaries="planes"` | `shapes["cell_boundaries_z"]` contains one XY polygon or multipolygon per cell and signed `ZIndex`, in source order. It preserves holes, disconnected parts, `Border`, `FOV` and `ROI`. |
| The area a cell covers when projected through depth | `boundaries="footprints"` | `shapes["cell_footprints"]` contains the XY union of each represented cell's planes, indexed by `cell_id`. Footprints of distinct cells can overlap. |
| Both polygon representations | `boundaries="both"` | Both shape elements alongside the same centroid-linked expression table. |
| The registered mosaic volume | `image_level=0` for the finest level, or a coarser stored level | `images["mosaic_image"]` is a lazy unsigned integer array with axes `c, z, y, x`. It preserves the stored dtype, OMERO channel names and channel order. The published examples have one `DAPI` channel. |
| A cell mask for voxel picking or intensity measurements | `label_level=0` for the finest grid, or a coarser stored level | `labels["cell_labels"]` and `labels["cell_label_ambiguity"]` are lazy 3D arrays. |

For example, select all outlines on the first represented segmentation plane
and transform their native XY vertices to micrometres for an overlay.

```python
region = pyxa("region", boundaries="planes", image_level=1)
planes = region.shapes["cell_boundaries_z"]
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
stored, unencrypted array members. Each image level has its own origin and
voxel spacing. At array index `i` the voxel centre is `origin + i * spacing`
in global micrometres. The public crops use micrometres even where the axis
unit is implicit, and their images can exclude parts of retained cells. Keep
the source mosaic available for lazy pixel reads. The image has one time
point and requires a distinct, nonempty OMERO name for each channel.
Label sampling uses the registered mosaic grid and accepts any valid source
dtype. The label path needs neither mosaic pixels nor channel names.
[Stellaromics crop coordinates](https://huggingface.co/datasets/Stellaromics/demo/blob/4f1fae7db120a0f8f98fa4173832740e3213e148/scripts/make_xsmall.py)

Pass `scale_factors=(2, 2)` to generate two coarser scales from each requested
raster. Each element becomes a multiscale tree with its selected native level
at `scale0`, retaining its original coordinates and chunks. SpatialData's
models apply each factor to Z, Y and X, averaging intensities and sampling the
labels and ambiguity mask with nearest-neighbour interpolation. Nonempty factors
require an image or label level and must leave at least one voxel on every
spatial axis. Generated scales are lazy. With the default empty factors each
selected raster is a single-scale array.

Shapes are eager and a full region can have millions of slices. Request only
footprints if that is the representation you need. For large footprint reads,
allow space in the system temporary directory or set `TMPDIR` to a filesystem
with sufficient free space. The default `invalid_geometries="keep"` preserves
source polygons. Use `"raise"` to report invalid input or `"drop"` to exclude
every plane and the footprint of an affected cell. The cell remains in the
expression table. If a footprint cannot be formed, request `"planes"` to
inspect the original geometry.

## Derived 3D labels

Use `label_level` to sample the source outlines on one native mosaic grid.
The reader needs the segmentation Parquet, mosaic metadata and verified
segmentation spacing on all three axes. You can request labels alone, overlay
them on the same mosaic level or choose a different level for the image.
Each volume carries its own transform to global micrometres.

Three adjacent finest-level voxels in the manufacturer's `xsmall` crop
illustrate how to look up a cell. In order of increasing X, the first belongs
to `Region_3666`, the middle has competing owners, and the last belongs to
`Region_3641`.

```python
import dask

region = pyxa("region", label_level=0, image_level=0)
labels = region.labels["cell_labels"]
ambiguity = region.labels["cell_label_ambiguity"]
cells_by_label = region.tables["table"].obs.set_index("label_id")
window = {"z": 12, "y": 35, "x": slice(26, 29)}
values, contested = dask.compute(labels.isel(window).data, ambiguity.isel(window).data)
cell_ids = cells_by_label.loc[values[values > 0], "cell_id"]
```

`cell_labels` holds uint32 values in `z, y, x` order. Each voxel centre
samples the source plane whose native Z interval is `[k, k+1)`. A single
polygon interior owns the voxel, even if another polygon's edge touches the
centre. If only polygon edges touch the centre, a single touching cell owns
it. When multiple cells qualify at the same priority, the label is zero and
the boolean ambiguity mask is true. At background voxels both are zero. Such
conflicts occur even on the finest grid. Use the ambiguity mask to identify
contested voxels when measuring DAPI. Use the exported transcript assignments
for per-cell RNA counts.

Positive label IDs are the one-based ranks of the original cell IDs in
lexicographic order. The mapping is stable across levels. Cropping, coarse
sampling and exclusion of invalid outlines can leave a cell without voxels.
Every source cell keeps its expression and its `obs["label_id"]` in the
centroid-linked table. To rasterize an export containing invalid polygons,
pass `invalid_geometries="drop"` to exclude all planes of the affected cells.

The first label request for a grid scans the source geometry and builds a
spatial index in the user cache. On the published 492,155-cell colon region
the finest-level index occupies 15.3 GB. To choose a cache volume, set
`XDG_CACHE_HOME` to an absolute path. Subsequent reads reuse the index.

Reading a viewport samples only the chunks it touches (up to 8 × 256 × 256
voxels each). Keep the cache available to every Dask worker at the same path
while using these lazy labels. Reading both arrays together with `dask.compute`
shares the polygon work for each chunk. To make a self-contained store, call
`region.write("region.zarr")`. SpatialData writes the elements separately and
can sample their chunks more than once. Once the store is written and all
lazy reads have finished, you can remove the `spatialdata-io/pyxa-labels`
directory from your user cache. The stored labels open independently.

## CSV input details

Headers must be unique. Count and metadata files must each contain one row per
cell and the same set of cell IDs. In the counts file, each column besides
`cell_id` is a feature. Counts are nonnegative integers stored exactly in
float32 up to 2²⁴ and float64 up to 2⁵³. Each count record must fit in 1 MiB.
Named annotation fields may be reordered. Required values must be present,
coordinates finite and volumes nonnegative. Text IDs preserve leading zeros
and literal strings such as `NA`.

Numeric fields follow Arrow's CSV grammar. Surrounding spaces and tabs are
accepted. Integer fields accept hexadecimal and reject `2.0`, `+1` and digit
separators. Hexadecimal values in the signed transcript field `Z_pixels`
follow int64 wrap semantics. Transcript row and assignment errors appear
when the affected partition is read.

## Command line

```bash
python -m spatialdata_io pyxa --input region --output region.zarr \
    --include-transcripts --boundaries planes --image-level 1 --label-level 1 \
    --scale-factors 2
```
