# seqFISH

{func}`spatialdata_io.seqfish` reads independent regions of interest (ROIs) from a flat Spatial Genomics export.
You can read a single product, such as a mask or molecule positions, without constructing a table.

## Input

To read counts and cell centres for one ROI, pass the directory containing
`Roi1_CellxGene.csv` and `Roi1_CellCoordinates.csv`. Replace `Roi1` with the
exact filename prefix. Verify that centres are in µm and areas in µm².
Use `table_target=None` for a standalone table.

## Quick conversion

Choose one method and a new output directory. Keep the input available
until writing finishes.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import seqfish

sdata = seqfish("dataset", elements=("table",), rois=("Roi1",), table_target=None)
sdata.write("sample.zarr")
```
:::
:::{tab-item} Command line
:sync: cli

```bash
python -m spatialdata_io seqfish -i dataset -o sample.zarr \
    --elements table --rois Roi1 --table-target none
```
:::
::::

This writes the unlinked cell table `table_Roi1`.
[Reopen the store](../user-guide/spatialdata/saving.md) or check the
{option}`command options <python -m spatialdata_io seqfish --input>`.

### Inspect the result in Python

Continue with `sdata` from the Python tab.

```python
table = sdata.tables["table_Roi1"]
print(table.obs["instance_id"].head())
```

Use `instance_id` to identify cells within this ROI. Observation names are
row numbers. To link counts to shapes using just these two files, select
[cell circles](#selecting-elements).

```{warning}
Check units even when reading just the two cell files. Cell centres and
transcript XY must be in µm, and cell areas in µm². For example, ROI2 in
the [developing kidney dataset](https://zenodo.org/records/17479514) uses
9.71 cell-coordinate units per µm. A separation of 971 units represents
100 µm. Renaming files alone would make the reader interpret it as 971 µm.

Verify the units of areas and transcripts separately. Polygon vertices
must be **DAPI pixel indices**. Some GenePS exports use the same filenames
for polygons already in µm, which would apply the pixel scale twice.
```

The default `seqfish("dataset")` requires the two cell CSVs, DAPI image,
segmentation, transcript list and boundary polygons for every ROI.
It links each table to its segmentation mask.

## Output

Each key has the form `<element>_<discriminator>`, even when selecting a
single ROI. For `Roi1` the six available products are

| Key | SpatialData collection | Representation |
| --- | --- | --- |
| `table_Roi1` | `tables` | Cell-by-feature AnnData with raw counts and physical centroids |
| `dapi_image_Roi1` | `images` | Lazy CYX image in the source dtype, OME channel names or IDs |
| `cell_labels_Roi1` | `labels` | Lazy integer YX segmentation in the source dtype, zero for background |
| `transcripts_Roi1` | `points` | Lazy XY molecules in µm, categorical `name` and optional `cell` and `z_raw` |
| `cell_boundaries_Roi1` | `shapes` | Polygon or MultiPolygon per cell in DAPI pixel indices |
| `cell_circles_Roi1` | `shapes` | Physical centroid in µm with radius `sqrt(area / π)` in µm |

The discriminator preserves the prefix after storage-name repair. For
example, `Roi 1` becomes `Roi_1` with a warning. A discoverable empty
prefix becomes `unnamed`. Repaired names must be distinct ignoring case,
even when the ROIs provide different products. Otherwise independent
ROIs could share a coordinate frame.

### AnnData tables

`X` is a canonical SciPy CSR array with rows in CellxGene order and
`var_names` in feature-header order. Completed counts use float32 through
2²⁴ and float64 through 2⁵³. Larger counts fail before filtering. The
retained rows determine the final width. Positional observation names
start at `"0"` and retain gaps after drops.

`obs["area"]` is the measured area in µm². `obs["instance_id"]` is the
positive uint64 cell ID, local to the ROI. `obsm["spatial"]` holds float64
XY centroids. `uns["spatialdata_io_positions"]` describes this position
and its frame. A linked table has a categorical `region` column containing
the actual target key. For example, `table_target="cell_circles"` links
`table_Roi1` to `cell_circles_Roi1` by shape index. `table_target=None`
leaves the table unlinked even when spatial elements are present.

## Import metadata

Set `m = sdata.attrs["spatialdata_io"]` after reading the export or reopening
the Zarr store. This [import snapshot](../user-guide/spatialdata/saving.md#inspect-import-metadata)
includes `reader`, `package_version` and an ordered list of selected ROIs in
`m["dataset"]["source"]["rois"]`. The list follows the requested order or,
for automatic discovery, lexical prefix order.

| ROI field | Meaning |
| --- | --- |
| `prefix` | Literal filename prefix, including spaces or an empty string. |
| `discriminator` | Repaired suffix used in every product key for that ROI. |
| `frame` | [Coordinate frame](#coordinates-and-transformations) in µm for this selection. |
| `features` | All feature names in CellxGene header order. Present only for ROIs with a transcripts element, even if it is empty. |

Use `features` to recover unused transcript categories when Dask reports
unknown categories after reopening.

## Supported layouts

The supported example has one flat directory with case-sensitive filenames.
It carries no reliable format version. The TIFF producer string and archive
name do not identify an export schema.

```text
dataset/
├── Roi1_CellxGene.csv
├── Roi1_CellCoordinates.csv
├── Roi1_DAPI.tiff
├── Roi1_Segmentation.tiff
├── Roi1_TranscriptList.csv
├── Roi1_Boundaries.geojson
├── Roi2_CellxGene.csv
└── ...
```

By default the reader sorts prefixes lexically. It takes the union of
prefixes from the primary files of selected elements. Either cell CSV
identifies a table. Dependencies alone do not introduce candidates.
For example, a DAPI-only prefix is ignored when selecting just labels.
Pass `rois=("Roi2", "Roi1")` to choose exact source prefixes in that
order. Unknown prefixes and missing required files fail. Relative links
must resolve inside the dataset by default. Use `path_policy="relaxed"`
for links staged from an external data store.

## Selecting elements

With `elements="all"`, resolve products separately in each ROI. Coordinates alone
supply circles. Both cell CSVs identify a table, which requires its chosen target
unless unlinked. Events require the count vocabulary. Masks and boundaries require
DAPI grid metadata.

The default requires `table`, `dapi_image`, `cell_labels`, `transcripts`
and `cell_boundaries`. An explicit, nonempty sequence of distinct names
replaces that list. Every requested output must be available. Dependencies
do not create extra outputs.

| Element | Primary files after the ROI prefix and underscore | Additional input |
| --- | --- | --- |
| `table` | `CellxGene.csv` and `CellCoordinates.csv` | Select the target too, or set `table_target=None` |
| `dapi_image` | `DAPI.tiff` | None |
| `cell_labels` | `Segmentation.tiff` | DAPI grid metadata |
| `transcripts` | `TranscriptList.csv` | CellxGene header and, if `cell` is present, the cell IDs |
| `cell_boundaries` | `Boundaries.geojson` | DAPI grid metadata |
| `cell_circles` | `CellCoordinates.csv` | None |

For a cell table linked to circles, each retained cell must have a positive
area. The circle has the same area as the measured cell. Use `instance_id`
to find it in the shapes index.

```python
from spatialdata_io import seqfish

cells = seqfish("dataset", elements=("table", "cell_circles"), rois=("Roi1",), table_target="cell_circles")
first_id = cells.tables["table_Roi1"].obs["instance_id"].iloc[0]
circle = cells.shapes["cell_circles_Roi1"].loc[first_id]
cells.write("python-cells.zarr")
```

The store contains only `table_Roi1` and `cell_circles_Roi1`. The other
link targets are `cell_labels` (default) and `cell_boundaries`. A shape
target requires a table. For a mask lookup use the
[native grid](../user-guide/spatialdata/rasters.md#select-the-base-array).

## Coordinates and transformations

A single ROI uses `global` in µm. Multiple ROIs use independent
`roi_<discriminator>` frames in µm, including `roi_global` for a prefix
named `global`. Selecting an ROI alone changes its frame to `global` and
keeps the keys stable. Separate acquisitions have no inferred registration.

DAPI must provide one OME image with finite positive X and Y physical sizes.
Both TIFFs must have a single series, named XY axes and top-left orientation
(tag 274 absent or 1). The reader uses level zero. The mask must match the
DAPI grid and inherits missing spacing independently on each axis. Declared
sizes must agree. Only the emitted image requires axes convertible to CYX
and valid channel metadata.

For spacings `sx` and `sy` in µm the raster transform maps intrinsic
`(x, y)` to `((x - 0.5) * sx, (y - 0.5) * sy)`. Thus the centre of pixel
at row 2, column 3 lands at `(3 * sx, 2 * sy)`. Polygon vertices already
use integer-centred indices and scale directly. Centroids, circles and
transcript XY use identity. The optional unsigned `z_raw` plane index
has no physical calibration.

On the example crop, assigning transcript XY to the nearest pixel centre
reproduces all 744 matrix entries for 62 cells and 12 features. Of 9,051
events, 3,588 land on cells. All 1,147 non-closing boundary vertices land
on their own labels. This crop contains a single ROI and no `cell` column.

## Format-specific behavior

- All CSVs have one physical header line and unique names. CellxGene
  requires a blank or `label` first header. Every following column is a
  feature with a nonempty, NUL-free name. There is no panel declaration to
  distinguish extra numeric annotations from expression. Supply a pure
  count matrix. Counts and IDs parse as uint64.
- CellCoordinates requires `label`, `area`, `center_x` and `center_y`.
  Area must be finite and nonnegative. Every retained circle requires
  strictly positive area. TranscriptList requires `name`, `x` and `y`,
  with optional uint64 `cell` and `z`. Named fields can be reordered and
  additional annotations are ignored. XY values must be finite float64.
- Numeric CSV fields cannot be empty. Surrounding spaces and tabs are
  trimmed. Integers accept `0x10` and reject `+1` and `2.0`. Strings are
  literal. Quoted CellCoordinates annotations can span lines. Each
  transcript occupies one physical line and must have balanced quotes.
- Molecule names must occur in the count header. The name
  `__UNKNOWN_CATEGORIES__` is reserved. When present,
  `cell` may be zero (unassigned) or any original cell ID from the same
  ROI, including repeated assignments and cells dropped from geometry.
- Boundaries require a nonempty GeoJSON FeatureCollection. The top-level
  Feature `id` identifies a cell. `properties.id` is independent. Each
  property must have a single non-null scalar type across features.
  Supported types are UTF-8 text, booleans, uint64 for nonnegative integers,
  int64 for signed integers and finite float64. Absent and null values
  are missing. All-null fields use nullable text. Nested values, mixed
  types, overflow and `properties.geometry` fail. GeoArrow may promote
  polygons in a mixed layer to single-part MultiPolygons on write.
- Complete cell populations must agree by unique positive ID before
  filtering. Shapes follow table order, otherwise coordinate order when
  circles are selected, otherwise boundary file order. A transcript ID
  projection does not reorder shapes. The reader checks whether the label
  dtype can hold known IDs without reading pixels to establish membership.
- `invalid_geometries="keep"` retains original topology. `"raise"` fails
  on invalid polygons. `"drop"` removes their polygons, circles and table
  rows together. Labels and events remain unchanged. At least one polygon
  must survive. Non-default policies require boundaries.

## Performance and memory

Tables and shapes are eager. Boundary construction reads the full GeoJSON
document. The count header including its line ending and each count record
must each fit in 1 MiB. A transcript-only read skips count values. Without a
`cell` column it needs only the count header.

Images, masks and transcripts load on demand. Keep input files
available until computation or writing finishes. Bad event records can
fail during a write and leave a partial store. Output chunks default to
`(1, 1024, 1024)` in CYX order. Labels use YX. `scale_factors="auto"`
builds chunk-sized pyramids. Use `scale_factors=()` for native resolution
alone. Pyramid labels require at most 32 bits. Non-default raster options
require a raster selection.

A small crop can read an entire output chunk. If the chunk spans the
image, or compression requires decoding one full-plane strip, this can
read the whole plane. For smaller crops on the example grid, try
`chunks=(1, 256, 256)`.

## CLI examples

As an alternative to the Python conversion, write the linked circles and
table for `Roi1` to a new store.

```bash
python -m spatialdata_io seqfish -i dataset -o cli-cells.zarr \
    --elements table --elements cell_circles --rois Roi1 --table-target cell_circles
```

Repeat `--elements` and `--rois` for additional values. Use
`--elements table --table-target none` for an unlinked table alone.
`--path-policy relaxed` permits externally staged input links.

## References

The [Spatial Genomics assay description](https://spatialgenomics.com/technology/)
and [sample page](https://spatialgenomics.com/data/) provide assay context.
The file conventions above are based on the
[example export](https://exampledata.scverse.org/spatialdata/raw_data/seqfish-2-test-dataset.zip).
A [separate GenePS workflow](https://github.com/arjunrajlaboratory/NimbusImage/blob/2290c252496aea9a6bbab620d21ac821563f8f59/plugins/nimbusimage/skills/sg-ingest/SKILL.md#L67-L85)
reports micrometre polygons with similar filenames. See also the
[OME-TIFF specification](https://ome-model.readthedocs.io/en/stable/ome-tiff/specification.html)
and [GeoJSON Feature semantics](https://datatracker.ietf.org/doc/html/rfc7946#section-3.2).
