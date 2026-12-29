# seqFISH

{func}`spatialdata_io.seqfish` reads independent regions of interest (ROIs) from a flat Spatial Genomics export.

## Input

For counts and centres, pass the directory containing `Roi1_CellxGene.csv`
and `Roi1_CellCoordinates.csv`. Replace `Roi1` with the exact filename prefix.
The quick conversion reads these two files alone. The default also requires
DAPI, segmentation, transcripts and polygons for every ROI.

```{warning}
Verify units before writing. Centres and molecule XY must be in µm, areas
in µm² and polygons in **DAPI pixel indices**. Some GenePS exports use
the same filenames for polygons already in µm. Reading them would apply
the pixel scale twice.
```

## Quick conversion

Choose one method and a new output directory.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import seqfish

sdata = seqfish(
    "dataset",
    elements=("table",),
    rois=("Roi1",),
    table_target=None,
)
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
See the {option}`command options <python -m spatialdata_io seqfish --input>`.

### Inspect the result in Python

After a CLI conversion, [reopen the store](../user-guide/spatialdata/saving.md#reopen-the-store) as `sdata`.

```python
table = sdata.tables["table_Roi1"]
print(table.obs["instance_id"].head())
```

`instance_id` identifies cells within this ROI. Observation names are
row numbers. To link counts to shapes using just these two files, select
[cell circles](#selecting-elements).

## Selecting elements

The default requires all products below except circles and links the table
to the mask. An [explicit selection](../user-guide/spatialdata/selection.md)
requires every named product in each selected ROI.

| Selector | Required files after `Roi1_` | Result for `Roi1` |
| --- | --- | --- |
| `table` | `CellxGene.csv`, `CellCoordinates.csv` and selected target unless `table_target=None` | `tables["table_Roi1"]`, counts and centroids |
| `dapi_image` | `DAPI.tiff` | `images["dapi_image_Roi1"]`, lazy CYX with OME channel names or IDs |
| `cell_labels` | `Segmentation.tiff` and DAPI grid | `labels["cell_labels_Roi1"]`, lazy integer YX, background zero |
| `transcripts` | `TranscriptList.csv`, count header and, if `cell` is present, count IDs | `points["transcripts_Roi1"]`, lazy XY molecules in µm |
| `cell_boundaries` | `Boundaries.geojson` and DAPI grid | `shapes["cell_boundaries_Roi1"]`, polygons in DAPI pixel indices |
| `cell_circles` | `CellCoordinates.csv` | `shapes["cell_circles_Roi1"]`, centres in µm with radius `sqrt(area / π)` |

Dependencies alone add no outputs. For a table, select its target too
(`cell_labels`, `cell_boundaries` or `cell_circles`) or set `table_target=None`.
Circles need positive areas for all retained cells. Look up a circle by cell ID.

```python
from spatialdata_io import seqfish

cells = seqfish(
    "dataset",
    elements=("table", "cell_circles"),
    rois=("Roi1",),
    table_target="cell_circles",
)
first_id = cells.tables["table_Roi1"].obs["instance_id"].iloc[0]
circle = cells.shapes["cell_circles_Roi1"].loc[first_id]
print(first_id, circle["radius"])
cells.write("python-cells.zarr")
```

## Output

All keys include the ROI suffix, even for one ROI. `Roi 1` becomes `Roi_1`
with a warning. An empty prefix becomes `unnamed`. Repaired names must be
distinct ignoring case so independent frames remain separate.

### AnnData tables

`X` is a CSR array of [raw counts](../user-guide/spatialdata/tables.md#raw-count-precision)
in CellxGene row and feature order. Observation names start at `"0"` and
retain gaps after drops. Counts above 2⁵³ fail before filtering.

- `obs["instance_id"]` holds positive uint64 IDs. On linked tables
  categorical `obs["region"]` names the target key, such as `cell_circles_Roi1`.
- `obs["area"]` is in µm². `obsm["spatial"]` holds float64 XY centres in µm.
  `uns["spatialdata_io_positions"]` describes their frame.

## Supported layouts

Use one flat directory with case-sensitive filenames. No reliable export
version is available.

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

Use `rois=("Roi2", "Roi1")` to set exact prefixes and order. Otherwise
the reader sorts candidate prefixes lexically.

- For requested products, primary files identify candidates. Either cell
  CSV flags an ROI for a requested table, which then needs both files.
  DAPI alone cannot introduce an ROI for a labels-only read.
- With `elements="all"`, discovery runs separately per ROI. A lone count
  file creates no product. Coordinates supply circles. Both CSVs together
  identify a table, which still needs its target. If a mask is missing, choose
  an available target or `table_target=None`.

## Coordinates and transformations

A single ROI uses `global` in µm. Multiple ROIs use separate
`roi_<discriminator>` frames in µm. Reading one alone changes its frame
and keeps its keys. No cross-ROI registration is inferred.

Check a known distance against the source calibration. For example, ROI2 in
the [developing kidney dataset](https://zenodo.org/records/17479514) uses 9.71
cell-coordinate units per µm. A separation of 971 units means 100 µm.
Renaming files alone would yield 971 µm. Check areas and molecules separately.

For spacings `sx` and `sy` in µm the raster transform maps intrinsic
`(x, y)` to `((x - 0.5) * sx, (y - 0.5) * sy)`. The centre of the pixel
at row 2, column 3 lands at `(3 * sx, 2 * sy)`. Polygon vertices already
use integer-centred indices and scale directly. Centroids, circles and
transcript XY use identity. The reader treats optional unsigned `z` as
a plane index and preserves it as `z_raw` without physical calibration.

DAPI needs positive OME spacing on both axes. Mask spacing must agree
where declared and inherits missing values from DAPI. Both TIFFs need one
series with named XY axes and matching grids. Each plane contributing to
level zero must have top-left orientation, including planes in linked
OME-TIFF files. The reader keeps level zero and source dtypes. Only a
selected image needs valid CYX channels.

## Cell IDs and geometry

Complete sources must agree on unique positive cell IDs before filtering.
Shapes follow table order, then coordinate order if circles are selected,
otherwise boundary order. The reader checks whether known IDs fit the
mask dtype. Verify membership on the [native mask](../user-guide/spatialdata/rasters.md#select-the-base-array).

`invalid_geometries="keep"` retains topology. `"raise"` rejects invalid
polygons and `"drop"` removes their polygons, circles and table rows together.
Labels and events stay unchanged. At least one polygon must survive.

Molecules retain categorical `name`, optional `z_raw` and optional `cell`.
When `cell` is present, the reader accepts zero for unassigned events
or an original cell ID, including dropped cells.
Names must occur in the count header. Event errors can surface during writing.

:::{dropdown} Check CSV columns and numeric values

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
- The transcript feature `__UNKNOWN_CATEGORIES__` is reserved.
:::

:::{dropdown} Check boundary IDs and properties

Boundaries require a nonempty GeoJSON FeatureCollection. The top-level
Feature `id` identifies a cell. `properties.id` is independent. Each
property must have a single non-null scalar type across features.
Supported types are UTF-8 text, booleans, uint64 for nonnegative integers,
int64 for signed integers and finite float64. Absent and null values
are missing. All-null fields use nullable text. Nested values, mixed
types, overflow and `properties.geometry` fail. GeoArrow may promote
polygons in a mixed layer to single-part MultiPolygons on write.
:::

## Import metadata

`sdata.attrs["spatialdata_io"]["dataset"]["source"]["rois"]` lists `prefix`,
`discriminator` and `frame` in selection order. For transcripts, `features`
retains the full count vocabulary even when unused categories disappear
after reopening.

## Performance and memory

Tables and shapes are eager. Boundary construction reads the full GeoJSON
document. The count header including its line ending and each count record
must each fit in 1 MiB. A transcript-only read skips count values. Without a
`cell` column it needs only the count header.

Images, labels and transcripts load on demand. Keep their files available
through computation or writing. A crop can read an entire output chunk or
compressed strip. For small windows try `chunks=(1, 256, 256)`.
[Pyramid labels](../user-guide/spatialdata/rasters.md) require at most 32 bits.

## Select an ROI on the command line

As an alternative to the Python conversion, write the linked circles and
table for `Roi1` to a new store.

```bash
python -m spatialdata_io seqfish -i dataset -o cli-cells.zarr \
    --elements table --elements cell_circles --rois Roi1 --table-target cell_circles
```

Repeat `--elements` and `--rois` for additional values. For externally
staged links use [`--path-policy relaxed`](../user-guide/spatialdata/paths.md).

## References

The [Spatial Genomics assay description](https://spatialgenomics.com/technology/)
and [sample page](https://spatialgenomics.com/data/) provide assay context.
The file conventions above are based on the
[example export](https://exampledata.scverse.org/spatialdata/raw_data/seqfish-2-test-dataset.zip).
A [separate GenePS workflow](https://github.com/arjunrajlaboratory/NimbusImage/blob/2290c252496aea9a6bbab620d21ac821563f8f59/plugins/nimbusimage/skills/sg-ingest/SKILL.md#L67-L85)
reports micrometre polygons with similar filenames. See also the
[OME-TIFF specification](https://ome-model.readthedocs.io/en/stable/ome-tiff/specification.html)
and [GeoJSON Feature semantics](https://datatracker.ietf.org/doc/html/rfc7946#section-3.2).
