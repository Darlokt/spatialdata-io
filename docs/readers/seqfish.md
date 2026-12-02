# seqFISH

{func}`spatialdata_io.seqfish` reads the repeated Spatial Genomics ROI export layout below. Each ROI produces an expression table and the requested images, segmentation, transcript points and cell geometry. The reader identifies the layout from the files in each ROI.

## Input

Pass a dataset directory with a `<roi>_CellxGene.csv` count file and a
`<roi>_CellCoordinates.csv` file for each selected ROI. The default read
also uses the ROI's DAPI and segmentation TIFFs, transcript CSV and
boundary GeoJSON. Set `rois` to select named ROIs.
See [Dataset layout](#dataset-layout) for the exact filenames.

```python
from spatialdata_io import seqfish

sdata = seqfish("dataset", rois=("Roi1",))
table = sdata.tables["table_Roi1"]
first_cell_xy_um = table.obsm["spatial"][0]
```

## Output

| Element | Contract |
| --- | --- |
| `tables["table_<roi>"]` | Eager owned AnnData; canonical SciPy CSR sparse-array counts, source feature and expression-row order. |
| `images["<roi>_DAPI"]` | On by default (`include_images`). Lazy `(c, y, x)` image retaining pixel dtype and channel order. |
| `labels["<roi>_Segmentation"]` | On by default (`include_labels`). Lazy `(y, x)` integer labels retaining source pixel dtype. |
| `points["<roi>_TranscriptList"]` | On by default (`include_transcripts`). Lazy transcript events with physical `x`, `y`, categorical `name`, optional `cell` and source slice annotation `z_raw`. |
| `shapes["<roi>_Boundaries"]` | On by default (`include_shapes=True`, `shape_geometry="polygons"`). Eager polygons indexed by explicit source IDs, retaining GeoJSON source annotations. |
| `shapes["<roi>_CellCoordinates"]` | With `shape_geometry="circles"` or `"both"` and shapes enabled. Eager centroid circles indexed by cell IDs, with radius `sqrt(area / pi)`. |

### AnnData tables

`X` holds sparse counts, with `var_names` from the count header in source
order. Completed counts use float32 through 2²⁴ and float64 through 2⁵³.
Larger counts raise a precision error.

| AnnData field | Contents |
| --- | --- |
| `obs_names` | Original row positions `"0"`, `"1"`, …, which can retain gaps after geometry drops. |
| `obs["instance_id"]` | The original uint64 cell ID. With labels included, this gives the label value. |
| `obs["region"]` | Categorical target name `<roi>_Segmentation` when labels are included. Without labels the table is unlinked, even if shapes are present. |
| `obs["area"]`, `obsm["spatial"]` | Vendor cell area in µm² and XY centroid in µm. |

### Coordinate frames

A single selected ROI uses `global` in micrometres. When multiple independent
ROIs are selected, each uses its ROI name as its own micrometre frame. The
vendor supplies physical centroids, areas and transcript coordinates. The
pixel-based DAPI, segmentation and polygons require the DAPI OME pixel size.
Requesting those products without calibration raises an error.

DAPI OME metadata calibrates X and Y independently into the ROI frame using PhysicalSizeX and PhysicalSizeY, including anisotropic pixels. The DAPI and segmentation transforms subtract 0.5 pixels along X and Y before scaling. This puts each SpatialData pixel centre at the corresponding integer vendor pixel index in physical units. GeoJSON polygon vertices already use the vendor pixel coordinates and receive the scale alone. Cell centroids and transcript X/Y already use the physical ROI frame and have identity transforms. Area supplies square physical units for circle radii.

Segmentation inherits any pixel size it does not declare. Any size it declares must agree with DAPI. OME micrometers, nanometers and millimeters are converted to micrometers in the ROI frame. An omitted OME unit defaults to micrometers. Unsupported units, missing calibration and inconsistent metadata fail.

When polygons are requested with both images and labels excluded, DAPI is inspected only for calibration; no DAPI pixel graph is constructed. This mode still requires a valid TIFF with exactly one series and one unambiguous OME image with finite positive physical X/Y sizes in supported units. Raster CYX normalization and channel naming apply only when images or labels are requested, so unrelated nonspatial-axis or channel metadata does not restrict calibration-only loading.

Transcript `z` is retained as `uint64[pyarrow]` `z_raw`, preserving the nonnegative image-plane index exactly. The export does not establish a physical calibration for this slice index, so transcript points have two spatial coordinates, X and Y. Optional `cell` values preserve source assignments, including unassigned zero values, in `uint64[pyarrow]` storage in every partition. This stable dtype preserves exact assignments through `2**64 - 1` even when partitions contain different identifier ranges. The complete CellxGene feature header supplies the transcript feature vocabulary; unknown transcript names fail when their partition is computed. Transcript name categories follow the CellxGene feature header order, including zero-count features.

Table `uns["spatialdata_io_positions"]` describes unchanged float64 vendor cell-centroid XY micrometres: `global` for one ROI and each ROI name for multiple independent ROIs. These positions do not derive from polygon centroids.

## Dataset layout

```text
dataset/
├── Roi1_CellxGene.csv          # required expression counts, first header empty
├── Roi1_CellCoordinates.csv    # required label, area, center_x, center_y
├── Roi1_DAPI.tiff              # OME physical size metadata; lazy image
├── Roi1_Segmentation.tiff      # lazy integer segmentation labels
├── Roi1_TranscriptList.csv     # name, x, y; optional z and cell
├── Roi1_Boundaries.geojson     # Polygon features with explicit top-level id
├── Roi2_CellxGene.csv
├── Roi2_CellCoordinates.csv
└── ...
```

ROI names are the file-name prefixes before `_CellxGene.csv` or `_CellCoordinates.csv`; macOS AppleDouble files such as `._Roi1_CellxGene.csv` are ignored. By default every ROI is read, in lexical prefix order. A nonempty, unique `rois` sequence of exact prefixes selects ROIs in the caller's order; a prefix without files fails as an unknown ROI. Each selected ROI requires both the expression and cell-coordinate files. Requested products must exist; disabled products need not exist unless their bounded metadata calibrates another requested product. In particular, table-only loading and circles need no DAPI, segmentation, transcript or boundary file. Pixel-based images, labels and polygons require DAPI physical-size metadata. Under the default `path_policy="strict"`, discovered artifacts, including symlink targets, must remain within the dataset root; see [dataset paths](../user/paths.md) for `"relaxed"`.

The ROI name appears in every element name and, with several ROIs, names the ROI's coordinate system. A prefix that is not a valid SpatialData element name is repaired once with a warning: characters other than letters, digits, `_`, `-` and `.` become `_`, a leading `__` becomes `_`, and an empty prefix becomes `unnamed` (`Roi 1` is read as `Roi_1`). The files keep their names; select such a ROI with its prefix, `rois=["Roi 1"]`. Selected ROI names and the final element names of the requested products must be unique ignoring letter case. For example, ROI `table_a` yields an image named `table_a_DAPI` when images are included, which would collide with the table for ROI `a_DAPI`. These collisions fail during discovery.

The first CellxGene field contains positive cell identifiers; the remaining headers identify expression features in their source order and must be nonempty and free of NUL characters. Header names are unique in every file; CellCoordinates and TranscriptList may name their ignored columns freely, including the empty name of an index column written by pandas. CellCoordinates provides unique matching `label` values, finite `center_x` and `center_y`, and finite nonnegative `area`. Its rows may be reordered: alignment follows exact cell IDs, preserving the expression row order. Zero area is accepted for the table and polygon output; centroid circles require strictly positive areas.

Arrow parses every CSV field directly into its declared type:

| File | Field | Type |
| --- | --- | --- |
| CellxGene | first field (cell ID) | uint64, positive |
| CellxGene | every feature | uint64 count |
| CellCoordinates | `label` | uint64, positive |
| CellCoordinates | `area`, `center_x`, `center_y` | float64, finite |
| TranscriptList | `name` | text, a CellxGene feature |
| TranscriptList | `x`, `y` | float64, finite |
| TranscriptList | `z` (optional) | uint64, nonnegative |
| TranscriptList | `cell` (optional) | uint64, `0` unassigned |

Arrow's CSV grammar is the contract. Spaces and tabs around a number are trimmed, and integers may be written in hexadecimal (`0x10` reads as 16). An integer field rejects `2.0`, `2e0`, `+2`, `1_0` and values outside its type, so positive cell IDs range from 1 through 2⁶⁴ − 1. Floats are correctly rounded: `1e-400` reads as 0 and `9007199254740993` as `9007199254740992.0`. Numeric fields read by the reader cannot be empty. Floating fields accept `nan` and `inf` during parsing and then fail the finiteness check; integer fields reject these spellings. Ignored annotation fields may be empty. Duplicate header names fail before parsing.

GeoJSON is an eagerly parsed UTF-8 FeatureCollection. Every Feature requires a top-level `geometry` field and an explicit top-level `id` corresponding to a cell identifier. Arrow casts each ID, a JSON string or integer, to the uint64 cell-ID type (`"01"` and `"0x10"` are accepted, `" 1"` and `"1.0"` are not). Property fields cannot substitute for these source identifiers. Properties, including `properties.id`, are independent annotations and do not need to match the top-level ID ([GeoJSON feature semantics](https://datatracker.ietf.org/doc/html/rfc7946#section-3.2)). Property columns retain JSON values as objects, avoiding numerical inference of annotation IDs. The reserved property name `geometry` is rejected so annotations cannot replace the source geometry. Other source property annotations are retained. Features may be reordered. Polygon vertices are stored as float64, so integers beyond 2⁵³ may round. Missing, duplicate or mismatched IDs and missing or malformed geometry fail in every policy. Invalid topology follows `invalid_geometries`.

## Options and execution

`invalid_geometries="keep"` preserves invalid polygon topology by default. `"raise"` reports invalid cell IDs. `"drop"` removes the affected polygon, its requested centroid circle and its expression-table row, preserving surviving IDs, row order, sparse values and annotations. Complete boundary/table identity agreement is validated before dropping. Labels and lazy transcript assignments remain unchanged. A requested boundary element becoming empty fails the whole read. Circles-only and shapes-disabled modes never read boundaries or drop cells.

`scale_factors` and `chunks` follow the shared [raster options](../user/rasters.md): by default a single scale, images in `(1, 1024, 1024)` chunks and labels in `(1024, 1024)` chunks. Computing a region decodes the native TIFF tiles or strips required by its output chunks. A sequence such as `(2, 2)` builds image and label pyramids with the appropriate interpolation for each product. Generated label pyramids require segmentation dtypes of at most 32 bits, avoiding upstream integer rounding. Full-resolution source series and level remain fixed, so alternate scenes and uncalibrated source pyramid levels cannot be selected accidentally.

Expression parsing uses bounded batches and preserves sparse counts without allocating a full dense expression table. Metadata, tables and shapes are eager. Pixels and transcript rows remain lazy through construction of the returned SpatialData. TIFF tasks reopen their path-backed source when computed and close their resources; retain the input files until computation or writing completes.

### CSV input reference

Provide valid CSV inputs. Arrow checks complete record widths but does not enforce strict quoting, so some malformed quote forms may be accepted. Quoted CellCoordinates annotations may contain newlines. Counts are read in batches of about 1 MiB of text, so a single CellxGene record must be shorter than that.

Transcript CSVs require one physical header line and one physical line per record; quoted commas and doubled quotes are supported. A line with an odd number of double quotes, such as a quoted field spanning lines or a stray quote in `5" tall`, fails when its partition is computed. Every record must contain exactly the header field count, including projected-out fields. Transcript graph construction reads only the CSV header. Validation of unread transcript rows is deferred: malformed records or values, nonfinite coordinates, negative `z` planes and unknown features raise with source context when the affected partition is computed. Transcript rows keep file order and have unique integer labels within each ROI’s points element. The labels depend on CSV partitioning. Transcript inputs use plain CSV.

The reader owns newly created tables and annotations and does not mutate caller containers or source files. Provenance records the reader and package version without absolute input paths; the export has no version marker, so no format version is recorded. Missing or wrong-kind paths raise the corresponding filesystem exception. Malformed schemas, ambiguous layouts and inconsistent scientific relationships raise `ReaderFormatError`, a `ValueError` subclass naming the artifact (`CellxGene`, `CellCoordinates`, `DAPI`, `Segmentation`, `TranscriptList`, `Boundaries`) and its path.

## Python and command line

```python
from spatialdata_io import seqfish

sdata = seqfish(
    "dataset",
    rois=("Roi2", "Roi1"),
    shape_geometry="both",
    chunks=(1, 512, 512),
)
sdata.write("sample.zarr")
```

The CLI uses paired inclusion flags and repeatable ROI, chunk and pyramid options, in the order of the reader's parameters:

```bash
python -m spatialdata_io seqfish --input dataset --output sample.zarr \
  --shape-geometry both --rois Roi2 --rois Roi1 \
  --chunks 1 --chunks 512 --chunks 512

python -m spatialdata_io seqfish --input dataset --output counts.zarr \
  --no-include-images --no-include-labels \
  --no-include-transcripts --no-include-shapes
```
