# MERSCOPE

```{index} !MERFISH
```

{func}`spatialdata_io.merscope` reads one Vizgen MERSCOPE region. You can use
the instrument segmentation or replace it with a Vizgen Post-processing Tool
(VPT) analysis. Both use the instrument mosaics.

## Input

Pass the instrument region directory. For expression and cell outlines,
supply `cell_by_gene.csv`, `cell_metadata.csv` and `cell_boundaries.parquet`.
Select the linked pair and find the first cell's footprint by ID.

## Quick conversion

Choose one method and a new output directory. Keep the input available
until writing finishes.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import merscope

sdata = merscope("slide/region", elements=("table", "cell_boundaries"))
sdata.write("sample.zarr")
```
:::
:::{tab-item} Command line
:sync: cli

```bash
python -m spatialdata_io merscope -i slide/region -o sample.zarr \
    --elements table --elements cell_boundaries
```
:::
::::

This links `table` to the projected `cell_boundaries` shapes.
[Reopen the store](../user-guide/spatialdata/saving.md) or check the
{option}`command options <python -m spatialdata_io merscope --input>`.

### Inspect the result in Python

Continue with `sdata` from the Python tab.

```python
table = sdata.tables["table"]
first_id = table.obs["EntityID"].iloc[0]
footprint = sdata.shapes["cell_boundaries"].loc[first_id]
```

A footprint projects the cell across all occupied planes. For a single
plane, request [boundary slices](#cell-boundaries). For expression alone
use `elements=("table",)`, which needs just the two CSVs.

The default `merscope("slide/region")` also requires `detected_transcripts.csv`
and the mosaic TIFFs in `images/`. To overlay the mosaics with cells, include
the [calibration file](#coordinates-and-transformations). For replacement
cells, keep the same region path and [select the VPT directory](#vpt).

## Output

| Selector | Element | Contents |
| --- | --- | --- |
| `table` | `tables["table"]` | Cell expression, controls and aligned annotations in count-file order. |
| `cell_boundaries` | `shapes["cell_boundaries"]` | One XY footprint per cell across all planes, indexed by exact text `EntityID`. |
| `cell_boundary_slices` | `shapes["cell_boundaries_z<N>"]` | Occupied outlines from plane N in source order. Each row has a unique index, text `EntityID`, uint64 `ZIndex` and, when supplied, nullable float64 `ZLevel` in µm. |
| `transcripts` | `points["transcripts"]` | Lazy XY events in µm with categorical genes. |
| `mosaics` | `images["mosaic_z<N>"]` | Lazy `(c, y, x)` mosaic in the source dtype, with stain names in lexical channel order. |

Each `<N>` is a decimal plane index without leading zeros. Keys are independent
of the acquisition and the other products selected.

### Import metadata

The [import record](../user-guide/spatialdata/saving.md#inspect-import-metadata)
identifies the region and the selected analysis. For the linked table and
footprints above, you can inspect the segmentation by its source name.

```python
metadata = sdata.attrs["spatialdata_io"]
dataset = metadata["dataset"]
segmentation = dataset["source"]["segmentation"]
```

The `dataset` record contains the following fields.

- `slide_id` and `region_id` default to the resolved instrument directory's
  parent name and basename, including for a staged directory symlink.
  Override them independently. Spaces and underscores are preserved. Empty
  overrides, path separators and NUL are invalid. Unavailable basenames are
  omitted.
- `dataset_id` joins both components with an underscore when both exist.
  Distinct pairs can share this label. Use the individual fields for identity.
- `source.analysis` is `instrument` or `vpt`. With footprints or slices,
  `source.segmentation` identifies the boundary file by its logical name
  as `instrument`, `cellpose`, `cellpose2` or `watershed`.

When you select transcripts, `metadata["elements"]["transcripts"]["source"]["event_origin"]`
identifies the event file as `instrument` or `vpt`. This can differ from the
selected analysis. The reader omits paths, producer commands and other
analysis settings. The filenames do not establish a format version.

### AnnData tables

The table has one row per retained cell, with the original text cell IDs as
observation names. `var_names` follow the source feature order.

- `X` is a SciPy CSR array. The reader treats exact `Blank-N` names as controls
  for nonnegative decimal integers without leading zeros. This includes
  `Blank-0` in the [mouse liver panel](https://info.vizgen.com/mouse-liver-data).
  `Blank-01` and `blank-2` remain genes. Their measurements form the CSR array `obsm["blank"]` with
  names in `uns["blank_names"]`. Both arrays use float32 for counts through
  2²⁴ and float64 above that. Source counts above 2⁵³ fail.
  [Raw-count precision](../user-guide/spatialdata/tables.md#raw-count-precision)
- `obsm["spatial"]` holds the float64 XY centroids in `global` micrometres.
  `uns["spatialdata_io_positions"]` describes these positions. Available
  identifiers become categorical `slide`, `region` and `dataset_id` annotations.
- `obs["EntityID"]` holds the exact text cell ID. With footprints,
  `obs["cells_region"]` is `cell_boundaries` and `EntityID` selects the
  footprint. With slices alone or no geometry the table is unlinked and keeps
  every count row. Source annotations with these reserved names must agree
  on every original row. A source `cells_region` requires footprints.
- Metadata includes `center_x`, `center_y`, optional morphology fields and
  nullable uint64 `fov` and `transcript_count` when supplied. Unsupported names
  such as `cell type` become `cell_type` with a warning. A collision ignoring
  case adds a numbered suffix such as `Region_1`.

## Supported layouts

The filenames identify the supported layouts without establishing a specific
software release. Only sources for selected products and their dependencies
are required.

### Instrument

```text
slide/
└── region/
    ├── cell_by_gene.csv
    ├── cell_metadata.csv
    ├── cell_boundaries.parquet
    ├── detected_transcripts.csv
    └── images/
        ├── micron_to_mosaic_pixel_transform.csv
        ├── mosaic_Cyto_z0.tif
        ├── mosaic_DAPI_z0.tif
        ├── mosaic_Cyto_z2.tif
        └── mosaic_DAPI_z2.tif
```

### VPT

Set `vpt_directory` for replacement cells or transcripts. Resolve relative
paths against the instrument region. Absolute overrides may be elsewhere.
Under the default `path_policy="strict"`, files in a VPT directory must stay
inside it, even when the directory sits within the instrument region. Use `"relaxed"` for staged
links to external files. [Dataset paths and symlinks](../user-guide/spatialdata/paths.md)

```text
region/
├── detected_transcripts.csv           # original events
├── cell_by_gene.csv                   # original event vocabulary
├── images/                            # instrument mosaics and calibration
└── vpt/
    ├── cell_by_gene.csv               # replacement counts
    ├── cell_metadata.csv              # replacement metadata
    ├── cellpose2_micron_space.parquet # Cellpose2 boundaries
    └── detected_transcripts.csv       # optional reassigned events
```

Cellpose uses `cellpose_micron_space.parquet` and Watershed uses
`watershed_micron_space.parquet` in the same position. Reading either shape
product requires exactly one supported micron-space file. Mosaic-space
exports are ignored.

Check the [event origin](#import-metadata) before joining transcripts
to VPT cells. A VPT event file uses the VPT count header. If that file is
absent, the reader warns and uses the original instrument events and their count
header. In that case `analysis` is `vpt` and `event_origin` is `instrument`.
The original assignments in `original_cell_id`, when available, refer to
the instrument segmentation. A dangling symlink, malformed file or missing
paired header fails the read or deferred computation.

## Selecting elements

With `elements="all"`, discover the cell table when counts and metadata coexist.
Events require their corresponding count header. Include available mosaics,
footprints and all occupied indexed boundary planes in numeric order. Set
`boundary_z_layers` to narrow or reorder the planes. Unindexed rows still
contribute to footprints. An empty `images/` directory or one containing
only calibration does not add a mosaic requirement. Mosaics without a
calibration file retain their own `mosaic_pixels` frame with a warning.

The default requires `table`, `cell_boundaries`, `transcripts` and `mosaics`.
A nonempty sequence replaces the defaults. Every requested output is required.
For example, read VPT cells, their source outlines at z2 and the DAPI mosaic
at z0. The table still links to the all-plane footprints. The two
independent plane choices yield `cell_boundaries_z2` and `mosaic_z0`.

```python
from spatialdata_io import merscope

sdata = merscope(
    "slide/region",
    elements=("table", "cell_boundaries", "cell_boundary_slices", "mosaics"),
    vpt_directory="vpt",
    boundary_z_layers=(2,),
    mosaic_z_layers=(0,),
    stains=("DAPI",),
)
sdata.write("python.zarr")
```

- `elements=("table",)` requires just counts and metadata. Either shape product
  alone needs only the boundary Parquet. Points need events and the count header
  beside them. A mosaics-only read uses the instrument region and rejects
  `vpt_directory`.
- Select `cell_boundary_slices` and `boundary_z_layers` together. Use unique
  nonnegative uint64 indices in output order. Nondefault `invalid_geometries`
  requires at least one shape product.
- `mosaic_z_layers=None` selects every recognized mosaic layer in numeric
  order, before filtering stains. A sequence such as `(2, 0)` fixes the order.
  `stains=None` takes the union of stains on the selected layers. Every selected
  stain and layer pair must have exactly one TIFF. For example, z02 and z2
  conflict for the same selected stain. Mosaic selections and nondefault
  raster options require `mosaics`.
- Pass sequences with unique entries. Bare product names, unordered collections,
  empty sequences and unknown selectors fail before file access.

## Coordinates and transformations

Boundaries, transcript XY and centroids use `global` in micrometres. Mosaics
map to that frame through the **inverse** of the vendor's micron-to-mosaic
affine. The transform file contains three nonempty whitespace-separated rows
of three finite coefficients forming an invertible homogeneous matrix.

```text
2  0.25  10
0  3     -7
0  0      1
```

This maps (2, 2) µm to mosaic pixel (14.5, −1). The image transform maps that
pixel back to (2, 2) µm. Pixel values are unchanged. Without calibration,
the reader warns that images stay in `mosaic_pixels` and vectors remain in `global`.

## Format-specific behavior

### Counts and metadata

The first count field contains the cell ID. Every subsequent column is a
uniquely named feature with nonnegative uint64 counts. The metadata CSV
requires `EntityID`, `center_x` and `center_y` in any order. Both sources must
have the same unique, nonempty IDs. IDs retain their exact text. `-1` is
reserved for unassigned events. Additional metadata stays literal text,
including empty strings and `NA`. Duplicate headers fail. Both eager CSVs
accept quoted multiline records.

Counts and unsigned event indices accept decimal or hexadecimal integers
with surrounding spaces or tabs. Fractions, exponents, leading
plus signs, separators and overflow fail. Floats round directly to float64
and can underflow to zero.

Only a literal empty field is missing for metadata `fov` and `transcript_count`.
After trimming spaces and tabs, the reader accepts decimal digits optionally
followed by a point and one or more zeros, such as `12.0`. It converts these
digits directly to uint64. Signs, exponents, hexadecimal, nonzero fractions,
whitespace alone and overflow fail. Values above 2⁵³ retain every digit.

Physical fields must be finite and volume must be nonnegative. The reader
requires anisotropy of at least one when the column exists. This excludes
exports with missing anisotropy, which VPT can produce. Finite solidity values
above one are accepted.

### Cell boundaries

Boundary Parquet files require `EntityID` (text or integer), `Geometry`
(binary WKB) and `ZIndex` (null or a nonnegative integral value representable
as uint64). Optional `Type` must be `Cell` or `cell`. Each row supplies a
finite, planar Polygon or MultiPolygon in micrometres. Empty polygons
represent unoccupied slices.

Footprints project **all occupied slices** onto XY. Cells keep first source
appearance order even when their first slice is empty. A cell can be absent
from z0. Holes and disconnected components are preserved. Footprints of
different cells can overlap after projection.

Each plane retains occupied source rows in file order. Several rows can share
an owner. Null-index rows contribute only to footprints. When all indices
are missing, `elements="all"` returns footprints without any plane shapes.
Only plane shapes carry `ZIndex` and `ZLevel`. The reader checks
every `ZIndex` and validates supplied `ZLevel` heights only on requested
planes. Heights may be missing. A stack index gives no physical depth.

When reading a table, the reader checks original owners before omitting empty
slices or applying geometry policy. Footprints require exact population
equality. Selected slices alone can describe a subset, with repeated owners.

| `invalid_geometries` | Footprints | Plane shapes |
| --- | --- | --- |
| `"keep"` (default) | Keep all source components of an affected cell as a MultiPolygon marked `source_components`. Valid cells use `union_footprint`. | Keep every occupied source polygon with its vertices and holes. |
| `"raise"` | Report affected cell IDs across all planes. | Report invalid slice rows by owner on requested planes. |
| `"drop"` | Remove the affected cell and its table row, including controls. Preserve transcript assignments. | Remove only invalid rows. A valid sibling can remain after its owner drops from the footprint table. |

```{warning}
With `invalid_geometries="keep"`, overlapping source components can double-count area.
```

Malformed selected geometry and failed unions raise errors. Every footprint
owner and requested plane needs an occupied slice. A missing plane, an empty
plane or dropping every geometry of a requested element fails.

### Transcripts

The event CSV requires `gene`, `global_x` and `global_y`. Genes are categorical
in paired count-header order, including controls and unused features.
Dask reserves the feature name `__UNKNOWN_CATEGORIES__` for transcript reads.

| Optional field | Output |
| --- | --- |
| `global_z` | Finite float64 stack position `z_raw`, including fractional positions. |
| `cell_id` | Text instance key for current assignments, with `-1` unassigned. Original events alongside VPT cells use `original_cell_id` without an instance key. |
| `fov`, `barcode_id` | Nonnegative uint64 annotations. |
| `transcript_id` | Nonempty text codebook target, which can repeat across events. |

Cell IDs must match exactly. For example, `-1.0` is distinct from the
unassigned marker `-1`. The reader preserves scientific notation as text
because rounding can make different cells indistinguishable. Without
`cell_id` there is no assignment column or instance key.

The reader omits the unnamed source index and local pixel XY. Events keep source order
and have unique row numbers that can change between reads. Each record must occupy
one physical line and match the header width. Quoted commas and doubled quotes
are supported. Malformed rows, unknown genes and invalid assignments fail
when you read or write the affected rows. Current assignments are checked
against the original table or footprint population when available. Plane
outlines alone cannot establish that population.

## Performance and memory

The reader loads selected counts, metadata and boundaries into memory.
Each count record must fit in 1 MiB. Only a table requires the body of
the count file. To limit geometry memory, request just the slices you need
and omit `cell_boundaries`. Computing footprints needs all occupied planes.

Transcripts and mosaic pixels load on demand. Keep their CSV and TIFF files
available through computation or writing.

Each mosaic TIFF supplies one full-resolution grayscale plane. Selected
planes must share a shape and dtype. A crop reads the intersecting tiles
or strips and can decode an entire plane stored in a single compressed
strip. See [raster options](../user-guide/spatialdata/rasters.md) for output chunks and pyramids.

## CLI examples

The matching conversion uses repeatable options. Each `--elements` value
uses the Python spelling.

```bash
python -m spatialdata_io merscope --input slide/region --output cli.zarr \
    --elements table --elements cell_boundaries --elements cell_boundary_slices --elements mosaics \
    --vpt-directory vpt --boundary-z-layers 2 --mosaic-z-layers 0 --stains DAPI
```

For an unlinked instrument table, run the following command.

```bash
python -m spatialdata_io merscope --input slide/region --output counts.zarr --elements table
```

## References

- [Vizgen Cellpose2 workflow](https://vizgen.github.io/vizgen-postprocessing/analysis_vignettes/segmentation_heart_dataset_cellpose2.html)
- [Cell metadata schema](https://vizgen.github.io/vizgen-postprocessing/output_data_formats/entity_metadata_format.html)
- [VPT metadata generation](https://github.com/Vizgen/vizgen-postprocessing/blob/43858195547c68d6589e003ab3cc39d3ea2a4dd6/src/vpt/derive_cell_metadata/cell_metadata.py#L75-L107)
- [Geometry schema](https://vizgen.github.io/vizgen-postprocessing/output_data_formats/geometry_file_format.html)
- [Transcript schema](https://vizgen.github.io/vizgen-postprocessing/output_data_formats/detected_transcripts_format.html)
