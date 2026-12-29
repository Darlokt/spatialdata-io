# MERSCOPE

```{index} !MERFISH
```

{func}`spatialdata_io.merscope` reads one Vizgen MERSCOPE region. You can use
the instrument segmentation or replace it with a Vizgen Post-processing Tool
(VPT) analysis. Both use the instrument mosaics.

## Input

Pass the instrument region directory. For expression and cell outlines,
supply `cell_by_gene.csv`, `cell_metadata.csv` and `cell_boundaries.parquet`.
The default also requires `detected_transcripts.csv` and mosaic TIFFs in `images/`.

## Quick conversion

Choose one method and a new output directory.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import merscope

sdata = merscope(
    "slide/region",
    elements=(
        "table",
        "cell_boundaries",
    ),
)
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
See the {option}`command options <python -m spatialdata_io merscope --input>`.

### Inspect the result in Python

After a CLI conversion, [reopen the store](../user-guide/spatialdata/saving.md#reopen-the-store) as `sdata`.
Look up one footprint by its exact text ID. Its XY bounds are in µm.

```python
table = sdata.tables["table"]
first_id = table.obs["EntityID"].iloc[0]
footprint = sdata.shapes["cell_boundaries"].loc[first_id]
print(first_id, footprint.geometry.bounds)
```

## Selecting elements

| Selector | Result | Files needed |
| --- | --- | --- |
| `table` | `tables["table"]` | Counts and metadata CSVs |
| `cell_boundaries` | `shapes["cell_boundaries"]`, an XY footprint across all occupied planes per cell | Boundary Parquet |
| `cell_boundary_slices` | `shapes["cell_boundaries_z<N>"]`, source outlines on plane N | Boundary Parquet and `boundary_z_layers` for explicit requests |
| `transcripts` | `points["transcripts"]`, lazy XY events in µm | Events CSV and its paired count header |
| `mosaics` | `images["mosaic_z<N>"]`, lazy CYX image per plane in source dtype | Instrument mosaic TIFFs and optional [calibration](#coordinates-and-transformations) |

The default requires everything except slices. Use `elements=("table",)`
for expression alone. Only footprints link to the table. [Explicit selections](../user-guide/spatialdata/selection.md)
replace the defaults. `elements="all"` discovers available products, including
all occupied indexed boundary planes and a table where counts and metadata coexist.

### VPT

Set `vpt_directory` for replacement cells or transcripts. Keep the instrument
region as the input. [Relative paths](../user-guide/spatialdata/paths.md) start there.
With strict paths, VPT files must stay inside the VPT directory.

```{warning}
If the VPT events file is absent, the reader warns and uses instrument events
and their count header. In that case `original_cell_id` refers to instrument
cells. Check the event source before joining transcripts to VPT cells.
```

With transcripts selected, check
`sdata.attrs["spatialdata_io"]["elements"]["transcripts"]["source"]["event_origin"]`
for `instrument` or `vpt`. A broken or malformed VPT file fails.

Read VPT cells and their outlines at z2 alongside the instrument DAPI mosaic
at z0. The table still links to all-plane footprints.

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

Boundary and mosaic plane lists set independent output orders. Use unique
nonnegative indices. Keys use decimal indices without leading zeros.
By default mosaics include every recognized layer in numeric order and
the union of their stains. Each chosen layer needs exactly one TIFF per
selected stain. Use distinct, nonblank stain names. Channels follow lexical order.

## Output

### AnnData tables

The table follows count-file row order. `obs_names` and `obs["EntityID"]`
hold exact text IDs. With footprints, `obs["cells_region"]` names
`cell_boundaries` and `EntityID` indexes the corresponding shape.
With slices alone or no geometry the table retains every row unlinked.

- `X` contains genes in count-file column order (`var_names`), including `Blank-01` and `blank-2`.
  Exact `Blank-N` names with a nonnegative decimal integer and no leading zeros,
  such as [`Blank-0`](https://info.vizgen.com/mouse-liver-data) and `Blank-12`,
  appear in `uns["blank_names"]`. Their counts are in `obsm["blank"]`.
  Both count arrays use CSR and share [raw-count precision](../user-guide/spatialdata/tables.md#raw-count-precision).
- `obsm["spatial"]` holds float64 XY centroids in `global` µm.
  `uns["spatialdata_io_positions"]` describes them. `obs` retains `center_x`,
  `center_y`, available morphology and nullable uint64 `fov` and `transcript_count`.
  Available `slide`, `region` and `dataset_id` are categorical.

## Supported layouts

Filenames identify the layout without establishing a software release.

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

### VPT files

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

For either shape product, provide exactly one `<method>_micron_space.parquet`
file, such as [`instanseg_micron_space.parquet`](https://vizgen.github.io/vizgen-postprocessing/analysis_vignettes/segmentation_u2os_new_plugins.html).
Mosaic-space exports are ignored.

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

## Cell boundaries, transcripts and counts

### Cell boundaries

Footprints follow first appearance of each `EntityID`, even when its first
slice is empty. The XY projection preserves holes and disconnected parts.
Different cells can overlap. A cell can be absent from z0.

Plane shapes preserve occupied rows in source order. Each has a unique index,
a possibly repeated `EntityID`, uint64 `ZIndex` and optional nullable float64
`ZLevel` in µm. A stack index gives no physical depth. Unindexed slices
contribute only to footprints.

With a table, footprint owners must match all original cells before filtering.
Slices alone can describe a subset.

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

Events require `gene`, `global_x` and `global_y`. Output `x, y` are in µm.
Gene categories follow the paired count header including controls and unused
features. Keep IDs as exact text. Only `-1` means unassigned.

| Optional field | Output |
| --- | --- |
| `global_z` | Finite float64 stack position `z_raw`, including fractional positions. |
| `cell_id` | Text instance key for current assignments, with `-1` unassigned. Original events alongside VPT cells use `original_cell_id` without an instance key. |
| `fov`, `barcode_id` | Nonnegative uint64 annotations. |
| `transcript_id` | Nonempty text codebook target, which can repeat across events. |

Events keep file order. Unknown genes, malformed rows and invalid assignments
fail during computation or writing. Current assignments are checked against
original table or footprint owners when available. Slice owners alone cannot
establish that population.

### Counts and metadata

Counts and metadata must have the same unique, nonempty IDs. The first count
column holds cell IDs. Every other column is a feature. Metadata requires `EntityID`,
`center_x` and `center_y`. If supplied, `anisotropy` must be at least one.
VPT exports with missing values in that column fail.

:::{dropdown} Check CSV values and Parquet fields

Headers must be unique. Counts and metadata accept quoted multiline records.
Events need one physical line per row matching the header width. The gene
`__UNKNOWN_CATEGORIES__` is reserved for transcript reads.

Counts and unsigned event indices accept decimal or hexadecimal uint64 values
with surrounding spaces or tabs. Fractions, exponents, leading
plus signs, separators and overflow fail. Floats round directly to float64
and can underflow to zero.

Only a literal empty field is missing for metadata `fov` and `transcript_count`.
After trimming spaces and tabs, the reader accepts decimal digits optionally
followed by a point and one or more zeros, such as `12.0`. It converts these
digits directly to uint64. Signs, exponents, hexadecimal, nonzero fractions,
whitespace alone and overflow fail. Values above 2⁵³ retain every digit.

Physical fields must be finite and volume nonnegative. Solidity may exceed one.
Other annotations retain literal text, including empty strings and `NA`.
Source linkage and acquisition columns must agree on every row. `cells_region`
requires footprints. Incompatible names are repaired with a warning.

Boundary Parquet files require `EntityID` (text or integer), `Geometry`
(binary WKB) and `ZIndex` (null or a nonnegative integral value representable
as uint64). `Type` must be `Cell` or `cell`. Only instrument, Cellpose,
Cellpose2 and Watershed files may omit `Type`. Each row supplies a
finite, planar Polygon or MultiPolygon in micrometres. Empty polygons
represent unoccupied slices.
:::

### Import metadata

In `sdata.attrs["spatialdata_io"]["dataset"]`, `source.analysis` identifies
`instrument` or `vpt`. With shapes, `source.segmentation` records `instrument`
or the VPT filename prefix, such as `instanseg`. For identity use `slide_id` and
`region_id`, which default to the resolved region’s parent and directory
names. Their underscore-joined `dataset_id` can be ambiguous.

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

## Convert VPT or instrument data on the command line

Write the VPT cells with z2 outlines and z0 DAPI.

```bash
python -m spatialdata_io merscope --input slide/region --output cli.zarr \
    --elements table --elements cell_boundaries --elements cell_boundary_slices --elements mosaics \
    --vpt-directory vpt --boundary-z-layers 2 --mosaic-z-layers 0 --stains DAPI
```

Read only the unlinked instrument table.

```bash
python -m spatialdata_io merscope --input slide/region --output counts.zarr --elements table
```

## References

- [Vizgen Cellpose2 workflow](https://vizgen.github.io/vizgen-postprocessing/analysis_vignettes/segmentation_heart_dataset_cellpose2.html)
- [Cell metadata schema](https://vizgen.github.io/vizgen-postprocessing/output_data_formats/entity_metadata_format.html)
- [VPT metadata generation](https://github.com/Vizgen/vizgen-postprocessing/blob/43858195547c68d6589e003ab3cc39d3ea2a4dd6/src/vpt/derive_cell_metadata/cell_metadata.py#L75-L107)
- [Geometry schema](https://vizgen.github.io/vizgen-postprocessing/output_data_formats/geometry_file_format.html)
- [Transcript schema](https://vizgen.github.io/vizgen-postprocessing/output_data_formats/detected_transcripts_format.html)
