# MERSCOPE

{func}`spatialdata_io.merscope` reads Vizgen instrument output and the Cellpose, Cellpose2 or Watershed output layouts of the Vizgen Post-processing Tool (VPT). It returns mosaics, transcript points, cell footprints, optional plane-specific outlines and a sparse expression table. Use the directory layout below to identify the export.

## Input

Pass one Vizgen region directory. A full instrument read uses
`cell_by_gene.csv`, `cell_metadata.csv`, `cell_boundaries.parquet`,
`detected_transcripts.csv` and the mosaics in `images/`. For a replacement
analysis, also set `vpt_directory`. See [Instrument layout](#instrument-layout)
and [VPT layouts](#vpt-layouts-and-transcript-provenance).

```python
from spatialdata_io import merscope

sdata = merscope("slide/region", z_layers=(0,))
table = sdata.tables["table"]
first_gene_counts = table[:, :1].X
```

## Output

Images, transcripts, footprints and the table are enabled by default. Use
`include_images`, `include_transcripts`, `include_cell_boundaries` and
`include_table` to skip individual products. Use `polygon_z_layers` to add
source outlines from selected planes.

Output names start with `<slide>_<region>`, taken from the region directory
and its parent. Use `slide_name` and `region_name` to override them. Invalid
characters in a derived name become underscores with a warning.

| Element | Contract |
| --- | --- |
| `images["<slide>_<region>_z<index>"]` | Lazy `(c, y, x)` mosaic with source pixel dtype, lexical stain channels and source spatial shape. |
| `points["<slide>_<region>_transcripts"]` | Lazy projected XY transcript events. |
| `shapes["<slide>_<region>_polygons"]` | Eager XY cell footprints indexed by the exact text `EntityID`, with a categorical geometry representation. |
| `shapes["<slide>_<region>_polygons_z<index>"]` | Eager source outlines from one requested plane, with exact text `EntityID`, uint64 `ZIndex`, and nullable float64 `ZLevel` in micrometres when supplied. |
| `tables["table"]` | Eager owned sparse expression, sparse control measurements and aligned cell annotations. |

### AnnData tables

The table's rows keep the count-file order and original text cell IDs.
`var_names` hold gene names in source order.

- `X` is a finite CSR array. Only names matching `Blank-[1-9][0-9]*` exactly
  are blank controls. Their measurements are in sparse `obsm["blank"]` with
  names in `uns["blank_names"]` in source order. Genes and blanks share one
  dtype. [Raw-count precision](../user/tables.md#raw-count-precision)
- `obsm["spatial"]` holds the vendor XY centroids in `global` micrometres.
  `uns["spatialdata_io_positions"]` describes the positions. Table rows also
  carry categorical `region`, `slide` and `dataset_id`.
- `obs["EntityID"]` holds the exact text cell ID. With footprints,
  `obs["cells_region"]` names the polygon element and `EntityID` selects the
  footprint. With only plane shapes or with geometry disabled, the table is
  unlinked and retains every count row. Source fields with these reserved
  names must agree with the returned values.
- Source `obs` fields include `center_x` and `center_y`, optional morphology
  annotations such as `volume` and `solidity`, and nullable uint64 `fov` and
  `transcript_count` when supplied. Unsupported annotation names are sanitized
  with a warning.

## Instrument layout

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

All four product flags default to `True`. A table-only read needs the count
and metadata CSVs. Boundary-only reads need just the Parquet file. Transcripts
also need a count header for their feature vocabulary. Mosaics use the transform
when available. Selecting no products returns an empty SpatialData object with
provenance.

`z_layers=None` reads every mosaic layer in ascending order. A sequence such
as `(2, 0)` selects layers in that order. Use `stains=("DAPI",)` to read just
the DAPI channel. By default the channel set comprises all stains on the
selected layers. Files on other layers are skipped. Each selected layer must have a grayscale plane for every
requested stain. These planes share shape and dtype, and channels are ordered
by stain name.

## VPT layouts and transcript provenance

Set `vpt_directory` to the replacement analysis directory for tables, boundaries or transcripts. An images-only read uses just the instrument region. Relative paths resolve against the instrument region root; absolute paths may be outside that root. Discovered artifacts, including symlink targets, must remain within their owning instrument or analysis directory unless `path_policy="relaxed"` ([Dataset paths and symlinks](../user/paths.md)).

```text
region/
├── detected_transcripts.csv          # original instrument events
├── cell_by_gene.csv                  # original event vocabulary
├── images/                           # original mosaics and calibration
└── vpt/
    ├── cell_by_gene.csv              # replacement cell counts
    ├── cell_metadata.csv             # replacement cell metadata
    ├── cellpose_micron_space.parquet # Cellpose layout
    └── detected_transcripts.csv      # optional reassigned events
```

The [Vizgen Cellpose2 workflow](https://vizgen.github.io/vizgen-postprocessing/analysis_vignettes/segmentation_heart_dataset_cellpose2.html) uses `cellpose2_micron_space.parquet` in the same directory. VPT can also write mosaic-pixel boundaries for the same cells. The reader selects only the micron-space file and raises if several supported micron-space segmentations are present.

The Watershed layout uses the same instrument root and this analysis directory:

```text
region/
└── vpt/
    ├── cell_by_gene.csv
    ├── cell_metadata.csv
    ├── watershed_micron_space.parquet
    └── detected_transcripts.csv      # optional reassigned events
```

Choose one supported segmentation in the replacement directory. When it contains
its own transcript CSV, those are the reassigned events and their feature
vocabulary comes from the VPT count header. Otherwise the reader uses the
original instrument events and their original count header. In that case the
assignment column becomes `original_cell_id`, since its values describe the old
segmentation. Reassigned and instrument-only events use `cell_id`. The unassigned
sentinel is `-1`.

## Count and metadata input reference

| Input | Required fields and values |
| --- | --- |
| `cell_by_gene.csv` | First field is the cell identifier. The remaining, uniquely named fields are nonnegative uint64 counts in source feature order. Each count record must fit in a 1 MiB text block. |
| `cell_metadata.csv` | Named `EntityID`, `center_x`, `center_y` columns in any order. Cell IDs must match the count population exactly. Physical fields use finite float64 values and volume must be nonnegative. Extra annotations remain text, including empty strings and literal `NA`. |

IDs retain their exact text across table rows, geometry indexes and transcript
assignments. Count row order is preserved. Integer fields accept hexadecimal
and surrounding spaces or tabs. They reject decimal fractions, exponents,
leading plus signs, separators and overflow. Floats round directly to float64
and may underflow to zero. Two optional metadata fields, `fov` and
`transcript_count`, accept empty entries or a nonnegative integer as decoded
in float64, including values VPT writes as `12.0`. They become nullable uint64,
so a large decimal value can round **before** conversion to integer.
[Vizgen metadata schema](https://vizgen.github.io/vizgen-postprocessing/output_data_formats/entity_metadata_format.html)

## Cell boundaries and coordinates

Boundary Parquet files require `EntityID` (text or integer), `Geometry` (binary
WKB) and `ZIndex` (null or a nonnegative integral value representable as
uint64). An optional `Type` must contain `Cell` or `cell`. Each row supplies a
finite, planar Polygon or MultiPolygon in micrometres. An empty Polygon or
MultiPolygon records zero occupancy and contributes no geometry.
[Vizgen geometry schema](https://vizgen.github.io/vizgen-postprocessing/output_data_formats/geometry_file_format.html)

Footprints project **all occupied** slices onto XY, independently of the image
layers selected. Cells retain their first-appearance order in the source, even
when their first slice is empty. A cell can be absent from z0, and different
cells' footprints can overlap after projection. Use the source outlines when
working with a specific mosaic plane or matching transcripts to the slices at
their own `z_raw`.

`polygon_z_layers` accepts a sequence of unique nonnegative uint64 indices in
output order. The empty sequence requests no planes. Use
`polygon_z_layers=(2,)` to return the z=2 outlines, with a unique row index and
original source row order for occupied slices. Several rows can share an
`EntityID` on a plane. An occupied row with a null `ZIndex` contributes to the
footprint but belongs to no plane. When present, `ZLevel` supplies the source
height in micrometres and can be null.
An absent requested plane raises an error listing the available indices.
Set `include_cell_boundaries=False` to read only the requested source planes.

| `invalid_geometries` | Footprints | Plane shapes |
| --- | --- | --- |
| `"keep"` (default) | Retain every source component for cells with an invalid slice and mark them `source_components`. Valid cells use `union_footprint`. | Retain every source polygon with its vertices and holes. |
| `"raise"` | Report affected cell IDs across all planes. | Report invalid slice rows by cell ID on the requested planes. |
| `"drop"` | Remove each affected cell and its table row, including blank measurements. Transcripts retain their original assignments. | Remove invalid slice rows only. |

```{warning}
With `invalid_geometries="keep"`, overlapping source components can double-count area.
```

Missing or malformed geometry in a selected row, a failed union of valid
slices, or dropping every geometry in a requested element raises an error.
Each returned footprint needs at least one occupied slice across all Z layers.
Each requested polygon plane needs at least one occupied slice on that plane.
Plane-only reads select rows before decoding them.

Vectors and table centroids use `global` in micrometres. Mosaics map into
that frame using the **inverse** of the vendor's micron-to-mosaic affine. The
file contains three whitespace-separated rows of three finite coefficients
forming an invertible homogeneous matrix. For example:

```text
2  0.25  10
0  3     -7
0  0      1
```

This maps (2, 2) µm to mosaic pixel (14.5, −1). The image transform maps that
pixel back to (2, 2) µm. Pixel data retain their original values. Without the
transform, images stay in `mosaic_pixels` and the vectors remain in `global`.

## Transcripts

The transcript CSV requires `gene`, `global_x` and `global_y`. XY is float64 in
micrometres. The categorical `gene` column follows the full count header,
including controls and zero-count features.

| Optional field | Output |
| --- | --- |
| `global_z` | Float64 `z_raw` stack position. The reader preserves the source index and does not apply acquisition-specific Z calibration. |
| `cell_id` | Current or original cell assignment, according to the source of the events. |
| `fov`, `barcode_id` | Nonnegative uint64 annotations. |
| `transcript_id` | Text codebook target, which can repeat across events. |

The reader omits the unnamed source index and local pixel XY. Transcript rows
keep file order and have unique integer labels within the points element.
The labels depend on CSV partitioning. Each CSV record must occupy one physical
line and match the header width. Quoted commas and doubled quotes are supported.
Malformed data, unknown genes or invalid current assignments raise when the
affected partition is computed. Current assignments are checked against the
complete cell population when a table or boundaries supply one.
[Vizgen transcript schema](https://vizgen.github.io/vizgen-postprocessing/output_data_formats/detected_transcripts_format.html)

Tables and boundaries are eager. Keep the transcript CSV and TIFFs in place
until computing or writing the lazy points and mosaics. For image chunk sizes
and pyramids, see [raster options](../user/rasters.md).

## Python and command line

```python
from spatialdata_io import merscope

sdata = merscope(
    "slide/region",
    vpt_directory="vpt",
    z_layers=(2, 0),
    polygon_z_layers=(2,),
    scale_factors=(2, 2),
)
sdata.write("sample.zarr")
```

The CLI mirrors the reader, with repeatable layer, pyramid and chunk options:

```bash
python -m spatialdata_io merscope --input slide/region --output sample.zarr \
  --vpt-directory vpt --z-layers 2 --z-layers 0 --polygon-z-layer 2 \
  --scale-factors 2 --scale-factors 2

python -m spatialdata_io merscope --input slide/region --output counts.zarr \
  --no-include-images --no-include-transcripts --no-include-cell-boundaries
```
