# CosMx

{func}`spatialdata_io.cosmx` reads one CosMx Spatial Molecular Imager acquisition.

## Input

Pass the directory containing one acquisition’s `<prefix>_metadata_file.csv`
and `<prefix>_exprMat_file.csv`. Start with the table alone to inspect counts
and centres without registering fields of view (FOVs). The default also
requires transcripts and loads available images and masks.

## Quick conversion

Choose one method and a new output directory.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import cosmx

sdata = cosmx(
    "export",
    elements=("table",),
)
sdata.write("sample.zarr")
```
:::
:::{tab-item} Command line
:sync: cli

```bash
python -m spatialdata_io cosmx -i export -o sample.zarr \
    --elements table
```
:::
::::

This writes only `table`, including the cell centres.
See the {option}`command options <python -m spatialdata_io cosmx --input>`.

### Inspect the result in Python

After a CLI conversion, [reopen the store](../user-guide/spatialdata/saving.md#reopen-the-store) as `sdata`.

```python
table = sdata.tables["table"]
print(table.obs[["fov", "cell_ID"]].head())
```

Use the **pair** `(fov, cell_ID)` to identify a cell. The same number can
refer to different cells in different fields.

## Selecting elements

Every selection needs metadata. Choose products according to the
[registration](#coordinates-and-transformations) your export supports.

| Selector | Default | Additional files | Local to global registration |
| --- | --- | --- | --- |
| `table` | Required | `_exprMat_file.csv` | None for table alone |
| `transcripts` | Required | `_tx_file.csv`, matrix header and cell IDs | Translation per FOV with optional axis reversals shared by all fields |
| `composite_images` | When present | `CellComposite/` | Positive directions on both axes |
| `cell_labels` | When present | `CellLabels/` | Positive directions on both axes |

Use `elements=("table", "transcripts")` for reversed Y in AtoMx exports
where a signed translation holds. For the observed AtoMx 3.10.5 pancreas
grid, only the table works. The 2021 positive-axis export supports all four products.

[Explicit selections](../user-guide/spatialdata/selection.md) require every listed product.
`elements="all"` discovers products for one prefix and requires their dependencies.
Each requested raster family includes every available FOV. A table with masks
needs a mask for every cell-bearing FOV. A masks-only read can cover fewer FOVs.

For a positive-axis export called `Lung 5`, identify the first cell’s mask
and expected label value.

```python
from spatialdata_io import cosmx

sdata = cosmx("export", elements=("table", "cell_labels"), file_prefix="Lung 5")
first = sdata.tables["table"].obs.iloc[0]
mask = sdata.labels[first["region"]]
print(first["region"], first["cell_ID"])
sdata.write("python-cells.zarr")
```

Use the same acquisition and segmentation for counts and masks. The reader
checks whether IDs fit the mask dtype. Verify membership on the
[native mask](../user-guide/spatialdata/rasters.md#select-the-base-array) before analysis.

## Output

| Product | SpatialData key | Contents |
| --- | --- | --- |
| `table` | `tables["table"]` | Eager cell-by-target AnnData with pixel centres and optional micrometre positions |
| `transcripts` | `points["transcripts"]` | Lazy XY events in global pixels with a categorical `target` |
| `composite_images` | `images["fov_<n>_composite_image"]` | Lazy CYX image per available FOV, native pixels and dtype |
| `cell_labels` | `labels["fov_<n>_cell_labels"]` | Lazy YX integer mask per available FOV, background zero |

FOV keys use positive decimal numbers in numeric order (`F002` becomes `2`).
Look up stored elements by key because storage can change iteration order.

### AnnData tables

- `X` stores [raw counts](../user-guide/spatialdata/tables.md#raw-count-precision)
  as a CSR array in metadata row order and matrix target order, controls included.
  After excluding background (`cell_ID=0`), counts and metadata must have the same unique cell pairs.
- `obs` retains annotations, uint64 `fov` and `cell_ID`, and the categorical
  `spatial_pixel_frame`. Observation names use unique vendor `cell` values
  when available, otherwise row numbers from `"0"`.
- `obsm["spatial_pixels"]` and `obsm["spatial_global_pixels"]` hold float64 XY
  centres in local and global pixels. Calibration adds `obsm["spatial"]` in µm.
- Only a table with masks links `obs["region"]` to each mask by `cell_ID`.
  FOVs without cells have no table region.

## Supported layouts

```text
export/
├── <prefix>_metadata_file.csv
├── <prefix>_exprMat_file.csv
├── <prefix>_tx_file.csv
├── <prefix>_fov_positions_file.csv
├── CellComposite/<name>_F002.png
└── CellLabels/<name>_F002.tif
```

Each CSV can be plain or gzip compressed (`.csv.gz`). Keep one spelling per file.
Use `file_prefix` to choose among metadata prefixes. Raster directories belong to
the whole export, so stage just one acquisition per root when reading rasters.

Composites accept JPEG, PNG and TIFF. Masks require TIFF. Each directory
allows one file per FOV and ignores dotfiles. By default an empty
`CellComposite/` is allowed and an empty `CellLabels/` fails.

## Coordinates and transformations

The common frame is `global_pixels`. Set `pixel_size_um` to the known positive
micrometres per global pixel to map to `global` in µm. Stage coordinates and
image metadata cannot establish that scale.

In `fov_<n>_pixels`, raster row `r`, column `c` maps from pixel centre
`(c + 0.5, r + 0.5)` to `(c, H - r)` for height `H`. The transform reflects Y
and preserves the stored rows. Each FOV needs a placement.

Points keep global pixel XY with inverse maps to placed FOVs. The reader
uses metadata centres and available pixel origins for registration. Table-only
reads skip registration and the positions file.

:::{dropdown} Check FOV positions after a registration error

Each axis must satisfy `global = ±local + offset` for all centres in a field,
allowing for printed precision. The sign must be unambiguous across the
acquisition. A single-cell field can inherit it. Pixel origins constrain positive
axes and can place empty fields when both signs are positive.

A positions header needs exactly one `fov` or `FOV` field and at least one
complete XY pair. It may have one pixel pair (`x_px,y_px` or
`x_global_px,y_global_px`) and one stage pair (`X_mm,Y_mm` or
`x_global_mm,y_global_mm`). Stage-only rows are unused.
Pixel origins need unique, positive FOV numbers.
:::

## Transcript and cell records

### Events

Each record needs `fov`, `cell_ID`, `target` and both XY pairs. Global
`x_global_px, y_global_px` become `x, y` and local `x_local_px, y_local_px`
become `x_local, y_local` (float64). Optional `z` becomes signed int64 `z_raw`.
`CellComp` and `cell` retain literal text. Coincident events keep file order.

Assigned events must match the metadata cell pair and any shared `cell` value.
Unassigned events (`cell_ID=0`) can occur in unplaced FOVs. Every `target`
must occur in the matrix header. Bad rows fail on computation or writing.

### Cells and features

Required metadata fields are `fov`, `cell_ID`, `CenterX_local_px`,
`CenterY_local_px`, `CenterX_global_px` and `CenterY_global_px`.
The matrix needs `fov` and `cell_ID` in any order. Keep only targets in
the other columns. Unfamiliar annotations can be mistaken for expression.

### CSV grammar

:::{dropdown} Check annotations and CSV values

Use positive FOVs and at least one cell with positive keys. Populated
`slide_ID` must agree across the acquisition and `cellSegmentationSetId`
within each field. Only empty text means undeclared. The table omits
`cell_id` when identical to `cell`.

For tables, `Area`, `Area.um2`, `AspectRatio`, `Width` and `Height` must
be nonnegative. They and `Mean.<suffix>` and `Max.<suffix>` with a nonempty
suffix are nullable finite float64. Empty fields and `NA` denote missing
numeric annotations. Other text stays literal. NUL in published cell text
is invalid. The reader rejects input `region` and `spatial_pixel_frame`
and warns when repairing other incompatible names, including case collisions.

Known matrix annotations are rejected, including centre and numeric fields,
`cell`, `cell_id`, `slide_ID`, `cellSegmentationSetId`, `cellSegmentationSetName`,
`Run_Tissue_name` and `Panel`. The transcript target `__UNKNOWN_CATEGORIES__` is reserved.

Headers require unique, nonempty names without NUL. Records must match the
full header width, including unused columns. Tables allow quoted newlines.
Events need one physical line per record, paired quotes and LF or CRLF
line endings. A UTF-8 BOM is removed only at the start of the header.

IDs and counts are unsigned 64-bit integers. Integers allow hexadecimal and
surrounding spaces or tabs. Decimal points, exponents, leading plus signs
and separators are invalid integer spellings. Signed hexadecimal `z` wraps
in two's complement, so `0xffffffffffffffff` means -1. Float fields round
directly to float64 and must be finite. Centres and pixel origins retain
decimal spelling to compute a finite, positive rounding half-width, even
for a printed zero.
:::

## Import metadata

In `sdata.attrs["spatialdata_io"]`, `dataset.source.file_prefix` identifies
the export and `dataset.pixel_size_um` records any supplied scale. The files
do not establish a format version. Use `elements.transcripts.source.targets`
to recover all categories in matrix order after reopening empty points.
Table positions are described in `uns["spatialdata_io_positions"]`.

## Performance and memory

Cell metadata and selected counts are loaded into memory. Each matrix record
must fit in 1 MiB. Allow space for parsing wide rows as well as the final
sparse array. A transcript-only read still scans the two matrix ID columns
to match cells, skipping expression values.

Events and pixels load on demand. Keep their files available until computing
or writing finishes. Gzip members must be nonempty and end at a newline. Accessing a
later member requires decoding earlier ones. For a single gzip stream, allow
enough memory for the entire decoded event table.

TIFF reads use the full-resolution grid of a single series. Extra axes must
be singleton. RGB(A) uses `r,g,b` and optional `a`. Other channels use OME names,
IDs or positions. Images and masks for one FOV must share their YX grid.
TIFF crops need the intersecting tiles or strips. PNG and JPEG decode whole
frames. Custom [chunks or pyramids](../user-guide/spatialdata/rasters.md) require a raster.

## Link cells on the command line

The matching linked-cell conversion uses one `--elements` option per product.

```bash
python -m spatialdata_io cosmx -i export -o cli-cells.zarr \
    --elements table --elements cell_labels --file-prefix "Lung 5"
```

For externally staged symlinks use [`--path-policy relaxed`](../user-guide/spatialdata/paths.md).
Logical filenames determine compression and encoding.

## References

- [Bruker spatial informatics hub](https://brukerspatialbiology.com/resources/spatial-informatics-hub/)
- [CosMx flat-file comparison](https://nanostring-biostats.github.io/CosMx-Analysis-Scratch-Space/posts/flat-file-exports/flat-files-compare.html)
- [AtoMx flat-file exporter](https://github.com/Nanostring-Biostats/CosMxDACustomModules/blob/b261ae49c0aa990acd388545981f4e6e13fcb7c1/flatFileExport/AtoMx_v1.3.2/flatFileExport.R#L317-L395)
- [Human brain release and coordinate conventions](https://www.brukerspatialbiology.com/wp-content/uploads/2023/09/SMI-ReadMe-BETA_humanBrainRelease.html)
