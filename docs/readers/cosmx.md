# CosMx

{func}`spatialdata_io.cosmx` reads one CosMx Spatial Molecular Imager acquisition.

## Input

For cell expression, put the matching `<prefix>_metadata_file.csv` and
`<prefix>_exprMat_file.csv` in one directory. Start with the table to inspect
counts and cell centres without registering fields of view (FOVs).

## Quick conversion

Choose one method and a new output directory. Keep the input available
until writing finishes.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import cosmx

sdata = cosmx("export", elements=("table",))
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
[Reopen the store](../user-guide/spatialdata/saving.md) or check the
{option}`command options <python -m spatialdata_io cosmx --input>`.

### Inspect the result in Python

Continue with `sdata` from the Python tab.

```python
table = sdata.tables["table"]
print(table.obs[["fov", "cell_ID"]].head())
```

Use the **pair** `(fov, cell_ID)` to identify a cell. The same number can
refer to different cells in different fields.

Choose a [selection](#selecting-elements) that fits your export.

- **Table only** works without a transcript file or an FOV transform.
  Use it for the observed AtoMx 3.10.5 pancreas grid, whose local and global
  centres cannot be related by the supported [registration](#coordinates-and-transformations).
- **Table and events** with `elements=("table", "transcripts")` requires
  `<prefix>_tx_file.csv` and a translation for each FOV, allowing an axis
  reversal shared by all fields. This selection skips images and masks.
- **Default** `cosmx("export")` requires the table and transcripts and includes
  available composites and cell masks. Rasters require positive directions
  on both axes. Supply composites from the same acquisition and masks from
  the segmentation that produced the IDs. Matching grid dimensions and
  label types alone cannot verify the segmentation.

## Output

| Product | SpatialData key | Contents |
| --- | --- | --- |
| `table` | `tables["table"]` | Eager cell-by-target AnnData with pixel centres and optional micrometre positions |
| `transcripts` | `points["transcripts"]` | Lazy XY events in global pixels with a categorical `target` |
| `composite_images` | `images["fov_<n>_composite_image"]` | Lazy CYX image per available FOV, native pixels and dtype |
| `cell_labels` | `labels["fov_<n>_cell_labels"]` | Lazy YX integer mask per available FOV, background zero |

FOV numbers are positive uint64 values. The reader emits the families in
numeric order, so `F002` precedes `F010`. Their keys use `2` and `10`.
Look up stored elements by key because storage can change iteration order.

### AnnData tables

`X` is a canonical SciPy CSR array. Rows follow metadata order and `var_names`
follow matrix target order, including negative probes and system controls.
Retained counts use float32 through 2²⁴ and float64 through 2⁵³. Larger
values fail. The reader parses background counts before removing rows with
`cell_ID` zero. The remaining `(fov, cell_ID)` pairs must be unique and
match the complete metadata population.

- `obs` retains uint64 `fov` and `cell_ID`, metadata annotations and the
  categorical local frame `spatial_pixel_frame`. Observation names use the
  unique literal `cell` when present, otherwise positional strings from `"0"`.
  A `cell_id` annotation identical to `cell` is redundant and omitted.
- `obsm["spatial_pixels"]` and `obsm["spatial_global_pixels"]` contain
  float64 XY centres in local and global pixels. Calibration adds
  `obsm["spatial"]` in micrometres. `uns["spatialdata_io_positions"]`
  describes these coordinates.
- Only a table returned with masks has `obs["region"]` and a SpatialData
  link. Each region names the actual mask, with `cell_ID` as the instance
  key. Every cell-bearing FOV then requires a mask. Additional placed masks
  without cells have no table region. A masks-only read can cover a subset of
  FOVs. The reader checks the maximum ID against each selected mask's dtype
  without reading pixels to establish membership.

## Import metadata

Set `m = sdata.attrs["spatialdata_io"]` after reading the export or reopening
the Zarr store. This [import snapshot](../user-guide/spatialdata/saving.md#inspect-import-metadata)
includes `reader` and `package_version`. The flat files do not establish a
dataset format version.

| Lookup | Meaning |
| --- | --- |
| `m["dataset"]["source"]["file_prefix"]` | Literal CSV prefix of the selected export, whether inferred or supplied. |
| `m["dataset"]["pixel_size_um"]` | Micrometres per global pixel, present only when you supplied the scale. |
| `m["elements"]["transcripts"]["source"]["targets"]` | All target names in count matrix column order, including controls and unused targets. Present whenever the result includes transcripts, even with no events or no table. |

Use the [transformations](#coordinates-and-transformations) on each image
and mask for its local and global mappings, including the Y reflection.

## Supported layouts

Look for matching filename prefixes and check the position columns.
These files have no reliable producer version field. The same filename
pattern can represent different coordinate conventions.

```text
export/
├── <prefix>_metadata_file.csv
├── <prefix>_exprMat_file.csv
├── <prefix>_tx_file.csv
├── <prefix>_fov_positions_file.csv
├── CellComposite/<name>_F002.png
└── CellLabels/<name>_F002.tif
```

| Observed export | How to recognize it | Supported products with these coordinates |
| --- | --- | --- |
| 2021 flat files | Positive axes and `fov,x_px,y_px` | Counts, events, composites and masks |
| AtoMx flat files | Reversed Y, vendor `cell`, stage-only `FOV,X_mm,Y_mm` | Counts and, where a signed translation holds, events |

Each CSV may independently use `.csv.gz`. Both spellings for a selected
file are ambiguous. Composite suffixes are `.jpg`, `.jpeg`, `.png`, `.tif`
and `.tiff`. Masks require `.tif` or `.tiff`. Raster directories ignore
dotfiles and reject unexpected entries or repeated FOVs such as `F2` and
`F002`. The reader skips other directories, overlays and polygons.

## Selecting elements

With `elements="all"`, discover the count matrix, events, composites and masks for
the selected acquisition. Metadata remains required. Events need count axes. A
table links to masks when both are present.

An explicit nonempty sequence replaces the defaults. Every requested product
is required. Each selected raster family must contain at least one file.
The output includes every available FOV in that family. Repeating a selector,
passing a bare string or using an unknown product raises an error.

| Selection | Default | Required inputs beyond common metadata |
| --- | --- | --- |
| `table` | Required | All metadata annotations and full counts |
| `transcripts` | Required | Transcript CSV, matrix header and both matrix key columns, optional metadata `cell` |
| `composite_images` | When present | `CellComposite/` |
| `cell_labels` | When present | `CellLabels/` |

Points and rasters use the FOV positions file when present. A present empty
`CellLabels/` is invalid in the default workflow. An empty `CellComposite/`
is allowed by default. A table alone skips registration and the positions
file. Raster-only reads skip the count matrix. Nondefault `scale_factors`
or `chunks` require a raster.

By default the sole metadata filename determines the prefix. Use `file_prefix`
to select a literal prefix, including spaces, without path separators or NUL.
If another recognized prefix shares the root, even a partial export makes
the unscoped raster directories ambiguous. Select only flat-file products
or stage one acquisition per root.

For a positive-axis export called `Lung 5` with a mask for every cell-bearing
FOV, write the table and linked masks to a new store. The first row shows
which mask to open and which integer value identifies that cell.

```python
from spatialdata_io import cosmx

sdata = cosmx("export", elements=("table", "cell_labels"), file_prefix="Lung 5")
first = sdata.tables["table"].obs.iloc[0]
mask = sdata.labels[first["region"]]
print(first["region"], first["cell_ID"])
sdata.write("python-cells.zarr")
```

## Coordinates and transformations

The local frame is `fov_<n>_pixels`. On the observed raster convention, the
native pixel centre `(c + 0.5, r + 0.5)` maps to local XY `(c, H - r)` for
an image of height `H`. The transform carries the reflection. The reader
keeps the original raster rows.

For registered products, every metadata centre constrains a signed translation
`global = ±local + offset` per axis. The reader intersects printed rounding
intervals with a float64 round-off allowance. One dataset-wide sign must
work for each axis. A single cell can use signs established by other FOVs.
Ambiguity, inconsistent evidence and nonfinite transforms fail. Reversed axes
are supported for points. The raster convention requires two positive signs.

A positions header needs exactly one `fov` or `FOV` field and at least one
complete XY pair. It may have one pixel pair (`x_px,y_px` or
`x_global_px,y_global_px`) and one stage pair (`X_mm,Y_mm` or
`x_global_mm,y_global_mm`). Stage-only rows are unused. Positive, unique
pixel-position FOVs supply origins on positive axes. The printed origin is
kept if feasible, otherwise the midpoint of the intersection is used.
With both signs positive, these origins can place FOVs without cells.
Each raster needs a placement.

Without calibration the common frame is `global_pixels`. Supply a positive
finite `pixel_size_um` from acquisition evidence to map global pixels to
`global` in micrometres. Stage columns and image metadata do not establish
a scale. Points retain source global XY values, with an identity or scale
transform and inverse maps to each placed FOV. Local event XY remains
annotation data. The reader neither fits placements from events nor tests
a per-event residual threshold.

## Format-specific behavior

### Cells and features

Required metadata fields are `fov`, `cell_ID`, `CenterX_local_px`,
`CenterY_local_px`, `CenterX_global_px` and `CenterY_global_px`.
At least one cell with positive keys is required. Populated `slide_ID`
must agree across the acquisition and `cellSegmentationSetId` within
each FOV. Only an empty string counts as undeclared. `NA`, leading zeros
and whitespace remain literal. Missing declarations cannot prove ownership.

For tables, `Area`, `Area.um2`, `AspectRatio`, `Width` and `Height` must
be nonnegative. They and `Mean.<suffix>` and `Max.<suffix>` with a nonempty
suffix are nullable finite float64. Empty fields and `NA` denote missing
numeric annotations. Other text stays literal. NUL in published cell text
is invalid. The reader rejects input `region` and `spatial_pixel_frame`
and warns when repairing other incompatible names, including case collisions.

The supported wide matrix has `fov` and `cell_ID` anywhere in the header.
All remaining columns must be targets. Known annotations are rejected,
including the centre and numeric fields above, `cell`, `cell_id`, `slide_ID`,
`cellSegmentationSetId`, `cellSegmentationSetName`, `Run_Tissue_name` and
`Panel`. These checks are case-sensitive. Remove extra annotations before
reading. Without an independent panel an unfamiliar annotation may be
indistinguishable from a target.

### Events

Each record needs `fov`, `cell_ID`, `target`, `x_global_px`, `y_global_px`,
`x_local_px` and `y_local_px`. Output XY and local coordinates are float64.
Optional `z` becomes signed int64 `z_raw`. `CellComp` and `cell` retain
literal text. Other event fields are skipped. Rows retain file order,
including coincident events. Row numbers can change between reads.

Positive assignments require an exact `(fov, cell_ID)` match. If both files
supply `cell`, the literal values must also match. Transcript-only `cell`
values are opaque. An unassigned event (`cell_ID` zero) may occur in an
unplaced FOV and receives no invented local frame. FOVs must still be positive.
Event values are checked during computation or writing.

The categorical `target` uses the full matrix vocabulary, including unused
features. The feature name `__UNKNOWN_CATEGORIES__` is reserved for
transcript reads. A wholly empty points element retains categories in memory.
After a Parquet round trip its unused categories may be lost. Use the
[import metadata](#import-metadata) to recover the full vocabulary.
Empty points have no defined spatial extent.

### CSV grammar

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

## Performance and memory

Cell metadata and selected counts are loaded into memory. Each matrix record
must fit in 1 MiB. Allow space for parsing wide rows as well as the final
sparse array. A transcript-only read still scans the two matrix ID columns
to match cells, skipping expression values.

Events and pixels load on demand. Keep their files available until computing
or writing finishes. Gzip members must be nonempty and end at a newline. Accessing a
later member requires decoding earlier ones. For a single gzip stream, allow
enough memory for the entire decoded event table.

TIFF reads select the full-resolution level of a single series. RGB(A)
samples use `r,g,b` and optional `a`. Other channels use OME names or IDs
when available, otherwise positions. Extra axes must be singleton. Images
and masks for the same FOV must share their YX grid. TIFF crops read the
necessary tiles or strips. PNG and JPEG decode a whole frame per selection.
The default `chunks=(1, 1024, 1024)` applies spatial sizes to masks.
`scale_factors="auto"` sizes generated pyramids from the chunks.
Use `scale_factors=()` for a single scale. Look up cell IDs on the
[native mask](../user-guide/spatialdata/rasters.md#select-the-base-array), where small objects
remain visible.

## CLI examples

The matching linked-cell conversion uses one `--elements` option per product.

```bash
python -m spatialdata_io cosmx -i export -o cli-cells.zarr \
    --elements table --elements cell_labels --file-prefix "Lung 5"
```

The default `path_policy="strict"` keeps resolved inputs inside the export.
Use `--path-policy relaxed` for externally staged symlinks. The logical name
determines compression and image encoding. A failed write exits nonzero and
can leave a partial store.

## References

- [Bruker spatial informatics hub](https://brukerspatialbiology.com/resources/spatial-informatics-hub/)
- [CosMx flat-file comparison](https://nanostring-biostats.github.io/CosMx-Analysis-Scratch-Space/posts/flat-file-exports/flat-files-compare.html)
- [AtoMx flat-file exporter](https://github.com/Nanostring-Biostats/CosMxDACustomModules/blob/b261ae49c0aa990acd388545981f4e6e13fcb7c1/flatFileExport/AtoMx_v1.3.2/flatFileExport.R#L317-L395)
- [Human brain release and coordinate conventions](https://www.brukerspatialbiology.com/wp-content/uploads/2023/09/SMI-ReadMe-BETA_humanBrainRelease.html)
