# CosMx

{func}`spatialdata_io.cosmx` reads a CosMx Spatial Molecular Imager flat-file export. It returns one count table, the FOV composite images and cell labels, and one lazy transcript points element. The 2021 flat-file release and AtoMx flat-file exports are recognized by their columns; no version label is inferred.

## Input

Pass the directory containing a matching `*_exprMat_file.csv` and
`*_metadata_file.csv`. The default transcript read also needs
`*_tx_file.csv`. Files may be gzip-compressed. Composite images and masks
come from `CellComposite/` and `CellLabels/` when available.
See [Export layout](#export-layout).

```python
from spatialdata_io import cosmx

sdata = cosmx("export")
table = sdata.tables["table"]
cells_in_fov_1 = table[table.obs["fov"] == 1]
```

## Output

| Element | When returned |
| --- | --- |
| `tables["table"]` | Always. One sparse cell-by-feature expression table for the acquisition. |
| `images["<fov>_image"]` | With available composites and `include_images=True` (default). |
| `labels["<fov>_labels"]` | With available cell masks and `include_labels=True` (default). |
| `points["<dataset_id>_transcripts"]` | With `include_transcripts=True` (default). Lazy molecule records. |

### AnnData tables

`X` holds eager CSR counts, with cells in metadata order. `var_names` gives
the original count-file feature names in source order, including negative
probes and system controls. Rows with `cell_ID=0` represent background and
are omitted.

| AnnData field | Contents |
| --- | --- |
| `obs_names` | Vendor `cell` IDs when supplied (AtoMx), otherwise row positions `"0"`, `"1"`, … |
| `obs["fov"]`, `obs["cell_ID"]` | Exact uint64 FOV and cell IDs. Use both to identify a cell within the acquisition. |
| `obs["region"]` | Target label image `<fov>_labels` when masks are included. `cell_ID` gives the label value. With no masks the table is unlinked. |
| `obs` columns `Area`, `Area.um2`, `AspectRatio`, `Width`, `Height`, `Mean.*`, `Max.*` | Vendor morphology and intensity columns, when present. Float64 with empty fields and `NA` as missing values. |

Other metadata stays exact text. An AtoMx `cell_id` column that copies `cell`
is dropped. Independent values remain annotations. With uint64 cell IDs,
concatenating with a table that uses int64 instance IDs would promote the IDs
to float64, which SpatialData rejects.

Cell positions use these keys.

| Key | Content | Unit | Frame |
| --- | --- | --- | --- |
| `obsm["spatial_pixels"]` | local cell centres | pixel | the cell's FOV frame `fov_<fov>_pixels`, per row in categorical `obs["spatial_pixel_frame"]` (categories in FOV order) |
| `obsm["spatial_global_pixels"]` | global cell centres | pixel | `global_pixels` |
| `obsm["spatial"]` (only with `pixel_size_um`) | global cell centres | micrometre | `global` |

`uns["spatialdata_io_positions"]` declares these units, positions and frames.

When masks are returned, every FOV containing cells must have labels. The
reader checks that cell IDs fit their own FOV's label dtype and leaves mask
pixels lazy.

## Export layout

```text
export/
├── <prefix>_exprMat_file.csv
├── <prefix>_metadata_file.csv
├── <prefix>_fov_positions_file.csv      # optional
├── <prefix>_tx_file.csv                 # required with include_transcripts=True
├── CellComposite/<any>_F<fov>.jpg       # optional; .jpeg, .png, .tif or .tiff
└── CellLabels/<any>_F<fov>.tif          # optional; .tiff
```

Every flat file may instead be gzip-compressed (`.csv.gz`); one artifact cannot exist in both spellings. The discovered name determines CSV compression and the composite image format, including when an in-root symlink resolves to a differently named file. FOV numbers come from the `_F<number>` raster suffix, range from 1 through `2**64 - 1`, and are ordered numerically; leading zeros are permitted. Polygon, overlay, compartment and morphology files are not read.

A selected empty `CellLabels` directory, including one containing only
dotfiles, fails during discovery. An empty optional `CellComposite` directory
is allowed.

## File prefix and element names

`file_prefix` selects the flat files. It defaults to the prefix of the only `*_exprMat_file` file. A prefix may contain any character except path separators and NUL, including spaces, as some vendor exports do.

`include_images` and `include_labels` independently select the available FOV composites and cell masks. Both default to `True`. The raster directories belong to a single acquisition. FOV numbers and cell IDs can repeat in another acquisition, and the raster filenames do not reliably identify the matching CSV prefix. To include rasters, pass a directory containing one acquisition. To read flat files from a mixed directory, select their prefix and omit the rasters.

`dataset_id` only names the transcripts element `<dataset_id>_transcripts`; image, label and table names do not use it. An explicit value must be a valid SpatialData element name and is checked before any file is read. By default it is the file prefix, with every character SpatialData does not accept replaced by `_` and one warning:

```python
from spatialdata_io import cosmx

# Files "Lung 5_exprMat_file.csv", ...: warns and names the points "Lung_5_transcripts".
sdata = cosmx("export")

# Read counts and transcripts from one acquisition in a shared directory.
sdata = cosmx("exports", file_prefix="Lung 5", dataset_id="lung5", include_images=False, include_labels=False)
```

## Coordinates

`global` always means micrometres. Without `pixel_size_um` no element is placed in `global`; the export's global pixel frame is `global_pixels` instead.

| Element | Without `pixel_size_um` | With `pixel_size_um` |
| --- | --- | --- |
| `images["<fov>_image"]` | `fov_<fov>_pixels`, `global_pixels` | `fov_<fov>_pixels`, `global` |
| `labels["<fov>_labels"]` | `fov_<fov>_pixels`, `global_pixels` | `fov_<fov>_pixels`, `global` |
| `points["<dataset_id>_transcripts"]` | `global_pixels` (identity), local frames of placed FOVs | `global` (scale), local frames of placed FOVs |

The `fov_<fov>_pixels` systems (for example `fov_2_pixels`) are each FOV's local pixel frame. CosMx local coordinates are pixel indices with a reversed vertical axis: the raster pixel at row `r` and column `c` of an `H`-row FOV has local coordinates `(c, H - r)`. Raster pixels are returned exactly as stored; the reflection is part of each raster's transformation.

For each FOV, the local-to-global map is a translation on each axis, with
a possible axis reversal. The reader derives placement from cell positions
and any pixel FOV positions, within the precision of the export. For accepted
fields and edge cases, see [FOV placement reference](#fov-placement-reference).

```{important}
The raster convention has only been established for exports whose global axes run in the same direction as the local axes. Reading rasters from an export with a reversed global axis raises an error. Use `include_images=False, include_labels=False` to read its table and transcripts.
```

When both axes are positive, an FOV listed only in the pixel-position file also gets a local transcript frame, even if it contains no cells or rasters.

`pixel_size_um` supplies a positive finite micrometre-per-global-pixel scale from the caller's associated acquisition/export evidence. It places the table positions, images, labels and lazy point transformations consistently in `global` micrometres. The local FOV frames remain pixels. Scaling follows the complete signed placement and raster-centre mapping. It establishes a local metric, not stage registration. No expression or transcript coordinates are resampled, and morphology summaries retain their source values.

Calibrated cell positions must remain finite.

No scale is inferred automatically from headers, stage-only positions, paired pixel/mm fields, image dimensions or instrument guesses. Releases documenting 0.18, 0.12 and 0.12028 µm/pixel remain distinct. The current AtoMx 3.10.5 pancreas cell coordinates violate the supported signed unit-translation contract; supplying a scale does not make that profile supported.

## Transcripts

Transcript points are placed at their global `x_global_px`/`y_global_px` positions; the local coordinates are kept as `x_local` and `y_local`. Targets are categorical with the count features as categories. Annotations are `fov`, `cell_ID` (0 marks unassigned transcripts) and, when present, `z_raw`, `CellComp` and `cell`. `z_raw` is the vendor's slice number in arbitrary units and can be negative; it is not a physical coordinate.

## Options and execution

`scale_factors` and `chunks` follow the shared [raster options](../user/rasters.md): by default a single scale, images in `(1, 1024, 1024)` chunks and labels in `(1024, 1024)` chunks. Generated label pyramids require labels of at most 32 bits; 64-bit labels need the default single scale. Interleaved samples (TIFF `S`, PNG and JPEG components) become image channels. Channels are named `r, g, b` (or `r, g, b, a`) only when the file declares RGB(A) samples: TIFF `PhotometricInterpretation` RGB or JPEG-compressed YCbCr, PNG colour types 2, 3 and 6, and three-component JPEG. Other images, including three-sample grayscale TIFFs, get positional channels `0, 1, ...`. JPEG and PNG composites decode their whole frame for any selection. TIFF computations decode the tiles or strips needed by the output chunks. A small selection can require neighbouring source tiles or strips. Keep raster and transcript sources available until computation or writing finishes.

## Input reference

### Count and metadata schema

The count matrix needs `fov` and `cell_ID`. Each other column is an expression
feature. Counts parse as uint64, including background rows before filtering.
The surviving `(fov, cell_ID)` population must match the metadata exactly.
Completed counts use float32 through 2²⁴ and float64 through 2⁵³. Larger
counts raise a precision error.

Invalid metadata column names are repaired with a warning listing every change.
Invalid characters become `_` (`Mean.CD45 RO` becomes `Mean.CD45_RO`). A name
that matches another ignoring case, including the reader's `fov`, `cell_ID`,
`cell`, `region` and `spatial_pixel_frame`, gets a `_1`, `_2`, … suffix (`Region`
becomes `Region_1`). Exact input `region` and `spatial_pixel_frame` columns are
rejected.

### CSV grammar and compression

Compressed count, cell metadata and FOV-position CSVs support concatenated gzip members and zero padding. The reader checks member headers and trailers as it reads and identifies the affected artifact on failure.

Arrow's typed CSV grammar applies: spaces and tabs around numbers are trimmed; integers accept hexadecimal (`0x10`) and reject `2.0`, `2e0`, `+1` and `1_0`. The unsigned `fov`, `cell_ID` and count fields reject negative values and values above `2**64 - 1`. The signed transcript `z` rejects decimal values outside int64, but Arrow reads hexadecimal spellings from `0x8000000000000000` to `0xffffffffffffffff` as two's complement, so `0xffffffffffffffff` becomes -1; because `z` may be negative, the reader cannot detect this. Float fields round directly to float64, so underflow such as `1e-400` becomes zero. `nan` and `inf` parse but fail coordinate and numeric-annotation finiteness checks. Cell-centre and pixel FOV position spellings remain plain decimal text for their printed rounding intervals; those half-widths must remain finite and positive. Other numeric fields retain no source lexemes.

Counts are read in 1 MiB source blocks and converted to sparse arrays in batches. Keep each record within one block for reliable parsing. The source block size does not bound total memory.

Transcript rows keep file order and have unique integer labels within the points element. Plain CSV labels depend on partitioning, while gzip labels are zero-based row numbers.

Every CSV record must have the header's full width, including ignored fields. Eager tables permit quoted multiline fields. In both plain and gzip transcript files, a line with an odd number of `"` (an embedded newline in a quoted field, or a stray quote) raises a `ReaderFormatError` when its partition is computed. Line endings must be LF or CRLF. Arrow may accept some malformed quoting within a single line. Required numeric keys and transcript coordinates cannot be empty. Only optional numeric metadata accepts empty fields and `NA` as missing; string fields preserve these spellings literally.

Errors name the artifact by its role (`count matrix`, `cell metadata`, `FOV positions`, `transcripts`, `composite images`, `cell labels`) and give its path.

### Transcript CSVs

A UTF-8 byte-order mark at the start of the CSV header is removed. A literal
U+FEFF at the start of a data field is preserved in plain and gzip transcripts,
including at partition boundaries.

Transcript rows are lazy. Plain CSV partitions target about 8 MiB, with boundaries extended to keep physical records together.

Compressed `.csv.gz` sources support concatenated, independently compressed members as emitted by AtoMx. Each member must be nonempty and end with a complete newline-terminated record; the first may contain both the header and rows. A single-stream gzip file is also accepted. Gzip decoding is sequential. Computing a later partition also reads the preceding members. Corrupt members and trailing garbage raise when the affected partition is computed.

Each compressed partition covers whole members and targets about 8 MiB of compressed data, so decoded partitions can be larger. A single-stream gzip file reads all its rows in one partition. Use plain CSV for independently readable partitions. Oversized records can exceed the partition target in either format.

### FOV placement reference

An optional FOV-position CSV requires one `fov` or `FOV` field and at least one
complete coordinate pair. The pixel pairs are `x_px`/`y_px` and
`x_global_px`/`y_global_px`. The stage pairs are `X_mm`/`Y_mm` and
`x_global_mm`/`y_global_mm`. A header may contain one pair of each kind, but
partial pairs and two conventions of the same kind fail during schema
validation. Only the pixel pair supplies placement values. A stage-only header
is validated and its rows are unused.

Each FOV's local-to-global map is a translation per axis, possibly with a reversed axis: `global = ±local + offset`. Exports differ in the sign of the y axis. The sign and offset are derived from every metadata cell and accepted only when one offset lies within the printed rounding interval of all of them; no affine is fitted. A pixel FOV-position file (`fov,x_px,y_px` or `FOV,x_global_px,y_global_px,...`) must agree with the cells and places FOVs without cells; millimetre-only position files are accepted but not used. For a positive axis, the printed position's rounding interval is intersected with the cell-derived offset interval. The printed center is preserved when feasible; otherwise the midpoint of their intersection is used. This selects a feasible placement within source precision and cannot recover an unprinted exact origin. Reflected axes use cell evidence for their offsets. Stage positions alone do not establish stage-to-pixel calibration; no universal micrometre-per-pixel constant or scale fitted from a single FOV is applied. A FOV with rasters but no cells and no pixel position fails. A wholly cell-empty export is unsupported because it cannot establish the dataset's axis signs, even when pixel FOV positions are present.

Printed rounding half-widths are rounded once to the nearest float64 value and must remain finite and positive, including for coordinates written as zero. Extreme decimal exponents that overflow or collapse that width to zero fail with the source artifact identified. Cell-derived intervals include a float64 round-off allowance; they cannot resolve discrepancies below floating-point precision. Placement requires finite offset intervals and finite selected offsets; a nonfinite sign candidate cannot establish a placement. The final raster affine, including pixel-center placement and any caller calibration, must also remain finite.

## Python and command line

```python
from spatialdata_io import cosmx

# Supply pixel_size_um only from associated export/acquisition evidence.
sdata = cosmx("Lung5_Rep2", chunks=(3, 1024, 1024), pixel_size_um=0.18)
sdata.write("Lung5_Rep2.zarr")
```

```bash
python -m spatialdata_io cosmx --input Lung5_Rep2 --output Lung5_Rep2.zarr --no-include-transcripts
python -m spatialdata_io cosmx --input export --output lung5.zarr --file-prefix "Lung 5" --dataset-id lung5
```
