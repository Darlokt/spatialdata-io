# DBiT-seq

{func}`spatialdata_io.dbit` reads a **prepared, single-acquisition** DBiT
dataset. Use an H5AD and a matching per-axis map for spots. A tissue image
can also be read independently.

The barcode grid uses **X=B and Y=A**. Check off-diagonal landmarks
against the map and image before enabling an overlay.

## Input

Place one H5AD and a headerless `barcode_list.txt` in the same directory.
Each observation name must start with an eight-base B barcode followed by
an eight-base A barcode. The [axis map](#axis-map-and-identifiers) pairs
each position with its eight-base sequence. Use files from one acquisition.
Matching sequences alone cannot establish that they belong together.

The published E10 coordinate-indexed H5AD, the authors' three-column paired
map and AtlasXBrowser directories require separate preparation. Raw reads
and combined acquisitions are unsupported.

This example matches the first expression row to its square. It also opens
`tissue_lowres_image.png` if present, in a separate pixel frame.

## Quick conversion

Choose one method and a new output directory. Keep the input available
until writing finishes.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import dbit

sdata = dbit("dataset")
sdata.write("sample.zarr")
```
:::
:::{tab-item} Command line
:sync: cli

```bash
python -m spatialdata_io dbit -i dataset -o sample.zarr
```
:::
::::

This writes `table`, `spot_squares` and the optional tissue image.
[Reopen the store](../user-guide/spatialdata/saving.md) or check the
{option}`command options <python -m spatialdata_io dbit --input>`.

### Inspect the result in Python

Continue with `sdata` from the Python tab.

```python
table = sdata.tables["table"]
first = sdata.shapes["spot_squares"].loc[table.obs["spot_id"].iloc[0]]
```

## Output

| Key | Contents |
| --- | --- |
| `tables["table"]` | Eager AnnData in source observation and feature order |
| `shapes["spot_squares"]` | One display polygon per observed spot, indexed by full `spot_id` |
| `images["tissue_image"]` | Lazy CYX image in native pixels, optionally with a generated pyramid |

### AnnData tables

`X` keeps the supplied expression values, which may have been processed.
The optional `counts` layer and `X` are sparse CSR arrays. Use
`obsm["spatial_grid"]` for XY grid centres in H5AD order. The reader keeps
any imported `obsm["spatial"]` in `obsm["spatial_source"]` with its original
units and meaning unverified.

The table links `obs["region"]` (categorical `spot_squares`) and
`obs["spot_id"]` (the complete observation name, including case and suffix)
to the shape index. Keys are independent of selection and acquisition.

### Import metadata

The [import record](../user-guide/spatialdata/saving.md#inspect-import-metadata)
keeps the acquisition ID and a record for each selected grid. For the
spot read above, inspect the axes in XY order.

```python
metadata = sdata.attrs["spatialdata_io"]
dataset_id = metadata["dataset"]["dataset_id"]
squares = metadata["elements"]["spot_squares"]
print(squares["grid_axes"])  # ['B', 'A']
```

- `spot_squares` records the number of cells per axis in `grid_side`, the
  `grid_axes` and the display inset in grid cells in `spot_inset`. When an
  image is present, `image_alignment` records the choice of `unregistered`
  or `grid_extent`. Only the latter maps the squares into image pixels.
- `tissue_image` records the `frame`, its `units` (`pixel`) and native `width` and
  `height`. For TIFF, its `source` also records the resolved `tiff_series`
  and `tiff_level`. Generated pyramid levels leave these values unchanged.

The prepared layout has no format version.

## Supported layouts

```text
dataset/
├── sample.h5ad                # one top-level .h5ad for spots
├── barcode_list.txt           # axis map for spots
└── tissue_lowres_image.png    # optional by default
```

H5AD suffixes are case insensitive. Map and image basenames are exact.
Use `table_file` to choose between tables, `barcode_positions_file` for an
alternative plain TSV and `tissue_image_file` for a TIFF, OME-TIFF, BigTIFF,
BTF, PNG or JPEG. The filename suffix determines the format, including on
symlinks. Relative overrides resolve under `path`. Absolute caller overrides
may point elsewhere. Use `path_policy="relaxed"` for staged links to external
files. Neither policy allows relative traversal outside the dataset.

## Selecting elements

With `elements="all"`, an image can stand alone. A discovered H5AD requires the
barcode positions and returns both the table and spot squares. An explicit grid
alignment requires both image and spots.

| `elements` | Required | When present |
| --- | --- | --- |
| `None` | Table and squares | Default PNG |
| `("spots",)` | Table and squares | — |
| `("tissue_image",)` | Image | — |
| `("spots", "tissue_image")` | All three elements | — |

For an image without expression files, point to the dataset directory
and select the image alone.

```python
image_only = dbit("dataset", elements=("tissue_image",), tissue_image_file="crop.tif")
```

This returns `images["tissue_image"]` in pixels. To overlay a grid, check
the [alignment assumptions](#coordinates-and-transformations) first.

An explicit sequence replaces the defaults. Order is immaterial. Empty,
repeated or unknown choices, bare strings and options for excluded products
fail. Unselected sources are skipped. With the default selection, specifying
an image override, `grid_extent` or nondefault raster options requires the
image, including when `scale_factors=()`. Missing required files, broken
links, ambiguous tables and malformed selected sources fail without fallback.

## Coordinates and transformations

The first eight barcode bases encode B (X), the next eight A (Y). This
follows the authors' preprocessing order, paired coordinate map and plotter.
X increases right and Y down. The map defines the full side N even when the
table covers only part of the grid. Both axes have outer edges 0 and N.

- `obs["array_B"]` and `obs["array_A"]` hold one-based `uint16` ordinals.
  `obsm["spatial_grid"]` holds float64 XY centres `(B - 0.5, A - 0.5)`.
  `uns["spatialdata_io_positions"]` declares their grid units and frame.
- Polygons map by identity to `dbit_<dataset_id>_grid`. The display inset
  defaults to 0.125 grid units per edge. Zero fills the cell. Values must be
  in [0, 0.5) and leave each centre strictly inside its square at float64
  precision. The square size has no measured physical meaning.
- PNG and JPEG map by identity to `dbit_<dataset_id>_image_pixels`. TIFF
  uses `dbit_<dataset_id>_tiff_s<series>_l<level>_pixels`. Generated levels
  share the selected native frame. No physical or `global` frame is inferred.

The default `dataset_id` is the canonical directory basename, repaired with
a warning if necessary. Explicit IDs must be valid SpatialData names.
Choose distinct IDs for different acquisitions, replacement files or axis
interpretations before combining reads, especially with repeated staging names.

**Images are unregistered by default.** Choose `image_alignment="grid_extent"`
only when the selected image already shows the entire grid in the correct
orientation, cropped edge to edge without padding. This adds a transform
from grid to image pixels with X scale `width / N` and Y scale `height / N`.
For example, B1/A2 in a two-by-two grid maps from (0.5, 1.5) to (2.5, 6)
in a 10-by-8 pixel image. Independent resizing is allowed. Rotation, flips,
offsets and partial crops need separate registration. Pixels stay unchanged.

## Format-specific behavior

### Axis map and identifiers

Each headerless UTF-8 TSV record contains exactly two fields, for example
`B1` followed by a tab and `GGGGTTTT`. Use uppercase A or B and decimal
ordinals 1 through 50 without signs, spaces or leading zeros. Each axis
must contain each ordinal from 1 through N exactly once. The study used 50
channels. Smaller equal grids are a reader convention.

Each sequence contains exactly eight ASCII A, C, G or T bases. Lookup is
case insensitive. Sequences must be unique within each axis and can recur
on the other. The H5AD may contain any nonempty subset of spots. Each
16-base prefix must be unique even if suffixes differ. For example,
`GGGGTTTTAACCGGTT-1` uses B sequence `GGGGTTTT` and A sequence `AACCGGTT`.

Quoted fields may contain newlines. Blank lines are ignored. A UTF-8 BOM,
CRLF and a final line without a newline are accepted. Empty fields and
literal `NA` are invalid. Check that the last field closes its quotes,
as an unmatched opening quote can go undetected.

### Expression and annotations

Observation and feature indexes
must contain unique nonempty strings. AnnData can warn and convert numeric
indexes to strings. Features are never renamed or combined. `X` must be
nonempty. Its values may represent processed expression. `X` and an optional
`counts` layer become finite canonical SciPy CSR arrays with
[exact duplicate handling](../user-guide/spatialdata/tables.md). Other layers, raw, pairwise
arrays, ordered categories, unused levels and annotations retain their source
meaning. Imported `sample` and `pixel_id` remain ordinary annotations.

Imported `obsm["spatial"]` moves unchanged to `obsm["spatial_source"]`.
Rename any source fields occupying generated observation columns, grid or
coordinate destinations, `uns["spatialdata_io_positions"]` or
`uns["spatialdata_attrs"]` before reading. Observation and feature columns
and top-level `uns` keys are repaired with warnings when needed. Duplicate
columns, index name conflicts and repairs that change a categorical column's
`<column>_colors` association fail. Nested metadata stays unchanged, including
any references to old names. Other aligned keys must pass SpatialData validation.

### Image interpretation

For an explicit TIFF-family file, `tiff_series` selects a zero-based series
(required when several exist), `tiff_level` selects a stored level (default 0)
and `data_axes` can override declared axes. Singleton extra axes are removed.
Other extra dimensions fail. Samples become channels. Declared RGB(A) uses
`r, g, b(, a)`. Scientific channels use complete unique OME names, then IDs,
or positional labels when metadata is unavailable or axes are reinterpreted.
The selected image retains its native dtype.

## Performance and memory

The map accepts at most 100 records of up to 4 KiB each. Allow enough
memory for the entire H5AD, including any dense expression before sparse
conversion. The reader builds polygons only for observed spots.

Keep the image available until computation or writing finishes. PNG and JPEG decode a whole
frame even for a crop. For TIFF, source tiles or strips and output chunks
affect the amount decoded. `chunks` defaults to (1, 1024, 1024) in CYX order
or accepts a scalar tile size. `scale_factors="auto"` uses those chunks.
An empty sequence disables [generated levels](../user-guide/spatialdata/rasters.md).

## CLI examples

For this example, `dataset/crop.tif` already fills the oriented grid.
Choose either Python or the CLI and use a new output directory. Both read
`crop.tif` from `dataset/` and write the image, table and squares. The squares
fill their grid cells and map to the image's pixel frame.

```python
from spatialdata_io import dbit

sdata = dbit(
    "dataset",
    elements=("spots", "tissue_image"),
    dataset_id="embryo",
    tissue_image_file="crop.tif",
    image_alignment="grid_extent",
    spot_inset=0.0,
    scale_factors=(),
    chunks=(1, 256, 256),
)
sdata.write("python.zarr")
```

```bash
python -m spatialdata_io dbit -i dataset -o cli.zarr \
    --elements spots --elements tissue_image --dataset-id embryo \
    --tissue-image-file crop.tif --image-alignment grid_extent \
    --spot-inset 0 --scale-factors none --chunks 1 --chunks 256 --chunks 256
```

## References

- [Liu et al., DBiT-seq study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7736559/)
- [Authors' B-then-A preprocessing](https://github.com/MingyuYang-Yale/DBiT-seq/blob/4487131b0ecfb1e490bf16829d7376ea5fbe1c9e/Pre-processing/reformat.pl#L82-L116),
  [paired map](https://github.com/MingyuYang-Yale/DBiT-seq/blob/4487131b0ecfb1e490bf16829d7376ea5fbe1c9e/Datasets/barcode.xls)
  and [plotting convention](https://github.com/MingyuYang-Yale/DBiT-seq/blob/4487131b0ecfb1e490bf16829d7376ea5fbe1c9e/Visualization/st_qa-new.py#L140-L152)
- [AtlasXomics glossary and AtlasXBrowser layout](https://docs.atlasxomics.com/en/latest/reference/glossary/)
