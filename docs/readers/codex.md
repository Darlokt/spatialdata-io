# CODEX

{func}`spatialdata_io.codex` reads processed CODEX images and regional cell
tables.

## Input

Pass a processed CODEX export directory or a supported QPTIFF scan. Cell
measurements come from a CSV or FCS table. Specify `cell_table_file` to
choose a table, `image_file` to choose a stitched image, and `labels` to add a
mask TIFF. For regional and image-only
inputs, see [Akoya Processor images and tables](#akoya-processor-images-and-tables).

```python
from spatialdata_io import codex

sdata = codex("region", cell_table_file="cells.csv")
table = sdata.tables["table"]
cell_positions_px = table.obs[["x", "y"]]
```

## Output

| Product | Flat export | Named regions | When returned |
| --- | --- | --- | --- |
| Cell table | `tables["table"]` | `tables["<region>_table"]` | One per available cell population with `read_tables=True` (default). |
| Image | `images["images"]` | `images["<region>_image"]` | When an image is available. Lazy `c, y, x` pixels with source dtype and channel order. |
| Segmentation | `labels["labels"]` | `labels["<region>_labels"]` | When you supply `labels`. |
| Centroid circles | `shapes[region]` | `shapes[region]` | With a table when a mask has not been registered to it. Circles have radius one in native table pixels and are indexed by cell ID. |

### AnnData tables

| AnnData field | Contents |
| --- | --- |
| `X` | Eager CSR intensities in source cell and feature order. CSV uses float64. FCS preserves native numeric widths where possible. |
| `obs_names` | Zero-based row positions. |
| `obs["cell_id"]`, `obs["region"]` | Cell ID and categorical name of the linked centroid or mask element. |
| `obs["x"]`, `obs["y"]`, `obsm["spatial"]` | Native cell positions in table pixels, plus XY micrometres in `obsm["spatial"]` when calibrated. |
| `obs["size"]` | If present, the Processor's voxel count per segmented cell. Other non-expression source fields remain in `obs`. |
| `var_names`, `var["marker"]` | Cycle/channel field names, with Akoya long labels or FCS `$PnS` marker labels in `marker` when available. Image channel names are independent of these marker labels. |

See [mask linkage](#link-segmented-cells-to-a-mask) for when the table targets
the mask. A uint64 ID column cannot be combined directly with an int64
instance column in SpatialData. [Akoya FCS specification](https://help.codex.bio/codex/processor/technical-notes/fcs-format)

### Raster channels

For OME-TIFF, inspection checks the declared spatial dimensions against
the base raster before using the image or its calibration. Conflicting
dimensions raise a format error.

For a TIFF with several series, set `tiff_series`. Use `data_axes`, for example
`"CYX"`, to describe otherwise ambiguous axes. Declared RGB(A) samples get
colour names. Other channels use unique OME names, OME IDs or positional
indexes. Non-RGB OME samples within one channel get a `:sample:<index>` suffix.
Reinterpreting another axis as channels gives positional indexes. Retain the
source while computing or writing the image. [Raster options](../user/rasters.md)

## Flat export layout

```text
region/
├── cells.csv                 # or an FCS 3.1 table
├── stitched.tif              # optional
└── experiment.json           # optional, read only with experiment_file
```

File options can be relative to the region directory or absolute. The selected
filename determines its format. [Dataset paths and symlinks](../user/paths.md)

## Akoya Processor images and tables

Akoya's Processor aligns and stitches the acquisition and can segment cells.
An export can include one stitched TIFF per marker and one cell table per
region. The example below shows a processed directory with two markers and
one segmented region. Use `regions=["reg001"]` to select a region and
`read_tables=False` for image-only workflows.

```text
processed_run/
├── stitched/
│   └── reg001/
│       ├── reg001_cyc001_ch001_DAPI.tif
│       └── reg001_cyc002_ch002_CD3.tif
└── segm/segm-1/fcs/compensated/
    └── reg001_compensated.csv
```

Cycle and channel are one-based. Both `ch001` and `cha001` occur in Akoya's
documentation. Planes are stacked in numeric cycle/channel order. The marker
suffix identifies the measured target. The tiles used to construct a stitched
image and segmentation masks are separate products. Supply a mask explicitly with `labels`.
The channel records in `sdata.attrs["akoya"]["regions"][region]["channels"]`
retain the original biomarker and one-based cycle and channel, in image order.
[Akoya Processor outputs](https://help.codex.bio/codex/processor/technical-notes/expected-output)

Processor 1.8 also supports processed CODEX QPTIFF output. For whole-slide
scans, see [PhenoCycler and Akoya QPTIFF](phenocycler.md).
[Akoya Processor installation and versions](https://help.codex.bio/codex/processor/installation/download-and-install)

For CODEX Instrument Manager QPTIFF scans, directory reads prefer an
extended-range `.er.qptiff` when the same scan has both encodings. To read
the ordinary QPTIFF, pass it directly or use `image_file`. The reader
validates only the selected scan files.

## Legacy Nolan Lab montages

The Nolan Lab Uploader is a separate pipeline used by earlier datasets.
A regional `reg001_montage.tif` contains best-focus images, with acquisition
cycles stored as ImageJ frames. Its writer reduces each tile before stitching.
The default reduction factor is two and the producer can change it. Tile sizes
that are not divisible by the factor are rounded down individually. Use the
actual registration to align regional cell positions to a montage.
[Nolan montage writer](https://github.com/nolanlab/CODEX/blob/529ea4a2ebc796c7a51698f8f695ad2365021f4b/src/main/java/org/nolanlab/codex/upload/driffta/MakeMontage.java#L38-L156)

## Cell table

Set `compensation="compensated"` or `compensation="uncompensated"` to select the
same signal product across regions. The corresponding CLI option is
`--compensation compensated` or `--compensation uncompensated`. Selection uses
the filename suffix, such as `reg001_compensated.csv`. Every selected region
that supplies table candidates must have the requested variant. Regions that
supply only images still return their images. With the default `None`, both
variants are eligible and a region with both requires a selection. A recognized
filename suffix is recorded in `table.uns["spatialdata_io_compensation"]`.
For a symlink, the link's name declares both compensation and file format.

When the eligible outputs are a CSV and an FCS with the same stem in the same
folder, CODEX reads the CSV. The Processor exports both formats for the same
measurements, and CSV can retain precision lost in FCS numeric storage. The
stem and extension match case-insensitively. Tables with distinct stems or from
different folders still require disambiguation. Select an explicit file for a
single region with `cell_table_file` or pass the table directly. [Akoya FCS format](https://help.codex.bio/codex/processor/technical-notes/fcs-format)

Supply one row per cell and one region per file. Named columns may be reordered.

| Fields | Interpretation |
| --- | --- |
| `cell_id`, `region` | IDs are unique uint64 values, including zero. CSV region names are literal strings, so `001` keeps its spelling. An FCS region is a positive integer. The region must be a valid SpatialData element name distinct from `table` and `images`, ignoring case. |
| `x`, `y` | Native cell positions in table pixels. CSV uses float64. |
| `cyc<digits>_ch<digits>` | At least one cycle/channel field is required. Intensities retain source feature order and can be negative after compensation. |
| Other fields | Observation annotations. CSV keeps literal text, including leading zeros, `NA`, `NULL` and empty strings. Unsupported annotation names are sanitized with a warning, e.g. `tile num` becomes `tile_num`. |

Akoya CSVs may use `short_name:long_label` on **every** field. Short names must
be unique. Expression fields retain their short names as feature IDs and use
the long labels as markers. FCS uses `$PnN` field names and available `$PnS`
marker labels. Marker labels can repeat.

```{important}
Raw Nolan segmentation tables require conversion before use. Their cell IDs
restart in each tile. When preparing a regional table, preserve the source tile
and cell identifiers as annotations, assign a unique regional `cell_id`, and
use stitched-region XY after tile offsets have been applied. Renaming
`Cyc_1_ch_1` to a supported expression field is only one part of that conversion.
[Nolan cell table writer](https://github.com/nolanlab/CODEX/blob/529ea4a2ebc796c7a51698f8f695ad2365021f4b/src/main/java/org/nolanlab/codex/segm/Main.java#L445-L509)
and [regional coordinate calculation](https://github.com/nolanlab/CODEX/blob/529ea4a2ebc796c7a51698f8f695ad2365021f4b/src/main/java/org/nolanlab/codex/segm/ConcatenateResults.java#L96-L123).
```

**CSV requirements.** The header occupies one physical line. Each record has
the full header width and must fit in a 1 MiB source block. Quoted commas and
multiline data fields are accepted. Empty metadata strings are valid. IDs,
region names, XY and expression are required, and NUL characters are invalid.
Integer IDs accept hexadecimal and surrounding spaces or tabs, and reject
fractions, exponents, a leading plus sign, negatives, digit separators and
overflow. Intensities and XY round directly to float64 (so `1e-400` becomes
zero) and must be finite.

## Link segmented cells to a mask

Pass `labels="cells.tif"` for one selected region or a mapping such as
`labels={"reg001": "segm/reg001_mask.tif"}` for named regions. The
reader returns `labels["reg001_labels"]`. A flat export uses `labels["labels"]`
and accepts a single path or the mapping key `"images"`.
Supplying a mask associates its instance values with the table's
`cell_id`. The table keeps the normalized region name in
`uns["spatialdata_io_source_region"]`. Cell IDs must be positive and fit
the mask dtype. The reader checks those constraints without scanning label
pixels, so the caller must verify that both exports use the same IDs.

The mask belongs to the selected image. Matching grids require an explicit
association and equal YX extents. Supply `labels_to_image` for a cropped
or resampled mask. When you also supply `image_to_table`, the table links to
the mask in the registered frame. With no `image_to_table`, the table links to
its centroid circles and records the mask element name in
`uns["spatialdata_io_mask_region"]`. Centroid queries then use the table's
own frame. A flat region named `labels` uses `cell_centroids` for its centroid
element when a mask occupies `labels`.
CODEX and [PhenoCycler](phenocycler.md#segmentation-masks) share the same
mask-to-image coordinate convention. CODEX accepts a single path or a JSON
region mapping through `--labels`.

## Calibration and registration

For a single region without calibration, circles use `table_pixels` and the
table retains native XY in `obs`. To produce `obsm["spatial"]` and a `global`
frame in micrometres, supply `pixel_size_um` for the table or explicitly select
its associated Akoya acquisition JSON. The HuBMAP Akoya acquisition layout
defines `xyResolution` in nm/pixel. The reader identifies this layout by its
numeric `zPitch` and positive integer `tileWidth` and `tileHeight`. A positive
finite `xyResolution` supplies the spacing. Use `pixel_size_um` for other
metadata layouts. Selecting an experiment asserts that its calibration belongs
to the table. If both options are supplied, `pixel_size_um` must equal
`xyResolution / 1000` exactly.
[HuBMAP acquisition units](https://github.com/hubmapconsortium/codex-pipeline/blob/23ee6afac99c5b22caf17da03b0018da67f5ed34/README.md#L61-L71)
[Akoya acquisition schemas and samples](https://github.com/hubmapconsortium/codex-metadata-converters/tree/737f4fa15a5dfd126be9d0748647bee26c407dee/converter/examples)

The experiment's optional `version` is recorded as
`attrs["akoya"]["experiment_version"]`. When all selected regions are CIM
scans with the same QPI description version, that version is recorded in
`attrs["spatialdata_io_format_version"]`.

```python
from spatialdata_io import codex

sdata = codex("region", cell_table_file="cells.csv", experiment_file="experiment.json")
```

A stitched image with its own OME XY calibration has a physical image frame.
For one region this is `global` when reading the image alone and `image_um`
when an unregistered cell table is present. Without image calibration it uses
`image_pixels`. Multiple independent regions use region-prefixed frames,
such as `reg001_image_pixels` and `reg001_table_um`.

To register an image to its cell table, supply `image_to_table` for one selected
region. This finite, invertible XY affine maps image pixel centres
`(column + 0.5, row + 0.5)` to table XY, accounting for the mosaic's size,
crop and orientation. Calibration then maps table pixels to micrometres. For
example, replace the following scale and affine with your acquisition values:

```bash
python -m spatialdata_io codex --input region --output region.zarr --pixel-size-um 0.5 \
  --image-to-table '[[2,0,10],[0,2,20],[0,0,1]]'
```
