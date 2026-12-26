# CODEX

{func}`spatialdata_io.codex` reads processed images, cell measurements
or both.

## Input

For [Akoya Processor output](#akoya-processor-images-and-tables)
with a compensated table for `reg001`, start with the cells. This selection
needs no image or segmentation mask.

## Quick conversion

Choose one method and a new output directory. Keep the input available
until writing finishes.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import codex

sdata = codex(
    "run",
    elements=("table", "cell_circles"),
    regions=("reg001",),
    compensation="compensated",
)
sdata.write("sample.zarr")
```
:::
:::{tab-item} Command line
:sync: cli

```bash
python -m spatialdata_io codex -i run -o sample.zarr \
    --elements table --elements cell_circles \
    --regions reg001 --compensation compensated
```
:::
::::

The store links `reg001_table` to `reg001_cell_circles`.
[Reopen the store](../user-guide/spatialdata/saving.md) or check the
{option}`command options <python -m spatialdata_io codex --input>`.

### Inspect the result in Python

Continue with `sdata` from the Python tab.

```python
table = sdata.tables["reg001_table"]
centres = table.obs[["cell_id", "x", "y"]]
```

The centres are in native table pixels. To query actual cell extents,
[link the table to a registered mask](#link-segmented-cells-to-a-mask).

For a directory with one unambiguous export, `codex("run")` returns the
available images and tables with their circles. If both signal variants
are present, choose `compensation="compensated"` or `"uncompensated"`.
Passing a single supported file selects only that file and companions you
specify. For a standalone Akoya scan, see [Akoya QPTIFF](akoya_qptiff.md).

Relative overrides resolve under the input directory or the direct file's
parent. Absolute overrides may point elsewhere. Use `path_policy="relaxed"`
for staged links to external targets. The default `"strict"` confines dataset
paths to the input root. Keep the sources available until writing finishes.

## Output

| Product | Flat key | Numbered example | Representation |
| --- | --- | --- | --- |
| Expression | `table` | `reg001_table` | Eager AnnData linked to one spatial target |
| Centroids | `cell_circles` | `reg001_cell_circles` | Radius-one display circles in native cell pixels |
| Segmentation | `cell_labels` | `reg001_cell_labels` | Lazy YX integer instances |
| Reference | `fullres_image` | `reg001_fullres_image` | Lazy CYX intensities in source dtype |

A product keeps its source's key when selected alone. A numbered table and
an anonymous reference therefore use `reg001_table` and `fullres_image`.
Circles follow the table's naming and masks follow the image's naming.
For unnumbered scans see [QPTIFF references](#qptiff-references).

`sdata.attrs["akoya"]["regions"]` records each associated region. Its
`products` entries give the emitted `key` and `source_region` selector.
The regional `source_region` preserves the literal cell region. QPTIFF metadata
retains the complete `scan_stem`, measured spacing and stage coordinates
when available. Channel summaries describe emitted marker sets and QPTIFF
images.

Each QPTIFF region records the QPI XML `description_version` when all measured
pages agree. If declarations differ, `page_versions` follows measurement
order and uses `None` for a missing declaration. The optional
`sdata.attrs["akoya"]["experiment_version"]` comes from `experiment.json`.
Acquisition software and FCS encodings have independent versions.
CODEX omits the dataset-level `format_version`.

### AnnData tables

| AnnData field | Contents |
| --- | --- |
| `X` | Eager CSR intensities in source cell and feature order. CSV uses float64. FCS preserves native numeric widths where possible. |
| `obs_names` | Zero-based row positions. |
| `obs["cell_id"]`, `obs["region"]` | Cell ID and categorical name of the linked centroid or mask element. |
| `obs["x"]`, `obs["y"]`, `obsm["spatial"]` | Native cell positions in table pixels, plus XY micrometres in `obsm["spatial"]` when calibrated. |
| `obs["size"]` | If present, the Processor's voxel count per segmented cell. Other non-expression source fields remain in `obs`. |
| `var_names`, `var["marker"]` | Cycle/channel field names, with Akoya long labels or FCS `$PnS` marker labels in `marker` when available. Image channel names are independent of these marker labels. |

The feature axis preserves source order, including repeated marker labels.
`uns["spatialdata_io_source_region"]` retains the source spelling, even
when `obs["region"]` points to a different element. When known, the signal
suffix is in `uns["spatialdata_io_compensation"]`. A table targeting circles
records an associated mask in `uns["spatialdata_io_mask_region"]`.

## Supported layouts

### Flat exports

```text
region/
├── cells.csv             # or cells.fcs
├── stitched.ome.tif      # optional
├── mask.tif              # explicit only
└── experiment.json       # explicit only
```

Select `flat` for an anonymous export. TIFF, OME-TIFF, BigTIFF and BTF
are supported. Choose one `cell_table_file` or `fullres_image_file` if
several candidates compete. The logical filename of a link declares the
format and signal. File overrides apply to a single selected region.

Discovery excludes `channels.csv`, panels ending in `.channels.csv`,
`_channels.csv` or `-channels.csv`, and the Processor reports
`channelNames_report.csv`, `tilemap.csv` and `regionmap.csv`, regardless
of case. Use `cell_table_file` to select a valid cell table explicitly
if its name matches one of these patterns.

### Akoya Processor images and tables

```text
run/
├── processed_2019-05-01/
│   ├── stitched/reg001/
│   │   ├── reg001_cyc001_cha001_DAPI.tif
│   │   └── reg001_cyc001_ch002_CD45.tif
│   └── segm/segm-1/fcs/
│       ├── compensated/reg001_compensated.csv
│       └── uncompensated/reg001_uncompensated.fcs
└── reg001_mask.tif
```

The processing directory is optional. Regional files can also be exported
at the root. Region, cycle and channel numbers are positive. Each marker
file contributes one plane. Planes must share shape, dtype and any declared
physical spacing. Channels follow numeric cycle then channel order.
Repeated markers keep their source names in metadata. The image channel
coordinates distinguish them as `DAPI`, `DAPI-1`, `DAPI-2` and so on.
Segmentation suffixes `_mask` and `_labels` exclude files from the intensity
stack. A caller cannot turn a selected marker into a mask.

### Nolan Uploader montages

```text
run/
└── bestFocus/stitched/
    ├── reg001_montage.tif
    └── channelNames.txt
```

An ImageJ montage may also occur directly in `bestFocus`, `stitched` or
the root. The reader emits the channels of each cycle together. For example,
a `2 × 3 × Y × X` stack with labels `A B C D E F` keeps that order for
`TCYX`. For a channel-major TIFF export or a `data_axes="CTYX"` override,
the pixels and labels move together to `A D B E C F`.
Repeated labels receive the same suffixes as Processor markers after reordering.

Complete embedded ImageJ labels take precedence over the nearest `channelNames.txt`
up to the input root. This file may be shared across regions. It must contain
one nonblank name per stored plane of each montage that uses it, in UTF-8
with an optional BOM or BOM-marked UTF-16, up to 1 MiB. Without either
source, names start at `cyc001_ch001` in output order. Mask-only reads skip
the label file.

Original tile-local Nolan segmentations require prior conversion to
regional coordinates. Raw acquisition tiles are unsupported.

### QPTIFF references

Use [Akoya QPTIFF](akoya_qptiff.md) for a standalone scan. Use CODEX to
associate a scan with Processor measurements. Association preserves the
source identities. To align their coordinates, supply a measured
[registration](#calibration-and-registration).

```text
run/
├── Sample_reg001.qptiff
├── Sample_reg001.er.qptiff
└── Sample_reg001_compensated.csv
```

For CODEX Instrument Manager (CIM) scans, directory discovery prefers the
extended encoding. With the layout above, `codex("run")` returns
`reg001_fullres_image`, `reg001_table` and `reg001_cell_circles`.
Choose `fullres_image_file` to select a specific encoding. A direct CIM
input requires its companion via `cell_table_file`.

To read a CIM image or its mask without cells, point CODEX at the
directory. It needs one compatible Processor region. A matching numbered
table name, a matching regional marker set or the scan's location under
`stitched/regNNN/` supplies that evidence. Marker filenames must declare
positive cycle and channel numbers and a nonblank marker name. If a
marker set competes for the image key, choose the scan with
`fullres_image_file`.

The reader leaves unselected CSV and FCS files closed. A scan name,
mask, panel or anonymous `cells.csv` alone cannot establish ownership.
With cells selected, a valid flat export can supply the association.

For **PhenoCycler-Fusion**, always select the scan with
`fullres_image_file` alongside cells. For example, pair an unnumbered
reference with a numbered table using either command below.

```python
from spatialdata_io import codex

sdata = codex(
    "run",
    cell_table_file="reg007_compensated.csv",
    fullres_image_file="Slide_Scan1.qptiff",
)
```

```bash
python -m spatialdata_io codex -i run -o fusion.zarr \
    --cell-table-file reg007_compensated.csv --fullres-image-file Slide_Scan1.qptiff
```

For this single scan the image key is `fullres_image`. Use `Slide_Scan1`
as the reference selector for masks. The table retains `reg007_table` and
its rows must identify region 7. Both direct table input with an image
override and the two directory overrides select the same pair.

Multiple unnumbered scans receive `scan_001_`, `scan_002_` and subsequent
prefixes in lexical stem order before subsetting. An override within that
inventory keeps its rank. Direct files and external overrides form
one-file inventories. Numbered scans keep their `regNNN_` prefixes. If
a flat image and a single unnumbered scan would share an output key,
select one reference.

The tested layouts include FCS 3.1 float32 events, Akoya tonsil CSV,
CIM, Fusion 1 and 2 references, and experiments declaring `version` values
`1.5.0.38` and `1.7.0.6`. The files and their fields identify the layout.

## Selecting elements

With `elements="all"`, discover images and cell products per region and include
the masks supplied through `label_files`. Each mask needs a reference grid.
Existing registration and table target requirements apply.

Omit `elements` to return each available image and each available table with
its circles. At least one product must exist per selected region. Explicit
selections replace the defaults. Supply distinct names in a nonempty sequence.
The reader uses lexical region order unless you provide `regions`.

| Request | Required inputs |
| --- | --- |
| `fullres_image` | Selected reference, subject to the [QPTIFF association rules](#qptiff-references) |
| `cell_circles` | Cell identity, region and XY fields in a valid cell schema |
| `table`, `cell_circles` | Full cell measurements |
| `cell_labels` | One supplied mask per mapped reference and its grid metadata |
| `table`, `cell_labels` | Full cell measurements, one mask, its reference grid, explicit registration and label target |
| Both spatial targets and `table` | All three products survive. Choose which one the table annotates |

You may add `fullres_image` to any cell or mask request. Explicit image
and cell products must exist in every selected region. Without `regions`,
the selection covers the union of their declared regions. A missing
counterpart fails. Masks can cover a subset of those regions. Each mapped
mask is required. With labels alone, explicit regions must match the mapping
keys exactly.

This example reads the numbered Processor layout above. The supplied mask,
image and cell pixels are known to coincide, so the registration is identity.
The table pixel size is 0.5 µm. Replace the registration and spacing with
your measured values. Only `reg001_table` and `reg001_cell_labels` are returned.

```python
import numpy as np
from spatialdata.transformations import Affine

from spatialdata_io import codex

xy = ("x", "y")
sdata = codex(
    "run",
    elements=("table", "cell_labels"),
    regions=("reg001",),
    label_files={"reg001": "reg001_mask.tif"},
    compensation="compensated",
    table_pixel_size_um=0.5,
    image_to_table=Affine(np.eye(3), input_axes=xy, output_axes=xy),
    table_target="cell_labels",
    scale_factors=(),
)
instances = sdata.tables["reg001_table"].obs[["region", "cell_id"]]
```

Each row of `instances` pairs the mask key `reg001_cell_labels` with the
integer label for that cell.

### Link segmented cells to a mask

Map `label_files` and any `labels_to_image` affines by the reference
selector. For a numbered table beside a generic image, use
`regions=("reg001",)` and `label_files={"flat": "mask.tif"}`. The table
can then target `cell_labels`. For labels alone use `regions=("flat",)`.

By default `table_target="cell_circles"` keeps centroid queries available
even with a registered mask. Explicit table requests must include the
target. To annotate the mask, select `cell_labels`, pass
`table_target="cell_labels"` and supply `image_to_table` for exactly one
region. You can also return the circles. Cell IDs must be unique uint64
values and may be zero unless a mask is associated. In a mapped population
the IDs must be positive and fit the mask dtype. The caller asserts that
these IDs identify the same cells. The reader never scans lazy mask pixels
to check membership.

## Coordinates and transformations

### Calibration and registration

Cell centres use the region-wide `x` and `y` fields in XY order. The
reader keeps these values in `obs` and uses them directly for circles.
Tile coordinates `x_tile` and `y_tile` remain separate annotations.
Without calibration, the cell frame is `table_pixels`.

Set `table_pixel_size_um` to the number of micrometres per native table
pixel or select an Akoya `experiment_file` declaring `xyResolution` in
nm per pixel, `zPitch`, `tileWidth` and `tileHeight`. If you supply both,
the scale must equal `xyResolution / 1000` exactly. The scale must be
positive and both it and its inverse must be finite. Calibrated tables
store float64 XY micrometres in `obsm["spatial"]` and record the frame
and calibration in the position metadata.

For unregistered QPTIFF scans, the reader warns if measured spacing is
missing or incomplete slide identity or stage positions prevent shared
placement. With `image_to_table`, the registration determines placement
and the scan keeps its original sampling and stage metadata.

A single calibrated cell population uses `global`. Unregistered images use
`image_pixels`, or `image_um` with verified spacing. A lone calibrated image
uses `global`. With multiple regions, independent image and cell frames
include the region and product, for example `Slide_image_um` and
`Slide_table_um` or `reg001_image_pixels` and `reg001_table_pixels`.
QPTIFF scans share `global` only with matching slide identity, physical
spacing information and stage positions.

For homogeneous XY column vectors, let S scale native cell pixels to
micrometres, or be identity without calibration. A is the supplied
`image_to_table` and B the supplied `labels_to_image` for this mask.
Registered placements are S × A for the image and S × A × B for labels.
Without A, labels inherit the independent image placement composed with B.
Omitting B asserts an identical grid with equal extents. Montage reduction
and matching dimensions alone cannot establish cell registration.
Each registration must be invertible with a finite inverse. The final
transform must map the entire raster to finite coordinates. The same
limits apply to OME pixel sizes on the native grid.

## Format-specific behavior

- Use either `compensation` or `cell_table_file`. A requested signal must
  exist in every selected table region. Without a signal choice both
  variants are eligible. For a CSV/FCS pair with the same directory and
  case-insensitive stem, the reader uses CSV and reports any errors in it.
  Duplicate encodings fail. Other competing exports require an explicit choice.
- An anonymous counterpart needs one unambiguous owner. With several possible
  owners select one region and give an explicit file override. Conflicting
  numbered claims always fail. Use an explicit table companion for a direct
  unnumbered CIM scan with a numeric FCS region. Implicit associations
  require matching sample prefixes where both are present. Conflicting
  prefixes or segmentation runs require a narrower root or explicit choice.
- The named fields `cell_id`, `region`, `x`, `y` and at least one complete
  `cyc<digits>_ch<digits>` feature are required, in any order. Additional
  fields such as `cyc001_ch002_note` are annotations. Duplicate names fail.
  CSV headers may all use `short_name:long_label` with the first colon
  separating the label. Mixed qualification of required or cycle fields
  fails. Plain flat CSV accepts zero-based feature numbers as an extension.
- Require one literal CSV region throughout the table before comparing
  equivalent numeric spellings such as `001`, `1` and `reg001` to a
  numbered artifact. Flat regions may include `0`. Numeric FCS regions
  must be positive integers. FCS requires one list-mode dataset with
  consistent event and parameter counts, ordered unique PnN fields and
  optional PnS markers belonging to those parameters.
- CSV accepts quoted commas, multiline data and literal empty annotation
  strings. Use a single physical header line. Required values cannot be
  empty. NUL characters fail. Unsigned IDs accept decimal or hexadecimal
  integers and surrounding spaces or tabs. Fractions, exponents, signs and
  overflow fail. Coordinates and expression round directly to finite float64.
  Negative compensated intensities are valid.
- Specify `tiff_series` for multiple TIFF series. An explicit `data_axes`
  names every dimension. Samples S become channels, and unrelated axes must
  be singleton. OME spacing applies only when XY retain their original
  meaning. Flat RGB and RGBA use ordered color channels. Other channels use
  OME names or IDs, sample-qualified names, or positional indices.
- TIFF pixels use stored order. Mask association requires absent or top-left
  orientation on the reference and mask. When same-sized series have
  conflicting orientation and the selected pages cannot be distinguished,
  supply a single-series export. `data_axes` and `tiff_series` are unavailable for QPTIFF references.

## Performance and memory

Allow memory for the complete annotations and sparse intensity array.
Each CSV record must fit in 1 MiB. Selecting only circles skips CSV
intensities and extra annotations. FCS events are read in full in either mode.

Pixels load on demand. A reference used
only to place a mask requires no intensity pixels. TIFF crops may decode
complete native tiles or strip groups of up to 16 MiB, or a full frame
for a single whole-frame strip. Rechunking may increase the area read.

Use [native resolution](../user-guide/spatialdata/rasters.md#select-the-base-array) to look
up cell IDs in a mask. Small cells can disappear at coarser resolutions.

## CLI examples

To save the [registered mask and table](#selecting-elements), choose
a fresh output directory. Each affine supplies the first two
rows in XY order. Repeat `--label-files REGION FILE` and
`--labels-to-image REGION A B C D E F` for multiple masks.

```bash
python -m spatialdata_io codex -i run -o cells.zarr \
    --elements table --elements cell_labels --regions reg001 \
    --label-files reg001 reg001_mask.tif --compensation compensated \
    --table-pixel-size-um 0.5 --image-to-table 1 0 0 0 1 0 \
    --table-target cell_labels --scale-factors none
```

The command exits with a failure if a required source is missing or
inconsistent. Reopen `cells.zarr` with `spatialdata.read_zarr` to query
the linked cells.

## References

- [Akoya Processor outputs](https://help.codex.bio/codex/processor/technical-notes/expected-output)
- [Akoya cell measurement fields](https://help.codex.bio/codex/processor/technical-notes/fcs-format)
- [Nolan montage writer](https://github.com/nolanlab/CODEX/blob/529ea4a2ebc796c7a51698f8f695ad2365021f4b/src/main/java/org/nolanlab/codex/upload/driffta/MakeMontage.java#L38-L156)
- [HuBMAP acquisition units](https://github.com/hubmapconsortium/codex-pipeline/blob/23ee6afac99c5b22caf17da03b0018da67f5ed34/README.md#L61-L71)
- [Akoya acquisition samples](https://github.com/hubmapconsortium/codex-metadata-converters/tree/737f4fa15a5dfd126be9d0748647bee26c407dee/converter/examples)
