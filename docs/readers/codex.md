# CODEX

{func}`spatialdata_io.codex` reads processed CODEX images, cell measurements
or both. For a standalone scan, use [Akoya QPTIFF](akoya_qptiff.md).

## Input

Pass a [processed directory](#supported-layouts) to find images and tables,
or a single export to choose its companions yourself. The example needs
only a compensated [Processor table](#akoya-processor-images-and-tables)
for region `reg001`.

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
[Reopen the store](../user-guide/spatialdata/saving.md#reopen-the-store) or check the
{option}`command options <python -m spatialdata_io codex --input>`.

**Circles mark cell centres** with a radius of one table pixel.
To overlay them on an image, supply a measured [image-to-table transform](#calibration-and-registration).
To query cell extents, [link the table to a registered mask](#link-segmented-cells-to-a-mask).

### Inspect the result in Python

Use `sdata` from the Python tab or set `sdata = stored` after reopening.

```python
table = sdata.tables["reg001_table"]
centres = table.obs[["cell_id", "x", "y"]]
print(centres.head())
```

Compare the IDs and XY positions with the compensated export. Positions
are in region-wide table pixels, even if you supply a physical scale.

## Output

| Product | Flat key | Numbered example | Representation |
| --- | --- | --- | --- |
| Expression | `table` | `reg001_table` | Eager AnnData linked to one spatial target |
| Centroids | `cell_circles` | `reg001_cell_circles` | Radius-one display circles in native cell pixels |
| Segmentation | `cell_labels` | `reg001_cell_labels` | Lazy YX integer instances |
| Reference | `fullres_image` | `reg001_fullres_image` | Lazy CYX intensities in source dtype |

Numbered regions keep their `regNNN_` prefix when selected alone. Circles
follow the table name and masks follow the image name. A numbered table
can therefore link to an unprefixed mask.

### AnnData tables

- `X` contains CSR intensities in source cell and feature order. CSV uses
  float64 and FCS preserves native widths where possible. Compensated
  intensities may be negative.
- `obs_names` are zero-based row numbers. `obs["region"]` names the target
  and `obs["cell_id"]` identifies the instance. Other annotations include
  `x`, `y`, optional tile coordinates and `size` (voxel count).
- `var_names` identify cycle and channel. When available, `var["marker"]`
  keeps Akoya long labels or FCS `$PnS` labels, including repeats.
  Image channel labels are independent.

## Selecting elements

`codex("run")` reads available images and tables with circles. If both
signals exist, choose `compensation="compensated"` or `"uncompensated"`,
or select one `cell_table_file` instead. Use `elements="all"` to include
masks supplied in `label_files`. Otherwise, supplying masks requires
an explicit `cell_labels` selection.

**An explicit table request must include its target.** Choose a
[sequence of products](../user-guide/spatialdata/selection.md) to replace the defaults.

| Task | `elements` | Required sources |
| --- | --- | --- |
| Read an image | `("fullres_image",)` | Stitched TIFF, marker planes, montage or [associated scan](#qptiff-references) |
| Plot centres | `("cell_circles",)` | Valid cell table with IDs, region and XY |
| Link measurements to centres | `("table", "cell_circles")` | Full cell measurements |
| Read masks | `("cell_labels",)` | `label_files` and each reference grid |
| Link measurements to masks | `("table", "cell_labels")` | One table, mask and reference grid, plus registration and label target |

Add `fullres_image` to any request. Explicit image and cell products must
exist in every selected region. `regions` sets the order and subset.
Otherwise the reader uses lexical order across the requested families.
Masks may cover a subset. For masks alone, `regions` must match the mapping.

### Link segmented cells to a mask

Here the [Processor](#akoya-processor-images-and-tables) mask, image and
cell pixels coincide. Replace the identity transform and 0.5 µm per table
pixel with your measured values. The reader needs the image header
even though the store will contain only `reg001_table` and `reg001_cell_labels`.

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
print(instances.head())
```

Each `cell_id` should match the corresponding integer in the
[native mask](../user-guide/spatialdata/rasters.md#select-the-base-array).
Check that both came from the same segmentation. The reader checks
uniqueness and dtype range without scanning pixels. IDs are uint64 and
must be positive with a mask. Otherwise zero is allowed.

To keep both targets, add `cell_circles`. The table annotates circles
unless you set `table_target="cell_labels"`, which requires
`image_to_table` for one region. Key `label_files` and `labels_to_image`
by **image** selector. For `reg001` cells and an anonymous TIFF, use
`regions=("reg001",)` and `label_files={"flat": "mask.tif"}`.
For that mask alone select `regions=("flat",)`.

## Save linked cells on the command line

Save the [registered mask and table](#link-segmented-cells-to-a-mask).
Affines take the first two matrix rows in XY order.

```bash
python -m spatialdata_io codex -i run -o cells.zarr \
    --elements table --elements cell_labels --regions reg001 \
    --label-files reg001 reg001_mask.tif --compensation compensated \
    --table-pixel-size-um 0.5 --image-to-table 1 0 0 0 1 0 \
    --table-target cell_labels --scale-factors none
```

## Coordinates and transformations

### Calibration and registration

Choosing a reference leaves the image and cells in separate frames.
For example, a calibrated Fusion scan and uncalibrated cells use `image_um`
and `table_pixels`. Matching dimensions cannot establish registration.

- Set `table_pixel_size_um` or pass an `experiment_file` with
  `xyResolution` (nm per pixel), `zPitch`, `tileWidth` and `tileHeight`.
  If supplying both, use exactly `xyResolution / 1000`. Calibrated tables
  add float64 XY micrometres in `obsm["spatial"]`. Circles keep native XY.
- `labels_to_image` maps mask pixels to image pixels. Omit it only for
  coincident grids of equal size. `image_to_table` maps image pixels to
  native table pixels. For labels the reader applies these mappings in
  that order, then scales to micrometres if calibrated. Affines must
  be invertible with finite inverses and finite transformed extents.
- A single calibrated population or lone calibrated image uses `global`.
  Uncalibrated images use `image_pixels`. Multiple regions have independent
  frames such as `reg001_table_um` and `reg001_image_pixels`.
  Unregistered [QPTIFF placement](akoya_qptiff.md#coordinates-and-transformations)
  can share `global` across scans of one slide. Registration overrides
  placement while preserving the original sampling and stage metadata.

## Performance and memory

Allow memory for the complete annotations and sparse intensity array.
Each CSV record must fit in 1 MiB. Selecting only circles skips CSV
intensities and extra annotations. FCS events are read in full in either mode.

Keep TIFFs available through computation or writing. A crop can decode
whole tiles, strips or a single-strip frame. Use [native resolution](../user-guide/spatialdata/rasters.md)
for mask IDs because small cells can disappear at coarser levels.

## Supported layouts

Relative overrides start at the input directory or file's parent.
Absolute paths are allowed. For staged links see [path policy](../user-guide/spatialdata/paths.md).
File overrides select one region.

### Flat exports

```text
region/
├── cells.csv             # or cells.fcs
├── stitched.ome.tif      # optional
├── mask.tif              # explicit only
└── experiment.json       # explicit only
```

Use `flat` for anonymous exports. Select `cell_table_file` or
`fullres_image_file` to resolve competing files. TIFF, OME-TIFF, BigTIFF
and BTF are supported.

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

Regional files also work at the root. The processing folder is optional.
The reader identifies marker planes and montages from the stem after removing
the TIFF, OME-TIFF or BTF suffix. Both `ch` and `cha` identify a stitched
channel. A selected `regNNN_cyc…` plane must give positive cycle and channel
numbers and a marker name. Marker planes must share shape, dtype and any declared physical spacing.
Channels follow numeric cycle then channel order. Repeated markers keep
their original names in metadata. Display
labels `DAPI`, `DAPI`, `DAPI-1` become `DAPI`, `DAPI-2`, `DAPI-1`.

### Nolan Uploader montages

```text
run/
└── bestFocus/stitched/
    ├── reg001_montage.tif
    └── channelNames.txt
```

Montages can also sit in `bestFocus`, `stitched` or the root.
Complete ImageJ labels take precedence over the nearest `channelNames.txt`.
When both are absent, labels start at `cyc001_ch001`.
Convert tile-local segmentations to regional coordinates first.
The reader rejects [acquisition tiles](https://help.codex.bio/codex/processor/technical-notes/expected-input)
such as `1_00001_Z001_CH1.tif` and [Processor tiles](https://help.codex.bio/codex/processor/technical-notes/expected-output)
such as `reg001_X01_Y01_t005_z003_c001.tif` as stitched references.

For [sample 6371v1](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD859),
select the sample folder and first region.

```python
from spatialdata_io import codex

sdata = codex("stitched/6371v1", elements=("fullres_image",), regions=("reg001",))
sdata.write("montage.zarr")
```

```bash
python -m spatialdata_io codex -i stitched/6371v1 -o montage.zarr \
    --elements fullres_image --regions reg001
```

### QPTIFF references

```text
run/
├── Sample_reg001.qptiff
├── Sample_reg001.er.qptiff
└── Sample_reg001_compensated.csv
```

For CODEX Instrument Manager (CIM), the directory above selects the
extended encoding and returns `reg001_fullres_image`, `reg001_table` and
`reg001_cell_circles`. Choose `fullres_image_file` for a specific encoding.
A direct CIM file needs `cell_table_file`. To read only the CIM image or
mask, pass a directory with a matching numbered table name, regional
marker set or `stitched/regNNN/` parent.

For **PhenoCycler-Fusion**, supply `fullres_image_file` alongside cells.

```python
from spatialdata_io import codex

sdata = codex(
    "run",
    cell_table_file="reg007_compensated.csv",
    fullres_image_file="Slide_Scan1.qptiff",
)
sdata.write("fusion.zarr")
```

```bash
python -m spatialdata_io codex -i run -o fusion.zarr \
    --cell-table-file reg007_compensated.csv --fullres-image-file Slide_Scan1.qptiff
```

Here `fullres_image` pairs with `reg007_table`. Use `Slide_Scan1` for its
mask. Multiple unnumbered scans get `scan_001_`, `scan_002_`, etc. in
lexical stem order before selection. Direct files and external overrides
have a one-file inventory.

The tested layouts include FCS 3.1 float32 events, Akoya tonsil CSV,
CIM, Fusion 1 and 2 references, and experiments declaring `version` values
`1.5.0.38` and `1.7.0.6`. The files and their fields identify the layout.

## File selection and measurement columns

:::{dropdown} How does CODEX choose among matching files?

- A CSV/FCS pair with the same directory and case-insensitive stem uses
  CSV. Duplicate encodings fail. Logical link names determine format and
  signal. Use explicit overrides for different sample prefixes or an
  anonymous file with several possible owners. Conflicting numbered
  regions, parent folders or segmentation runs fail.
- Discovery skips `channels.csv`, panels ending in `.channels.csv`,
  `_channels.csv` or `-channels.csv`, and `channelNames_report.csv`,
  `tilemap.csv` and `regionmap.csv`, ignoring case. Select a matching
  table explicitly. TIFF suffixes `_mask` and `_labels` exclude intensities.
- A mask, panel or anonymous `cells.csv` alone cannot establish CIM
  ownership for an image-only read. An explicitly paired flat table
  can establish it when reading cells. Choose `fullres_image_file`
  if marker planes compete with the scan.
:::

:::{dropdown} Which CSV and FCS fields are required?

Use unique named `cell_id`, `region`, `x`, `y` and at least one complete
`cyc<digits>_ch<digits>` feature in any order. Extra columns such as
`cyc001_ch002_note` remain annotations. Processor cycle and channel numbers
are positive. Plain flat CSV also accepts zero. The reader keeps the original
field spelling but compares cycle and channel numbers without leading zeros.
A table containing both `cyc1_ch02` and `cyc001_ch2` repeats one measurement
and fails, even when selecting only circles.

- CSV uses one physical header line. Qualify all fields as
  `short_name:long_label` or keep required and cycle names plain. Quoted
  commas, multiline data and empty text annotations are allowed. Empty
  required fields and NULs fail. IDs accept unsigned decimal or hexadecimal
  integers with surrounding spaces or tabs. Coordinates and expression
  must be finite float64.
- Use one literal CSV region per table. `001`, `1` and `reg001` can each
  identify region 1. Flat CSV also permits `0`. Numeric FCS regions must
  be positive integers. FCS requires a six-byte identifier such as `FCS3.1`,
  one list-mode dataset, consistent counts, ordered unique PnN fields
  and optional matching PnS markers.
:::

:::{dropdown} How are montage and TIFF channels ordered?

The reader emits the channels of each cycle together. For example,
a `2 × 3 × Y × X` stack with labels `A B C D E F` keeps that order for
`TCYX`. For a channel-major TIFF export or a `data_axes="CTYX"` override,
the pixels and labels move together to `A D B E C F`.
Repeated labels receive the same suffixes as Processor markers after reordering.
Processor markers and montage labels must be printable and portable.
Labels such as `F4/80` are valid. Absolute paths and URLs fail.

Supply one name per stored plane in `channelNames.txt` (up to 1 MiB,
UTF-8 or BOM-marked UTF-16). Keep it beside the montage or in an
ancestor up to the input root. Spaces count and tabs fail.

For multiple TIFF series specify `tiff_series`. `data_axes` names every
axis. S becomes channels and unrelated axes must be singleton. OME spacing
requires the original XY meaning. Flat RGB and RGBA use colour names.
Other channels use OME names or IDs, sample-qualified names or positions.
Neither option applies to QPTIFF. Mask and reference must have absent or
top-left orientation. Export a single series if orientation is ambiguous.
:::

## Import metadata

The table keeps the literal region in `uns["spatialdata_io_source_region"]`,
known signal in `uns["spatialdata_io_compensation"]` and an associated mask
in `uns["spatialdata_io_mask_region"]` when linked to circles.

:::{dropdown} Find the source grid and channel annotations

For the Processor image, follow the [import record](../user-guide/spatialdata/saving.md#inspect-import-metadata).

```python
from spatialdata_io import codex

sdata = codex("run", elements=("fullres_image",), regions=("reg001",))
metadata = sdata.attrs["spatialdata_io"]
image = metadata["elements"]["reg001_fullres_image"]
grid = metadata["acquisitions"][image["acquisition_id"]]
channels = image["channels"]
print(grid["frame"], grid["units"], channels[0]["name"])
```

- `grid` gives `source.shape_yx` and available `slide_id`, `spacing_xy_um`
  and `image_to_table`. Masks share the `acquisition_id` and record
  `labels_to_image`. QPTIFF uses the [Akoya scan fields](akoya_qptiff.md#import-metadata).
- `channels` follows C order. Processor planes keep `marker`, `source_name`
  and decimal `source.cycle` and `source.channel`. Montages derive one-based
  `cycle` and `channel` and preserve supplied labels in `source_name`.
  For flat TIFFs use the native C axis.
- Table entries retain `region_id` and `source.fcs_version` when known.
  A flat CSV may have no entry. Circles alone also retain `source.region`.
  Look for an experiment release under `dataset.source.experiment.version`.
:::

## References

- [Akoya Processor outputs](https://help.codex.bio/codex/processor/technical-notes/expected-output)
- [Akoya cell measurement fields](https://help.codex.bio/codex/processor/technical-notes/fcs-format)
- [Nolan montage writer](https://github.com/nolanlab/CODEX/blob/529ea4a2ebc796c7a51698f8f695ad2365021f4b/src/main/java/org/nolanlab/codex/upload/driffta/MakeMontage.java#L38-L156)
- [HuBMAP acquisition units](https://github.com/hubmapconsortium/codex-pipeline/blob/23ee6afac99c5b22caf17da03b0018da67f5ed34/README.md#L61-L71)
- [Akoya acquisition samples](https://github.com/hubmapconsortium/codex-metadata-converters/tree/737f4fa15a5dfd126be9d0748647bee26c407dee/converter/examples)
