# MACSima

{func}`spatialdata_io.macsima` reads processed MACS iQ View exports.

## Input

For one region, point it at a folder of **registered, self-contained
OME-TIFFs, one per measurement**. The reader builds a channel table
from the annotations in these files. You need no separate metadata file.

## Quick conversion

Choose one method and a new output directory. Keep the input available
until writing finishes.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import macsima

sdata = macsima("run")
sdata.write("sample.zarr")
```
:::
:::{tab-item} Command line
:sync: cli

```bash
python -m spatialdata_io macsima -i run -o sample.zarr
```
:::
::::

The store contains `fullres_image` and its `channel_table`.
[Reopen the store](../user-guide/spatialdata/saving.md) or check the
{option}`command options <python -m spatialdata_io macsima --input>`.

### Inspect the result in Python

Continue with `sdata` from the Python tab.

```python
channels = sdata.tables["channel_table"].var
measurements = channels[["marker", "cycle", "image_type"]]
```

Each row describes one channel of `sdata.images["fullres_image"]` in
image order. The default reads one region recursively and keeps all measurements,
including those with unfamiliar acquisition types. If separate folders hold different
regions, use [multiple-region mode](#multiple-regions). Raw fields and
experiment backups require processing and registration in MACS iQ View.

## Output

| Product | Contents | Default |
| --- | --- | --- |
| `fullres_image` | Lazy CYX image in the original pixel dtype | Required |
| `channel_table` | Channel metadata in image order | Required |
| `nuclei_image` | Lazy CYX subset of matching nuclear stains, including repeats | Explicit |
| `nuclei_channel_table` | Channel metadata in nuclear image order | Explicit |

For one region the product names are the element keys. With
`layout="multiple_regions"`, the reader prefixes each key with the directory's
position in lexical order, starting at one. For example, the second region
produces `region_002_fullres_image`. The order includes empty visible directories
and precedes selection. Selecting B alone from A and B therefore retains
`region_002_`. Adding or removing directories can change these ordinals.

### AnnData tables

Use `table.var` for the channel metadata. Its index holds the unique display
labels in image channel order. Each table has zero observations, `X=None`
and no spatial link. You can read it independently.

| Column | Type and meaning |
| --- | --- |
| `marker` | Biological marker text without display suffixes or cycle prefix |
| `cycle` | Acquisition cycle, uint64 |
| `image_type` | `stain`, `bleach`, `autofluorescence` or the original unknown acquisition code |
| `well` | External well identifier as text |
| `roi_id` | Region of interest identifier, nullable UInt64 |
| `fluorophore` | Optical label from the reagent's `Fluorochrome` |
| `clone` | Antibody clone as text |
| `exposure_ms` | Exposure time in milliseconds, float64 |

Missing optional text and ROI values use pandas missing values. Missing exposure
is NaN. Cycles and ROI IDs accept unsigned ASCII decimal text with optional
surrounding whitespace and leading zeros, up to 4,300 digits and 2⁶⁴ − 1. Exposure
accepts finite nonnegative decimal numbers, including a decimal point or exponent,
rounded to float64. A missing unit means milliseconds by reader policy. Other
explicit units fail.

## Supported layouts

### Single region

```text
run/
├── CD3.ome.tif
└── stains/
    └── DAPI.tiff
```

### Multiple regions

```text
experiment/
├── A/
│   └── CD3.tif
└── B/
    ├── CD3.tif
    ├── DAPI.tif
    └── DAPI_bleach.tif
```

Each immediate directory is a separate region. Files at the root are ignored. Both
layouts accept case-insensitive `.tif` and `.tiff` suffixes. Filenames carry no
scientific meaning. Discovery ignores dot-prefixed entries and `__MACOSX`
directories and skips nested directory links. The default strict policy confines
resolved files and selected region directories to the input root. Use
`path_policy="relaxed"` for externally staged links.

Identify the export profile by its OME Image annotations. Both profiles work
with both folder layouts. The producer version alone cannot identify the profile.

| Profile | Example producer | Measurement identity |
| --- | --- | --- |
| `MICS cycle type` | OMAP-10, v0.15.3 | Image `MICS cycle ID`, `ROI ID` and Channel `Cycle`. Split the screen reagent name once at `__` for marker and optional clone. |
| `ScanType` | OMAP-23, 1.1.1 | Image `Cycle`, `RoiId` and Channel `Cycle`. Prefer reagent `Biomarker` and fall back to Channel `Dye`. Reagent and Channel `Clone` must agree when used. |

## Selecting elements

With `elements="all"`, read the image and channel table per region. Also return a
nuclear image and nuclear channel table wherever a DAPI stain remains after cycle
filtering. If you supply `nuclei_marker`, that marker must be present in every
selected region.

An explicit nonempty `elements` sequence replaces the defaults. Every product and
selected cycle is required in every requested region. Use exact immediate
directory names in `regions` and nonnegative integer IDs in `cycles`. Duplicate
selections fail. Omission includes all eligible regions and cycles. The following
example reads only cycle 1 of B at native resolution.

```python
from spatialdata_io import macsima

sdata = macsima(
    "experiment",
    elements=("fullres_image", "channel_table"),
    layout="multiple_regions",
    regions=("B",),
    cycles=(1,),
    channel_names="cycle_marker",
    scale_factors=(),
)
names = sdata.tables["region_002_channel_table"].var_names.tolist()
```

With the illustrated directory order and cycle 1 stains CD3 and DAPI, the keys are
`region_002_fullres_image` and `region_002_channel_table`. The labels in
`names` are `R1 CD3` and `R1 DAPI` in that order.

For nuclear products, `nuclei_marker` matches the exact `var["marker"]`
value. Use `DAPI` (the default) even if `var_names` shows `R1 DAPI` or
`DAPI (1)`. At least one matching stain must remain in each region after
cycle selection. A nuclear series stays on C
even for a single stain. Requesting this subset leaves the full products
unchanged. To keep only the first and last repeated stains for analysis, select
those positions downstream on the nuclear C axis.

Image-only reads ignore optional table annotations such as exposure. Table-only
reads need a valid plane mapping but can omit pixel spacing. They accept only
default raster options. Malformed OME declarations can still prevent a read.

## Coordinates and transformations

Single-region images use `global` in micrometres. Multiple regions use independent
local frames such as `region_002`, even when only one region is selected. Full and
nuclear images share their region's frame.

The origin is the upper left pixel edge. Scale maps X and Y pixel coordinates into
micrometres. At 0.17 µm per pixel, the centre of row 2, column 4 maps to (0.765,
0.425) µm. Physical sizes must be positive, square and consistent across
participating planes. The reader accepts µm (the OME default) and nm and rejects
unrepresentable extents or centres.

Participating planes must share a dtype and use default orientation. The reader
interprets OME `PositionX` and `PositionY` as the upper left corner of each
processed plane in pixels. Both must be integral, in `pixel` units and smaller
than 2⁵³ in absolute value. Partial pairs and physical stage coordinates fail.
If both values are absent, the reader uses (0, 0) and warns if other planes
declare positions. With no positions, all upper left corners coincide.

The image spans the smallest rectangle covering the selected planes. Subtract
the minimum X and Y from each position to find its column and row in the
image. For example, planes starting at (−3, 4) and (2, 1) begin at column 0,
row 3 and column 5, row 0 respectively. This applies even to equally sized
planes. The reader warns when it pads uncovered pixels with zeros. These zeros
are outside the measurement. No resampling or stitching takes place.

When both images are requested, the nuclear image uses the full image grid.
When only the nuclear image is requested, its grid covers just the matching
stains. Changing the selected cycles or images can therefore change the local
origin and extent. Table selection has no effect on the grid.

## Format-specific behavior

- Each file must contain one OME Image, one single-sample Channel, one YX plane
  and one top-level IFD. One local `TiffData` block must address IFD 0. OME
  defaults are accepted. A declared block UUID must match the document UUID,
  including for renamed files. A Plane record, when present, must declare zero C,
  Z and T indices. Reduced SubIFDs may be present.
- The reader follows direct `AnnotationRef` links on the relevant Image, Channel,
  Reagent and Instrument. Unreferenced maps cannot supply fields. Missing,
  ambiguous or dangling required references fail. Ordinary non-OME previews and
  automatically discovered empty directories produce warnings. Recognizable
  damaged OME documents, explicitly requested empty directories and regions
  without measurements fail.
- Known experiment, plate and well UUIDs, well coordinates, external well
  identifier, numeric ROI and profile must agree within a region before cycle
  selection. Duplicate files and document UUIDs fail. Repeated cycle declarations
  must agree numerically.
- `AntigenCycle` and `S` denote stains, `BleachCycle` and `B` denote bleach, and
  `AF` denotes autofluorescence. Both public exports contain stains. OMAP-23 also
  includes bleach. The reader uses the same mapping for both profiles.
  Unfamiliar nonblank codes trigger a warning and retain their original text
  in `image_type`. They never receive a bleach suffix or enter nuclear products,
  even if the vendor text is literally `bleach` or `stain`. Missing or blank
  acquisition types still fail. Tests for `BleachCycle`, `AF`, unknown codes
  and position-aware padding use synthetic data.
- Channels are ordered by numeric cycle, marker with the `_background` bleach
  suffix and lexical relative path. Ties imply no chronology. The optional cycle
  prefix is applied before numbering repeated labels, including the first, as
  `DAPI (1)`, `DAPI (2)` and so on. Selecting different cycles can change
  numbering. A collision with a real marker fails.
- `sdata.attrs["macsima"]["regions"]["region_001"]` holds the logical folder
  basename, profile, sorted producer and format versions, preprocessor names and
  versions, and the frame and unit for images. Under `products`, every emitted key
  has an ordered `channels` list with `name` and `file_uuid` (null if absent).
  An unfamiliar code also appears under `unrecognized_image_type`. Each
  padded image channel records `padding_yx` as
  `[[top, bottom], [left, right]]` in native pixels. Omitted padding means
  the plane already covers the image. Table records omit padding.
  `sdata.attrs["spatialdata_io"]["format_version"]` is present only when
  all emitted measurements declare the same `MetadataVersion`. Unknown annotation fields and private paths are omitted.

## Performance and memory

Headers and channel metadata are read immediately. Image pixels stay lazy,
so keep the files available until computation or writing finishes. A crop
can decode neighboring tiles or a whole plane stored in one compressed strip.

Use `scale_factors=()` to keep just the native resolution.
See [image chunks and pyramids](../user-guide/spatialdata/rasters.md).

## CLI examples

This command matches the Python selection above. Repeat `--elements`, `--regions`
and `--cycles` for additional values.

```bash
python -m spatialdata_io macsima -i experiment -o selected.zarr \
    --elements fullres_image --elements channel_table \
    --layout multiple_regions --regions B --cycles 1 \
    --channel-names cycle_marker --scale-factors none
```

## References

Miltenyi Biotec describes the [raw acquisition files in section 3.1.3 of the software manual](https://static.miltenyibiotec.com/asset/150655405641/document_1himiastl16uff4a1hnierro6n?content-disposition=inline#page=26) and [registration in MACS iQ View](https://static.miltenyibiotec.com/asset/150655405641/document_pqr9fnu8q962n9lcl510jc9j7u/MACS_iQ_View_Analysis_Software_MACSima_Imaging_Platform_appnote#page=1).

The [OME-TIFF specification](https://ome-model.readthedocs.io/en/stable/ome-tiff/specification.html#the-tiffdata-element) defines plane mappings. The [OME schema](https://www.openmicroscopy.org/Schemas/Documentation/Generated/OME-2016-06/ome_xsd.html) defines Plane positions.
The [MACSima discussion of position units](https://github.com/scverse/spatialdata-io/issues/419#issuecomment-5728709320) describes integer pixel positions in processed exports. The reader follows the [padding convention for different image dimensions](https://github.com/scverse/spatialdata-io/pull/371) and also aligns equally sized planes.

The supported annotation profiles reflect observations on [OMAP-10](https://doi.org/10.5281/zenodo.7875938) and [OMAP-23](https://doi.org/10.5281/zenodo.14008816). For smaller examples, use the [OMAP-10](https://doi.org/10.5281/zenodo.18196366) and [OMAP-23](https://doi.org/10.5281/zenodo.18196452) derivatives.
