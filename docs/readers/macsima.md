# MACSima

{func}`spatialdata_io.macsima` reads processed MACS iQ View exports.

## Input

For one region, point it at a folder of **registered, self-contained
OME-TIFFs, one per measurement**. Each emitted plane needs physical
pixel sizes. The reader takes channel annotations from the TIFF headers.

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

The store contains `fullres_image` and its channel annotations.
[Reopen the store](../user-guide/spatialdata/saving.md) or check the
{option}`command options <python -m spatialdata_io macsima --input>`.

### Inspect the result in Python

Continue with `sdata` from the Python tab.

```python
metadata = sdata.attrs["spatialdata_io"]
image_record = metadata["elements"]["fullres_image"]
region = metadata["acquisitions"][image_record["acquisition_id"]]
print(region["frame"], region["spacing_xy_um"])
for channel in image_record["channels"]:
    print(channel["name"], channel["marker"], channel["source"]["cycle"])
```

Each entry describes one channel in image order. The default reads one region
recursively and keeps all measurements, including those with unfamiliar
acquisition types. If separate folders hold different regions, use
[multiple-region mode](#multiple-regions). Raw fields and experiment backups
require processing and registration in MACS iQ View.

## Output

| Product | Contents | Default |
| --- | --- | --- |
| `fullres_image` | Lazy CYX image in the original pixel dtype | Required |
| `nuclei_image` | Lazy CYX subset of matching nuclear stains, including repeats | Explicit |

For one region the product names are the element keys. With
`layout="multiple_regions"`, the reader prefixes each key with the directory's
position in lexical order, starting at one. For example, the second region
produces `region_002_fullres_image`. The order includes empty visible directories
and precedes selection. Selecting B alone from A and B therefore retains
`region_002_`. Adding or removing directories can change these ordinals.

### Import metadata

Look up an image by its exact key in `metadata["elements"]`. Its
`acquisition_id` points to a record in `metadata["acquisitions"]`.
One region uses `region_001`. Each acquisition gives the coordinate
`frame`, `units` (`micrometer`), pixel spacing `spacing_xy_um` in X, Y
order and a `source` with the logical `folder` name and MACS iQ View annotation `profile`.

The image's `channels` list follows the C axis. For example, two DAPI stains
can have different `name` values such as `DAPI (1)` and `DAPI (2)` while
both keep `marker="DAPI"`.

| Channel field | Meaning |
| --- | --- |
| `name`, `marker` | Emitted label and original marker before prefixes or suffixes |
| `image_type` | `stain`, `bleach`, `autofluorescence` or null for an unknown code |
| `fluorophore`, `clone` | Reagent `Fluorochrome` and antibody clone |
| `exposure_ms` | Exposure in milliseconds, including zero |
| `source.cycle`, `source.scan`, `source.file_uuid` | Decimal cycle string, original acquisition code and OME document UUID |
| `source.software`, `source.metadata_version` | Instrument software release and Image `MetadataVersion` |
| `source.preprocessor`, `source.preprocessor_version` | Preprocessor and its release for this measurement |
| `source.position_yx_px` | Declared plane position `[y, x]` in pixels, or null if absent |
| `padding_yx` | Applied zero padding `[[top, bottom], [left, right]]` in native pixels. Omitted when the plane fills the grid |

The external well identifier `well` and region of interest `roi_id` each
appear in the acquisition's `source` when every plane declares the value.
Otherwise each channel's `source` records its own value or null. The reader
determines this scope before filtering. Missing optional annotations are
null (`None` in Python). An explicit position `[0, 0]` remains distinguishable
from a missing position.

Cycles and ROI IDs accept unsigned ASCII decimal text with optional surrounding
whitespace and leading zeros, up to 4,300 digits and 2⁶⁴ − 1. Selection and
ordering use integers. The store uses decimal strings without leading zeros
to preserve every ID in JSON readers with limited numeric precision. Exposure
accepts finite nonnegative decimal numbers, including a decimal point or
exponent, rounded to float64. A missing unit means milliseconds by reader
policy. Other explicit units fail.

`metadata["format_version"]` is present only when all emitted measurements
declare the same `MetadataVersion`. The reader omits unknown annotation
fields and private paths. These records describe the [original import](../user-guide/spatialdata/saving.md#inspect-import-metadata).
Subsetting or renaming images later can leave records out of date.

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

With `elements="all"`, each region contributes `fullres_image`. The reader
adds `nuclei_image` wherever a DAPI stain remains after cycle filtering.
If you supply `nuclei_marker`, that stain must be present in every selected
region.

An explicit nonempty `elements` sequence replaces the defaults. Every product and
selected cycle is required in every requested region. Use exact immediate
directory names in `regions` and nonnegative integer IDs in `cycles`. Duplicate
selections fail. Omission includes all eligible regions and cycles. The following
example reads only cycle 1 of B at native resolution.

```python
from spatialdata_io import macsima

sdata = macsima(
    "experiment",
    elements=("fullres_image",),
    layout="multiple_regions",
    regions=("B",),
    cycles=(1,),
    channel_names="cycle_marker",
    scale_factors=(),
)
image_record = sdata.attrs["spatialdata_io"]["elements"]["region_002_fullres_image"]
names = [channel["name"] for channel in image_record["channels"]]
```

With the illustrated directory order and cycle 1 stains CD3 and DAPI,
`names` contains `R1 CD3` and `R1 DAPI` in that order.

For `nuclei_image`, `nuclei_marker` matches the original `marker` exactly.
Use `DAPI` (the default) even if the display label is `R1 DAPI` or `DAPI (1)`.
The nuclear image keeps its C axis even for a single stain. Selecting it
leaves the full image unchanged. To keep only the first and last repeated
stains for analysis, select those positions downstream on the nuclear C axis.

Every read returns images. Metadata-only conversion and separate AnnData
panel tables are unavailable. For each emitted plane, the reader checks
calibration and any declared fluorophore, clone and exposure. An invalid CD3 exposure or
conflicting clone fails a full image read. A nuclear-only DAPI read skips
those CD3 fields. Region identity checks still apply to every measurement.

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
origin and extent.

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
  in `source.scan`. They never receive a bleach suffix or enter the nuclear image,
  even if the vendor text is literally `bleach` or `stain`. Missing or blank
  acquisition types still fail. Tests for `BleachCycle`, `AF`, unknown codes
  and position-aware padding use synthetic data.
- Channels are ordered by numeric cycle, marker with the `_background` bleach
  suffix and lexical relative path. Ties imply no chronology. The optional cycle
  prefix is applied before numbering repeated labels, including the first, as
  `DAPI (1)`, `DAPI (2)` and so on. Selecting different cycles can change
  numbering. A collision with a real marker fails.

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
    --elements fullres_image \
    --layout multiple_regions --regions B --cycles 1 \
    --channel-names cycle_marker --scale-factors none
```

## References

Miltenyi Biotec describes the [raw acquisition files in section 3.1.3 of the software manual](https://static.miltenyibiotec.com/asset/150655405641/document_1himiastl16uff4a1hnierro6n?content-disposition=inline#page=26) and [registration in MACS iQ View](https://static.miltenyibiotec.com/asset/150655405641/document_pqr9fnu8q962n9lcl510jc9j7u/MACS_iQ_View_Analysis_Software_MACSima_Imaging_Platform_appnote#page=1).

The [OME-TIFF specification](https://ome-model.readthedocs.io/en/stable/ome-tiff/specification.html#the-tiffdata-element) defines plane mappings. The [OME schema](https://www.openmicroscopy.org/Schemas/Documentation/Generated/OME-2016-06/ome_xsd.html) defines Plane positions.
The [MACSima discussion of position units](https://github.com/scverse/spatialdata-io/issues/419#issuecomment-5728709320) describes integer pixel positions in processed exports. The reader follows the [padding convention for different image dimensions](https://github.com/scverse/spatialdata-io/pull/371) and also aligns equally sized planes.

The supported annotation profiles reflect observations on [OMAP-10](https://doi.org/10.5281/zenodo.7875938) and [OMAP-23](https://doi.org/10.5281/zenodo.14008816). For smaller examples, use the [OMAP-10](https://doi.org/10.5281/zenodo.18196366) and [OMAP-23](https://doi.org/10.5281/zenodo.18196452) derivatives.
