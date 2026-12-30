# MACSima

{func}`spatialdata_io.macsima` reads processed MACS iQ View exports.

## Input

Pass a folder of **registered OME-TIFFs** exported from MACS iQ View.
Each file must contain one measurement, including its pixels and physical
pixel size.

Process raw acquisitions and backups in MACS iQ View first. Check that the
channels align before importing them. The reader cannot verify registration.

By default the reader searches recursively and treats the entire folder
as **one region**. If subfolders hold independent regions, use
[`layout="multiple_regions"`](#multiple-regions).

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
[Reopen the store](../user-guide/spatialdata/saving.md#reopen-the-store) or check the
{option}`command options <python -m spatialdata_io macsima --input>`.

### Inspect the result in Python

Use `sdata` from the Python tab or set `sdata = stored` after reopening. Check the XY
spacing in µm and the first few markers against the export.

```python
metadata = sdata.attrs["spatialdata_io"]
image_record = metadata["elements"]["fullres_image"]
region = metadata["acquisitions"][image_record["acquisition_id"]]
print(region["frame"], region["spacing_xy_um"])
for channel in image_record["channels"][:5]:
    print(channel["name"], channel["marker"], channel["source"]["cycle"])
```

## Output

| Product | Contents | Selection |
| --- | --- | --- |
| `fullres_image` | Lazy CYX image in source dtype, including bleach and unfamiliar acquisition types | Default |
| `nuclei_image` | Lazy CYX subset of matching nuclear stains, including repeats | Explicit or discovered with `"all"` |

One region uses these keys. In multiple-region mode the prefix follows
lexical directory order, counting empty visible folders before selection.
Choosing B alone from A and B therefore gives `region_002_fullres_image`.
Adding or removing folders can change the prefix.

## Selecting elements

| Goal | Python selection |
| --- | --- |
| Keep all measurements | Omit `elements` |
| Add a nuclear image wherever DAPI remains | `elements="all"` and leave `nuclei_marker` unset |
| Require DAPI in every region | `elements="all", nuclei_marker="DAPI"` |
| Read only nuclear stains | `elements=("nuclei_image",)` with optional `nuclei_marker` |

The reader filters `cycles` first. It matches the **original stain marker**
exactly, so use `DAPI` even when the displayed channel is `R1 DAPI` or
`DAPI (1)`. Bleach and autofluorescence never enter the nuclear image.
A single matching stain keeps its channel axis.

An [explicit selection](../user-guide/spatialdata/selection.md) requires
every requested product and cycle in every selected region. Use exact,
nonblank folder names and nonnegative integer cycle IDs. Here only cycle 1 of
[region B](#multiple-regions) is read at native resolution.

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
print(names)
```

For cycle 1 stains CD3 and DAPI, expect `R1 CD3`, then `R1 DAPI`.
Channels sort by numeric cycle, marker with any `_background` bleach
suffix, then relative path. Ties imply no chronology. Repeats receive
`(1)`, `(2)`, etc. Changing cycles can change the numbering.

## Select a region and cycle on the command line

This command matches the Python selection above. Repeat `--elements`, `--regions`
and `--cycles` for additional values.

```bash
python -m spatialdata_io macsima -i experiment -o selected.zarr \
    --elements fullres_image \
    --layout multiple_regions --regions B --cycles 1 \
    --channel-names cycle_marker --scale-factors none
```

## Coordinates and transformations

Single-region images use `global` in micrometres. Multiple regions use
independent local frames such as `region_002`, even when selecting just B.
The origin is the upper-left pixel edge. At 0.17 µm per pixel, the centre
of row 2, column 4 maps to (0.765, 0.425) µm.

The reader uses `PositionX` and `PositionY` to place the upper-left corner
of each measurement. Both coordinates must be whole numbers in `pixel`
units. Physical stage coordinates are unsupported. If both positions are
missing, the reader assumes (0, 0). It warns if only some measurements
include positions.

The smallest X and Y among the selected measurements define the grid
origin. For example, two 3 × 3 measurements at (−3, 4) and (2, 1) give
an origin of (−3, 1). Channel A starts at column 0, row 3 and channel B
at column 5, row 0.

```text
       Channel A    Channel B
column 01234567     01234567
row 0  ........     .....BBB
    1  ........     .....BBB
    2  ........     .....BBB
    3  AAA.....     ........
    4  AAA.....     ........
    5  AAA.....     ........
```

The reader warns when it fills gaps (shown as dots) with zeros.
**Padding zeros lie outside the measurement.**

When both images are requested, nuclear stains share the full image grid.
Selecting only nuclear stains or fewer cycles can shift the local origin
and change the extent.

## Performance and memory

Headers and channel metadata are read immediately. Image pixels stay lazy,
so keep the files available until computation or writing finishes. A crop
can decode neighboring tiles or a whole plane stored in one compressed strip.
For some TIFFs, smaller Y chunks can speed up small crops but slow down
writing the complete image.

Use `scale_factors=()` to keep just the native resolution.
See [image chunks and pyramids](../user-guide/spatialdata/rasters.md).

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

Each immediate folder represents a region. Files at the root are ignored
in this mode. Both layouts accept `.tif` and `.tiff` regardless of case.
Discovery skips hidden entries, `__MACOSX` and nested directory links.
See [path policy](../user-guide/spatialdata/paths.md) for staged files.

### Supported exports

The reader recognizes two MACS iQ View export formats from the image
metadata. The software versions below are examples.

| Example export | Software version | Source of marker names |
| --- | --- | --- |
| OMAP-10 | v0.15.3 | Reagent name without the clone suffix |
| OMAP-23 | 1.1.1 | Biomarker name, or the channel dye if the biomarker is missing |

Each measurement needs a cycle number. If both the image and channel
metadata give a cycle number, they must agree.

## Import metadata

In the [inspection example](#inspect-the-result-in-python), `region["source"]`
holds `folder`, `profile` and any `well` or `roi_id` shared by all planes.
Otherwise look for those IDs on individual channels. `channels` follows
the image C axis. Two labels such as `DAPI (1)` and `DAPI (2)` can share
`marker="DAPI"`.

The [import record](../user-guide/spatialdata/saving.md#inspect-import-metadata)
includes `format_version` only when all selected measurements report the
same metadata version. If the reader warns about an unfamiliar version,
check the channel names, cycle numbers and pixel sizes against your export.

:::{dropdown} Channel fields and acquisition codes

| Channel field | Meaning |
| --- | --- |
| `name`, `marker` | Emitted label and original marker before prefixes or suffixes |
| `image_type` | `stain`, `bleach`, `autofluorescence` or null for an unknown code |
| `fluorophore`, `clone` | Reagent `Fluorochrome` and antibody clone |
| `exposure_ms` | Exposure from the channel metadata in milliseconds, including zero. A missing unit defaults to milliseconds. |
| `source.cycle`, `source.scan`, `source.file_uuid` | Decimal cycle string, original acquisition code and OME document UUID |
| `source.software`, `source.metadata_version` | Instrument software release and Image `MetadataVersion` |
| `source.preprocessor`, `source.preprocessor_version` | Preprocessor and its release for this measurement |
| `source.position_yx_px` | Declared plane position `[y, x]` in pixels, or null if absent |
| `padding_yx` | Applied zero padding `[[top, bottom], [left, right]]` in native pixels. Omitted when the plane fills the grid |

`AntigenCycle` and `S` mean stain, `BleachCycle` and `B` mean bleach,
and `AF` means autofluorescence. The reader warns about unfamiliar codes
and keeps them in `source.scan`. A blank or missing code stops the import.
OMAP-23 includes bleach measurements. Tests for `BleachCycle`, `AF`,
unknown codes and padding based on positions use synthetic examples.

Missing optional annotations are null. Cycles and ROI IDs are decimal
strings without leading zeros. The reader omits unknown fields and private paths.
:::

## Image requirements

Within each region, selected images must have the same data type, the
standard top-left orientation and square pixels of the same size.
The reader converts physical pixel sizes to micrometres. For example,
170 nm and 0.00017 mm both give 0.17 µm per pixel. If the unit is
missing, the reader assumes µm.

If you select only nuclear stains, the reader skips exposure, clone and
pixel size checks for other markers. It still checks that all measurements
belong to the same region.

:::{dropdown} Troubleshooting an import

- Check that each OME-TIFF contains a single 2D image for one channel.
  Damaged OME-TIFFs stop the import.
- Keep measurements from different experiments, plates, wells or regions
  in separate folders. Use [multiple-region mode](#multiple-regions) to
  import those folders together.
- Check for duplicate files or conflicting region IDs in the same folder.
  Within each measurement, check for conflicting cycle numbers or exposure
  times. Exposure times must be nonnegative and any explicit unit must be `ms`.
- If an image has a [position](#coordinates-and-transformations), check
  that both X and Y are given in whole pixels.
- The reader warns and skips TIFF previews without OME metadata and
  empty folders found during region discovery. Each region you explicitly
  select must contain at least one measurement.
:::

## References

Miltenyi Biotec describes the [raw acquisition files in section 3.1.3 of the software manual](https://static.miltenyibiotec.com/asset/150655405641/document_1himiastl16uff4a1hnierro6n?content-disposition=inline#page=26) and [registration in MACS iQ View](https://static.miltenyibiotec.com/asset/150655405641/document_pqr9fnu8q962n9lcl510jc9j7u/MACS_iQ_View_Analysis_Software_MACSima_Imaging_Platform_appnote#page=1).

The [OME-TIFF specification](https://ome-model.readthedocs.io/en/stable/ome-tiff/specification.html#the-tiffdata-element) defines plane mappings. The [OME schema](https://www.openmicroscopy.org/Schemas/Documentation/Generated/OME-2016-06/ome_xsd.html) defines Plane positions.
The [MACSima discussion of position units](https://github.com/scverse/spatialdata-io/issues/419#issuecomment-5728709320) describes integer pixel positions in processed exports. The reader follows the [padding convention for different image dimensions](https://github.com/scverse/spatialdata-io/pull/371) and also aligns equally sized planes.

The supported annotation profiles reflect observations on [OMAP-10](https://doi.org/10.5281/zenodo.7875938) and [OMAP-23](https://doi.org/10.5281/zenodo.14008816). For smaller examples, use the [OMAP-10](https://doi.org/10.5281/zenodo.18196366) and [OMAP-23](https://doi.org/10.5281/zenodo.18196452) derivatives.
