# MACSima

{func}`spatialdata_io.macsima` reads processed MACS iQ View exports.

## Input

Pass a folder of **registered, self-contained OME-TIFFs**, one per
measurement with physical pixel sizes. Process raw fields and backups
in MACS iQ View first.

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

OME `PositionX` and `PositionY` locate the upper-left corners of processed
planes in pixels. An absent pair means (0, 0). Mixing declared and missing
positions triggers a warning.

The grid covers the selected planes. Subtract their minimum X and Y to
locate each plane. For example, planes starting at (−3, 4) and (2, 1)
begin at column 0, row 3 and column 5, row 0 respectively. The reader
warns when padding gaps. **Padding zeros lie outside the measurement.**

When both images are requested, nuclear stains share the full image grid.
Selecting only nuclear stains or fewer cycles can shift the local origin
and change the extent.

## Performance and memory

Headers and channel metadata are read immediately. Image pixels stay lazy,
so keep the files available until computation or writing finishes. A crop
can decode neighboring tiles or a whole plane stored in one compressed strip.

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

Both layouts support two profiles identified by OME Image annotations.

| Profile | Example producer | Measurement identity |
| --- | --- | --- |
| `MICS cycle type` | OMAP-10, v0.15.3 | Image `MICS cycle ID`, `ROI ID` and Channel `Cycle`. Split the screen reagent name once at `__` for marker and optional clone. |
| `ScanType` | OMAP-23, 1.1.1 | Image `Cycle`, `RoiId` and Channel `Cycle`. Prefer reagent `Biomarker` and fall back to Channel `Dye`. Reagent and Channel `Clone` must agree when used. |

## Import metadata

In the [inspection example](#inspect-the-result-in-python), `region["source"]`
holds `folder`, `profile` and any `well` or `roi_id` shared by all planes.
Otherwise look for those IDs on individual channels. `channels` follows
the image C axis. Two labels such as `DAPI (1)` and `DAPI (2)` can share
`marker="DAPI"`.

:::{dropdown} Channel fields and acquisition codes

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

`AntigenCycle` and `S` mean stain, `BleachCycle` and `B` mean bleach,
and `AF` means autofluorescence. Unfamiliar codes warn and remain in
`source.scan`. Blank or missing codes fail. OMAP-23 includes bleach.
`BleachCycle`, `AF`, unknown codes and position-aware padding have
synthetic coverage.

Missing optional annotations are null. Cycles and ROI IDs are decimal
strings without leading zeros. The [import record](../user-guide/spatialdata/saving.md#inspect-import-metadata)
includes `format_version` only if all emitted measurements declare the
same `MetadataVersion`. Unknown fields and private paths are omitted.
:::

## Check OME measurements

Emitted planes need a common dtype, default orientation and matching
positive square pixels in µm (OME default) or nm. A nuclear-only read
skips exposure, clone and calibration checks for other markers. Region
identity still applies to every measurement.

:::{dropdown} Troubleshoot OME exports, skipped files and conflicting declarations

- Use one OME Image, single-sample Channel, YX plane and top-level IFD
  per file. One local `TiffData` block addresses IFD 0. Defaults and reduced
  SubIFDs are allowed. A declared block UUID must match the document.
  Plane C, Z and T indices must be zero.
- Direct `AnnotationRef` links must resolve unambiguously. Non-OME previews
  and automatically discovered empty folders warn. Damaged OME, explicitly
  requested empty folders and regions without measurements fail.
- Experiment, plate, well, ROI and profile declarations must agree within
  a region. Duplicate files, document UUIDs and collisions between generated
  labels and real markers fail.
- Supply integral XY positions together in `pixel` units, each below 2⁵³
  in absolute value. Physical stage coordinates are unsupported.
- Cycle and ROI IDs accept unsigned ASCII decimal text with surrounding
  whitespace and leading zeros, up to 4,300 digits and 2⁶⁴ − 1. Exposure
  accepts finite nonnegative float64 decimals including exponents. A
  missing unit means milliseconds. Explicit units must be `ms`.
:::

## References

Miltenyi Biotec describes the [raw acquisition files in section 3.1.3 of the software manual](https://static.miltenyibiotec.com/asset/150655405641/document_1himiastl16uff4a1hnierro6n?content-disposition=inline#page=26) and [registration in MACS iQ View](https://static.miltenyibiotec.com/asset/150655405641/document_pqr9fnu8q962n9lcl510jc9j7u/MACS_iQ_View_Analysis_Software_MACSima_Imaging_Platform_appnote#page=1).

The [OME-TIFF specification](https://ome-model.readthedocs.io/en/stable/ome-tiff/specification.html#the-tiffdata-element) defines plane mappings. The [OME schema](https://www.openmicroscopy.org/Schemas/Documentation/Generated/OME-2016-06/ome_xsd.html) defines Plane positions.
The [MACSima discussion of position units](https://github.com/scverse/spatialdata-io/issues/419#issuecomment-5728709320) describes integer pixel positions in processed exports. The reader follows the [padding convention for different image dimensions](https://github.com/scverse/spatialdata-io/pull/371) and also aligns equally sized planes.

The supported annotation profiles reflect observations on [OMAP-10](https://doi.org/10.5281/zenodo.7875938) and [OMAP-23](https://doi.org/10.5281/zenodo.14008816). For smaller examples, use the [OMAP-10](https://doi.org/10.5281/zenodo.18196366) and [OMAP-23](https://doi.org/10.5281/zenodo.18196452) derivatives.
