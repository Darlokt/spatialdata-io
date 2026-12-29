# Akoya QPTIFF

{func}`spatialdata_io.akoya_qptiff` reads standalone PhenoCycler-Fusion,
CODEX Instrument Manager (CIM) and other quantitative pathology images
(QPI), including tagged inForm components. For Processor cell measurements
with a scan, use [CODEX](codex.md#qptiff-references).

## Input

Pass a **file** to choose one encoding. Pass a **directory** to read every
acquisition and prefer extended-range `.er.qptiff` where available.
For a [HuBMAP deposit](#supported-layouts), pass the deposit root to include
the processed panel.

## Quick conversion

Choose one method and a new output directory. Keep the input available
until writing finishes.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import akoya_qptiff

sdata = akoya_qptiff(
    "scans/Tonsil_Scan1.qptiff",
    scale_factors=(),
)
sdata.write("sample.zarr")
```
:::
:::{tab-item} Command line
:sync: cli

```bash
python -m spatialdata_io akoya-qptiff -i scans/Tonsil_Scan1.qptiff -o sample.zarr \
    --scale-factors none
```
:::
::::

The store contains `fullres_image` at native resolution.
[Reopen the store](../user-guide/spatialdata/saving.md#reopen-the-store) or check the
{option}`command options <python -m spatialdata_io akoya-qptiff --input>`.

### Inspect the result in Python

Use `sdata` from the Python tab or set `sdata = stored` after reopening. The example uses
`scale_factors=()` for direct indexing at native resolution.

```python
image = sdata.images["fullres_image"]
window = image.isel(y=slice(8, 24), x=slice(16, 32)).compute()
print(window.shape, window.coords["c"].values[:5])
```

Check the channel count and first labels against the scan. The last two
dimensions should both be 16 for a scan covering the requested window.

## Output

| Product | SpatialData element | Values |
| --- | --- | --- |
| `fullres_image` | Lazy CYX image | Measured pixels in source order and dtype, including signed float32 components |
| `companion_image` | Lazy CYX image | Ordinary uint8 measurements of a selected extended-range acquisition |
| `instance_labels` | Lazy YX labels | Supplied integer instance IDs with zero as background |

One acquisition uses these keys. Multi-scan directories prefix each key by
position in the sorted inventory of relative paths without compound suffixes.
Selecting B alone from A and B returns `region_002_fullres_image`. Changing
the inventory can change the prefix. Masks and encodings share a scan ID.

## Selecting elements

The default reads `fullres_image` per selected scan. Use `regions` with
complete stems including spaces and `_ScanN`. For repeated or case-ambiguous
stems, pass the file directly.

| Goal | `elements` | Required input |
| --- | --- | --- |
| Read one encoding | `("fullres_image",)` | File or preferred scan in each region |
| Discover paired images | `"all"` | Preferred scan, plus any ordinary companion and any supplied masks |
| Compare both encodings | `("fullres_image", "companion_image")` | Both variants per selected region, using the directory or extended file |
| Get only ordinary pixels from a pair | `("companion_image",)` | Both variants for validation |
| Place masks without intensity images | `("instance_labels",)` | `label_files` and each reference grid |

An [explicit selection](../user-guide/spatialdata/selection.md) replaces
the default. A direct ordinary file stays independent even with `"all"`.
Add `instance_labels` to an image selection to include supplied masks.
Masks can cover a subset of scans. For masks alone, the mapping selects
the regions and any explicit `regions` must match its keys.

### Compare encodings and register a mask

Put [both encodings and the mask](#supported-layouts) in `scans/`.
Here a 16 × 24 mask covers a 32 × 48 image after a 180° rotation and
twofold scaling. Replace the matrix with your measured XY mapping.

```python
import numpy as np
from spatialdata.transformations import Affine

from spatialdata_io import akoya_qptiff

registration = Affine(
    np.array([[-2.0, 0.0, 48.0], [0.0, -2.0, 32.0], [0.0, 0.0, 1.0]]),
    input_axes=("x", "y"),
    output_axes=("x", "y"),
)
sdata = akoya_qptiff(
    "scans",
    elements=("fullres_image", "companion_image", "instance_labels"),
    regions=("Tonsil_Scan1",),
    label_files={"Tonsil_Scan1": "cells.tif"},
    labels_to_image={"Tonsil_Scan1": registration},
    scale_factors=(),
)
```

## Register a mask on the command line

Each `--label-files` takes a region and path. Supply the first two matrix
rows after the `--labels-to-image` region.

```bash
python -m spatialdata_io akoya-qptiff -i scans -o tonsil.zarr \
    --elements fullres_image --elements companion_image --elements instance_labels \
    --regions Tonsil_Scan1 --label-files Tonsil_Scan1 cells.tif \
    --labels-to-image Tonsil_Scan1 -2 0 48 0 -2 32 --scale-factors none
```

[Relative mask paths](../user-guide/spatialdata/paths.md) start at the input
directory or file's parent. Absolute paths are allowed. A mask cannot point
to a selected image.

## Coordinates and transformations

Positive X and Y resolutions in pixels per centimetre must give square
pixels. Spacing in µm is 10,000 divided by the resolution. Pixel centre
(column `j`, row `i`) maps to the upper-left stage origin plus
`(j + 0.5, i + 0.5)` times that spacing. An absent origin gives local
coordinates. A 96 dpi image stays in pixels even with a nominal XML pitch.

A single scan uses `global` in µm or `image_pixels`. Several scans share
`global` only with a common known slide ID, calibrated pixels and stage
origins. Otherwise they use frames such as `region_001_um` or
`region_002_pixels`. Check the frame after subsetting. The reader warns
about missing spacing and incomplete placement on a shared slide.
The reader compares both the documented `SlideID` and the `SlideId`
spelling observed on the baseline page of the [CIM tonsil](https://zenodo.org/records/22107401).
All known slide IDs must agree across the measured pages.

### Segmentation masks

Use one top-left integer plane. Omit `labels_to_image` only for coincident
grids of equal extent. For crops, rotations or resampling, map mask pixels
to reference pixels before stage placement. Dimensions alone cannot
establish orientation or origin. The transform needs a finite inverse and
finite mapped extent. Declared OME mask spacing must agree when calibrated.

In the example above, mask pixel centre (5.5, 9.5) lands at reference coordinates
(37, 13). With spacing 0.5 µm and stage origin (10000, 20000) µm this is
(10018.5, 20006.5) µm.

## Performance and memory

TIFF headers and optional sidecars (up to 4 MiB each) load immediately.
Masks alone skip panels and reagent metadata. Keep TIFFs accessible through
computation or writing. A crop can decode entire strips or multiple tiles.
Use the [native grid](../user-guide/spatialdata/rasters.md) for label lookups.

## Supported layouts

A processed scan can include an optional Fusion protocol and marker panel.

```text
scans/
├── Tonsil_Scan1.qptiff
├── Tonsil_Scan1.xpd
└── Tonsil_Scan1.channels.csv
```

Encodings pair when the directory and complete stem match. To use
`cells.tif`, supply `label_files` and select `instance_labels` or `"all"`.

```text
scans/
├── Tonsil_Scan1.er.qptiff
├── Tonsil_Scan1.qptiff
└── cells.tif
```

Separate scans can occupy subdirectories.

```text
slide/
├── first/Tonsil_Scan1.qptiff
└── second/Tonsil_Scan2.qptiff
```

For HuBMAP, a direct scan searches only its own folder. A directory read
skips hidden entries, Zarr stores and raw acquisition intermediates.

```text
deposit/
├── raw/images/
│   ├── Sample.qptiff
│   ├── Sample.xpd
│   └── phenocycler/          # acquisition intermediates, skipped
└── lab_processed/images/
    └── Sample.qptiff.channels.csv
```

Pass a component TIFF directly. Its first Software tag must start with
`PerkinElmer-QPI`.

```text
components/
└── Sample.tif
```

Public examples include Fusion 1.0.5 and 2.3.1, CODEX Instrument Manager
(CIM), Vectra Polaris brightfield and inForm components. Support for
PhenoImager HT fluorescence, paired encodings, HuBMAP panels and compatible
later Fusion declarations has also been checked with synthetic data.
The producer release and QPI XML description version can differ.

## Channel names and intensity values

- Only `FullResolution` pages supply measurements. Values keep their
  original scale. Exposure and normalization factors are annotations.
- **RGB** defaults to `r`, `g`, `b`. **Monochrome bands** use `Biomarker`,
  then `Name`, then `channel_<index>`, even for three or four planes.
  Repeats receive unique suffixes. `channel_names` replaces labels by
  position across every emitted image. Verify matching channel order first.
- Select a subset on the returned C axis. A display label alone cannot
  establish reagent identity.

:::{dropdown} Troubleshoot paired files and panel matches

Paired scans need matching grids, sample roles, ordered markers and bands,
generation, slide and compatible cycles and reagents. Software declarations
must agree within each scan. Releases within one Fusion generation can differ.

Sidecars match complete stems or filenames followed by `.xpd`, `.channels.csv`,
`_channels.csv` or `-channels.csv`, ignoring case. Local matches take priority.
Generic `qptiff.channels.csv` in the processed directory requires a single
acquisition before subsetting. Ambiguous or malformed selected files fail.

XPD and `Marker` CSV summaries compare distinct names and warn on a nonempty
panel mismatch. HuBMAP requires one unique `channel id` per measured channel and
Yes/No fields for nuclei segmentation, cell segmentation and antibody
status. `channels_csv.annotations` keeps submission order. Row order cannot
assign biomarkers. Extra fields, private paths and raw protocols are excluded.
:::

## Import metadata

For the single scan in [Quick conversion](#quick-conversion), follow
the image's [import record](../user-guide/spatialdata/saving.md#inspect-import-metadata).

```python
metadata = sdata.attrs["spatialdata_io"]
product = metadata["elements"]["fullres_image"]
acquisition = metadata["acquisitions"][product["acquisition_id"]]
stem = acquisition["source"]["scan_stem"]
channels = product.get("channels", [])
print(stem, acquisition["frame"], acquisition["units"])
```

`channels` follows C order and can be absent for plain RGB. Each `name`
is the display label, `channel_id` the unique ID before overrides and
`source_name` the original biomarker or band when available. Only a
declared biomarker or matched profile supplies `marker`.

:::{dropdown} Find calibration, encoding and reagent details

- `acquisition` gives `frame`, `units` and available `slide_id` and
  `spacing_xy_um`. Its `source` includes `scan_stem`, `reference_encoding`,
  `shape_yx` and available `stage_position_um`, `xpd` and `channels_csv`.
- The image `source` holds `generation`, available `acquisition_software`,
  `nominal_pixel_size_um` and XML `description_version` or aligned
  `page_versions`. For an omitted reference see `acquisition["source"]["reference"]`.
  XPD has its own optional `format_version`.
- Channel `source` gives zero-based `page_index`, available RGB `sample`,
  `band_name`, exposure, signal, scaling, camera and colour fields.
  Matched reagents can add `clone` and `profile_` fields. Unknown fields
  are ignored.
- Cycle and channel indices are decimal strings. The [CIM tonsil](https://zenodo.org/records/22107401)
  has 42 channels with zero-based `imaging_cycle_zero_based` and one-based
  `profile_cycle` and `profile_channel`. Only CIM reconciles these cycles.
  Unresolved groups of equal multiplicity use occurrence order.
  Two named CIM measurements cannot occupy the same declared cycle and
  channel. Repeated scalar XML fields used by the reader are ambiguous
  and fail. In Fusion protocols, `wells` and `items` must be arrays when
  supplied. Empty positions still count toward the original numbering.
:::

## References

- [Akoya Phenochart 2.2.0, Appendix B, QPTIFF specification](https://www.quanterix.com/wp-content/uploads/2026/01/Phenochart-User-Guide-for-version-2.2.0.pdf#page=52)
- [HuBMAP PhenoCycler layout](https://docs.hubmapconsortium.org/doi-pages/phenocycler) and [channel fields](https://docs.google.com/spreadsheets/d/1JikzRNyDErspgPSel4P9Y6gx6N_mrAGIMDcJZd8TucA/edit#gid=0)
- [Fusion 1 AML scan](https://doi.org/10.25452/figshare.plus.25123538), [Fusion 2 Opal data](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD3467) and [CIM tonsil](https://zenodo.org/records/22107401)
