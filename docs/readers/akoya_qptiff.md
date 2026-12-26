# Akoya QPTIFF

{func}`spatialdata_io.akoya_qptiff` reads standalone PhenoCycler-Fusion
and CODEX Instrument Manager (CIM) scans, other quantitative pathology
images (QPI) and tagged inForm component TIFFs. Use [CODEX](codex.md)
for Processor cell measurements, including [CIM or Fusion references](codex.md#qptiff-references)
alongside cells, stitched marker planes or a Nolan montage.

## Input

Pass a file to select that exact encoding. Setting
`scale_factors=()` gives a single native scale for direct pixel indexing.

## Quick conversion

Choose one method and a new output directory. Keep the input available
until writing finishes.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import akoya_qptiff

sdata = akoya_qptiff("scans/Tonsil_Scan1.qptiff", scale_factors=())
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
[Reopen the store](../user-guide/spatialdata/saving.md) or check the
{option}`command options <python -m spatialdata_io akoya-qptiff --input>`.

### Inspect the result in Python

Read a 16 × 16 pixel window across all channels of the ordinary scan.

```python
image = sdata.images["fullres_image"]
window = image.isel(y=slice(8, 24), x=slice(16, 32)).compute()
```

Passing the directory instead selects every acquisition and prefers the
extended-range `.er.qptiff` when available. To compare both encodings
or use a supplied segmentation, see [selecting elements](#selecting-elements).

## Output

| Product | SpatialData element | Values |
| --- | --- | --- |
| `fullres_image` | Lazy CYX image | Measured pixels in source order and dtype, including signed float32 components |
| `companion_image` | Lazy CYX image | Ordinary uint8 measurements of a selected extended-range acquisition |
| `instance_labels` | Lazy YX labels | Supplied integer instance IDs with zero as background |

An individual file or a directory with one acquisition uses these exact keys.
For multiple acquisitions, the reader prefixes each key with the one-based
position of its scan in the sorted inventory of root-relative paths without
the compound suffix. For example, selecting only B in an A/B directory
returns `region_002_fullres_image`. Reversing the request or adding masks
keeps the keys. Adding or removing scans on disk can change the positions.

Masks and bit-depth variants belong to the same acquisition. There is no
expression table or automatic segmentation.

## Import metadata

Start with the image key in the returned dataset. This example follows the
single scan from [Quick conversion](#quick-conversion) to its grid.

```python
metadata = sdata.attrs["spatialdata_io"]
product = metadata["elements"]["fullres_image"]
acquisition = metadata["acquisitions"][product["acquisition_id"]]
stem = acquisition["source"]["scan_stem"]
channels = product.get("channels", [])
```

The same lookup works after reopening the Zarr store. The record describes
the import. Renaming, subsetting or combining datasets later can leave it
out of date. Use the native elements for current coordinates and mappings.

| Record | What it contains |
| --- | --- |
| `metadata` | `reader="akoya_qptiff"`, `package_version`, `acquisitions` and `elements`. Current exports have no dataset-level `format_version`. |
| `acquisition` | One grid per scan, with `frame` and `units` (`micrometer` or `pixel`). Known slide identity and measured sampling appear as `slide_id` and `spacing_xy_um`. |
| `acquisition["source"]` | Complete `scan_stem`, `reference_encoding` (extended, ordinary or component), `shape_yx`, available `stage_position_um` and selected `xpd` or `channels_csv` summaries. |
| `metadata["elements"][key]` | Each emitted image or mask has an `acquisition_id` such as `region_001`, even when the element key has no prefix. A mask also records its XY `labels_to_image` matrix, which defaults to the identity. |
| `product["source"]` | The encoding's acquisition `generation` and available `acquisition_software` including the release, XML version and `nominal_pixel_size_um`. |
| `product["channels"]` | Annotated measurements in C order. Plain RGB with no further measurement evidence omits this field. |

An image's `description_version` describes the QPI XML. If versions differ
or some are missing, `page_versions` follows measured page order with
`None` in missing positions. Each encoding keeps its own declarations.
For a mask or companion without the reference image, look under
`acquisition["source"]["reference"]` for that reference's declarations.
The XPD protocol has its own optional `xpd["format_version"]`.

Each channel's `name` is the emitted C label. `channel_id` is the unique
label before display overrides. `source_name` preserves the original
biomarker or band when available, including repeats. For example, bands
`A`, `A`, `A (2)` receive IDs `A`, `A (3)`, `A (2)`. A `marker` requires
a declared biomarker or a matched profile marker. A matched reagent
can also supply `clone`.

Channel `source` records the zero-based TIFF `page_index` and, when
available, RGB `sample`, `band_name`, `imaging_cycle_zero_based`, exposure,
sample extrema, signal and scaling fields, camera settings and color.
Matched `profile_` fields retain cycle, channel, exposure, wavelength,
reporter, reagent barcode, dye and marker class. When a matched profile
spells the page biomarker differently, `profile_marker` retains its spelling.
The reader stores `imaging_cycle_zero_based`, `profile_cycle` and
`profile_channel` as decimal strings to preserve large identifiers in JSON.
The page cycle starts at zero and the profile indices start at one.
Unknown fields are ignored. Measured values retain their original order and scale.

## Supported layouts

A processed scan can have a Fusion protocol and a marker panel. Both are
optional annotations. For example, Fusion 2 Opal scans can identify bands
such as DAPI and Opal 690 by name alone.

```text
scans/
├── Tonsil_Scan1.qptiff
├── Tonsil_Scan1.xpd
└── Tonsil_Scan1.channels.csv
```

A directory can pair extended-range and ordinary encodings. The reader
groups them by directory and identical complete stem. It treats the
following as one acquisition with a user-supplied mask.

```text
scans/
├── Tonsil_Scan1.er.qptiff
├── Tonsil_Scan1.qptiff
└── cells.tif
```

Multiple scans can reside in distinct subdirectories. Keep the entire
stem including spaces and `_ScanN` when selecting a region. A repeated or
case-ambiguous stem requires an explicit file path.

```text
slide/
├── first/Tonsil_Scan1.qptiff
└── second/Tonsil_Scan2.qptiff
```

For a [HuBMAP deposit](https://docs.hubmapconsortium.org/doi-pages/phenocycler),
pass the deposit root to include the processed panel. A direct scan searches
its own directory only. Directory discovery skips hidden entries, Zarr
stores and the raw acquisition tree.

```text
deposit/
├── raw/images/
│   ├── Sample.qptiff
│   ├── Sample.xpd
│   └── phenocycler/          # acquisition intermediates, skipped
└── lab_processed/images/
    └── Sample.qptiff.channels.csv
```

Pass a component TIFF directly. Its QPI tags identify the measured pages.
A generic TIFF without the QPI signature cannot serve as a reference.

```text
components/
└── Sample.tif
```

Public examples include Fusion 1.0.5 and 2.3.1, CODEX Instrument Manager
(CIM), Vectra Polaris brightfield and inForm components. Support for
PhenoImager HT fluorescence, paired encodings, HuBMAP panels and compatible
later Fusion declarations has also been checked with synthetic data.
The producer release and QPI XML description version can differ.

To read the example deposit with its panel or the component file alone,
use the corresponding input path in either interface.

```python
from spatialdata_io import akoya_qptiff

akoya_qptiff("deposit").write("deposit.zarr")
akoya_qptiff("components/Sample.tif").write("component.zarr")
```

```bash
python -m spatialdata_io akoya-qptiff -i deposit -o deposit.zarr
python -m spatialdata_io akoya-qptiff -i components/Sample.tif -o component.zarr
```

## Selecting elements

With `elements="all"`, read the preferred scan in each region and its ordinary
companion wherever both encodings are present. A directly selected ordinary file
stays independent. Only masks supplied in `label_files` are included.

Omit `elements` to read only the preferred full-resolution image for each
selected region. Every explicit selection replaces that default. An empty
sequence, duplicate, unknown product or missing required input fails the read.

| Selection | Required input |
| --- | --- |
| `fullres_image` | The explicit file, or the preferred extended-range file when present, otherwise the ordinary scan |
| `companion_image` | Both encodings in every selected region. Pass the directory or the extended file |
| `instance_labels` | A nonempty `label_files` mapping and the corresponding reference grids |

A companion alone reads only the ordinary pixels after validating both
sets of measurements. In a mixed directory use `regions` to select the
paired acquisitions. Images may cover more regions than the mask mapping.
With labels alone, the mapping selects the regions. An explicit `regions`
sequence must then match its keys exactly. A labels-only request skips
panels, reagent metadata and intensity pixels.

For this example, put both `Tonsil_Scan1.er.qptiff` and
`Tonsil_Scan1.qptiff` in `scans/` alongside `cells.tif`. The reference
has 32 rows and 48 columns. The mask has 16 rows and 24 columns, with a
measured 180° rotation. Replace the mask-to-image matrix with the measured
mapping for your own data.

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

## Coordinates and transformations

Akoya describes resolution in pixels per centimetre and position at the
upper-left corner of a measured image. Calibration requires positive X
and Y resolutions corresponding to square pixels. Divide 10,000 by each
resolution to obtain XY spacing in micrometres. Pixel centre (column
`j`, row `i`) maps to the stage origin plus the spacing times
`(j + 0.5, i + 0.5)`. An absent origin leaves the scale at the local
origin. A 96 dpi image remains in pixels even if XML describes a nominal pitch.

The reader warns when a QPTIFF scan lacks measured spacing or when incomplete
slide identity or stage positions prevent shared placement of related scans.

One calibrated acquisition uses `global`. Several share `global` when
all have a common known slide ID, calibrated pixels and measured stage
origins. Otherwise they use independent frames such as `region_001_um`
or `region_002_pixels`. A single uncalibrated acquisition uses
`image_pixels`. Selecting one region can change its frame name while
retaining its numerical placement and inventory key.

### Segmentation masks

Use one top-left integer plane per mask. Equal extents without an affine
assert that the two grids coincide. For a crop, rotation or resampling,
supply a finite invertible XY affine from mask pixels to reference pixels.
The reader composes it with the reference placement. The resulting
transform must have a finite inverse and map the full mask to finite
coordinates. On a calibrated grid, declared OME mask spacing must agree
with the resulting XY scale.
Ratios of image dimensions cannot establish an origin or orientation.
In the example above, mask centre (5.5, 9.5) lands at reference coordinates
(37, 13). With spacing 0.5 µm and stage origin (10000, 20000) µm this is
(10018.5, 20006.5) µm.

## Format-specific behavior

- The reader selects physical TIFF pages whose QPI XML identifies them as
  `FullResolution`. RGB samples retain their order. A monochrome stack
  stays a set of measured bands even with three or four planes. Pixel
  intensities retain their stored scale. Exposure, signal units, extrema
  and normalization factors are annotations.
- Channel names use `Biomarker`, then band `Name`, then `channel_<index>`.
  Repeats receive unique suffixes. `channel_names` replaces display labels
  by position on every emitted image. Check that the measurement order
  agrees across scans before overriding labels. Generated names and
  display overrides cannot establish reagent identity. To select a subset, use
  the returned image's channel axis. Unmatched measurements keep their positions.
- Akoya defines zero-based `ImagingCycle` for CODEX. The published CIM
  tonsil scan uses one-based profile indices for the 42 channels with
  both declarations. The reader reconciles these cycles for CIM only.
  It uses occurrence order for unresolved groups of equal multiplicity.
  Conflicting evidence fails. The paired-file policy requires matching
  grids, sample roles, ordered markers and bands, generation, slide
  and compatible cycle and reagent identities. Conflicting software
  declarations within a scan fail. Compatible releases of one Fusion
  generation may differ between the two files.
- Scan-specific sidecars match complete stems or actual scan filenames
  followed by `.xpd`, `.channels.csv`, `_channels.csv` or `-channels.csv`,
  ignoring case. Ownership is checked before subsetting. A local
  match takes priority over a deposit match. A generic
  `qptiff.channels.csv` in the processed directory requires exactly
  one acquisition before selection. Ambiguous or malformed selected
  sidecars fail. XPD and `Marker` CSV summaries count distinct names
  and warn on disagreement with a nonempty panel.
- A HuBMAP panel requires one unique `channel id` per measured sample
  and three Yes/No fields for nuclei segmentation, cell segmentation and
  antibody status. The reader keeps their submission order in
  `acquisition["source"]["channels_csv"]["annotations"]`. Row order implies no biomarker
  assignment. Extra fields, private paths and raw protocols are excluded.
  Unsafe required identifiers fail. Unsafe optional descriptions are omitted.

## Performance and memory

The reader inspects TIFF metadata immediately. Each selected sidecar must
fit in 4 MiB. Pixels stay lazy. Keep the sources available until computation
or writing finishes. Even a narrow crop can decode an entire compressed
strip or several tiles. The default CYX chunks are `(1, 1024, 1024)`.
Labels use the YX pair. The default `scale_factors="auto"` generates
levels according to chunk size. Use the [native grid](../user-guide/spatialdata/rasters.md)
for label lookups.

## CLI examples

The command below performs the same selection and registration as the
paired-scan Python example. Choose a fresh destination. Each `--label-files` takes a region and path. The six
numbers after a `--labels-to-image` region give the first two matrix rows.

```bash
python -m spatialdata_io akoya-qptiff -i scans -o tonsil.zarr \
    --elements fullres_image --elements companion_image --elements instance_labels \
    --regions Tonsil_Scan1 --label-files Tonsil_Scan1 cells.tif \
    --labels-to-image Tonsil_Scan1 -2 0 48 0 -2 32 --scale-factors none
```

Relative masks resolve against the input directory or the direct file's
parent. Absolute overrides are permitted. For externally staged symlinks,
see [path policy](../user-guide/spatialdata/paths.md). A mask that aliases a selected image
fails under either policy.

## References

- [Akoya Phenochart 2.2.0, Appendix B, QPTIFF specification](https://www.quanterix.com/wp-content/uploads/2026/01/Phenochart-User-Guide-for-version-2.2.0.pdf#page=52)
- [HuBMAP PhenoCycler layout](https://docs.hubmapconsortium.org/doi-pages/phenocycler) and [channel fields](https://docs.google.com/spreadsheets/d/1JikzRNyDErspgPSel4P9Y6gx6N_mrAGIMDcJZd8TucA/edit#gid=0)
- [Fusion 1 AML scan](https://doi.org/10.25452/figshare.plus.25123538), [Fusion 2 Opal data](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD3467) and [CIM tonsil](https://zenodo.org/records/22107401)
