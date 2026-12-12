# PhenoCycler and Akoya QPTIFF

## Input

{func}`spatialdata_io.phenocycler` opens a processed QPTIFF, a directory
of scans, or a single inForm component TIFF. A directory can contain several
independent acquisitions. For CODEX Processor cell tables and stitched
marker planes, see [CODEX](codex.md).

```python
from spatialdata_io import phenocycler

sdata = phenocycler("scans/Tonsil_Scan1.qptiff", scale_factors=())
image = sdata.images["fullres_image"]
window = image.isel(y=slice(8, 24), x=slice(16, 32)).compute()
```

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

`sdata.attrs["akoya"]["regions"]` maps complete stems to acquisitions.
Each record has a `reference` grid, `frame`, `unit` and `products`.
The frame unit is `micrometer` or `pixel`. For example, find the actual key
and ordered channel records of an emitted reference image with

```python
region = sdata.attrs["akoya"]["regions"]["Tonsil_Scan1"]
product = region["products"]["fullres_image"]
image = sdata.images[product["key"]]
channels = product["channels"]
```

A label record includes its element key and XY `labels_to_image` matrix.
Masks and bit-depth variants belong to the same acquisition. There is no
expression table or automatic segmentation. The reader records a common
description version only when every required scan supports it.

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

The public fixtures cover Fusion 1.0.5 and 2.3.1, CODEX Instrument Manager
(CIM), Vectra Polaris brightfield and inForm components. Synthetic fixtures
also exercise PhenoImager HT fluorescence, paired encodings, HuBMAP panels
and compatible later Fusion declarations. A producer release and the QPI
XML description version are separate facts.

## Selecting elements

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
panels, reagent JSON and intensity pixel graphs.

This example uses a 32 × 48 reference and a 16 × 24 mask whose measured
registration includes a 180° rotation. Replace the matrix with the measured
mapping for your own data.

```python
import numpy as np
from spatialdata.transformations import Affine

from spatialdata_io import phenocycler

registration = Affine(
    np.array([[-2.0, 0.0, 48.0], [0.0, -2.0, 32.0], [0.0, 0.0, 1.0]]),
    input_axes=("x", "y"),
    output_axes=("x", "y"),
)
sdata = phenocycler(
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
upper-left corner of a measured image. The reader divides 10,000 by each
resolution to obtain XY spacing in micrometres. Pixel centre (column
`j`, row `i`) maps to the stage origin plus the spacing times
`(j + 0.5, i + 0.5)`. An absent origin leaves the scale at the local
origin. A 96 dpi image remains in pixels even if XML describes a nominal pitch.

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
The reader composes it with the reference placement. On a calibrated grid,
declared OME mask spacing must agree with the resulting XY scale.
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
  Repeats receive unique suffixes. `channel_names` overrides display
  coordinates across emitted images. Neither generated names nor display
  overrides identify reagents. Unmatched measurements keep their positions.
- Akoya defines zero-based `ImagingCycle` for CODEX. The published CIM
  tonsil scan uses one-based profile indices for the 42 channels with
  both declarations. The reader reconciles these cycles for CIM only.
  It uses occurrence order for unresolved groups of equal multiplicity.
  Conflicting evidence fails. The paired-file policy requires matching
  grids, sample roles, ordered markers and bands, generation, slide
  and compatible cycle and reagent identities.
- Scan-specific sidecars match complete stems or filenames. A local
  match takes priority over a deposit match. A generic
  `qptiff.channels.csv` in the processed directory requires exactly
  one acquisition before selection. Ambiguous or malformed selected
  sidecars fail. XPD and `Marker` CSV summaries count distinct names
  and warn on disagreement with a nonempty panel.
- A HuBMAP panel requires one unique `channel id` per measured sample
  and three Yes/No fields for nuclei segmentation, cell segmentation and
  antibody status. The reader keeps their submission order in
  `region["channels_csv"]["annotations"]`. Row order implies no biomarker
  assignment. Extra fields, private paths and raw protocols are excluded.
  Unsafe required identifiers fail. Unsafe optional descriptions are omitted.

## Performance and memory

TIFF declarations are read eagerly and each selected sidecar is bounded
to 4 MiB. The shared TIFF tasks reopen the source on demand. Keep files
available until the computation or write completes. Native tiles or strips
bound initial reads. A compressed strip may require decoding the entire
strip. Requested chunks can span many tiles. The default CYX chunks are
`(1, 1024, 1024)`. Labels use the YX pair. See [raster options](../user/rasters.md)
for automatic levels, generated pyramids and odd-sized images.

## CLI examples

The command below performs the same selection and registration as the
Python example. Each `--label-files` takes a region and path. The six
numbers after a `--labels-to-image` region give the first two matrix rows.

```bash
python -m spatialdata_io phenocycler -i scans -o tonsil.zarr \
    --elements fullres_image --elements companion_image --elements instance_labels \
    --regions Tonsil_Scan1 --label-files Tonsil_Scan1 cells.tif \
    --labels-to-image Tonsil_Scan1 -2 0 48 0 -2 32 --scale-factors none
```

Relative masks resolve against the input directory or the direct file's
parent. Absolute overrides are permitted. For externally staged symlinks,
see [path policy](../user/paths.md). A mask that aliases a selected image
fails under either policy.

## References

- [Akoya Phenochart 2.2.0, Appendix B, QPTIFF specification](https://www.quanterix.com/wp-content/uploads/2026/01/Phenochart-User-Guide-for-version-2.2.0.pdf#page=52)
- [HuBMAP PhenoCycler layout](https://docs.hubmapconsortium.org/doi-pages/phenocycler) and [channel fields](https://docs.google.com/spreadsheets/d/1JikzRNyDErspgPSel4P9Y6gx6N_mrAGIMDcJZd8TucA/edit#gid=0)
- [Fusion 1 AML scan](https://doi.org/10.25452/figshare.plus.25123538), [Fusion 2 Opal data](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD3467) and [CIM tonsil](https://zenodo.org/records/22107401)
