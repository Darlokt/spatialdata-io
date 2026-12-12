# MCMICRO

{func}`spatialdata_io.mcmicro` reads a single sample from a labsyspharm
MCMICRO or nf-core/mcmicro run. Select a whole slide or numbered tissue
microarray (TMA) cores. The reader keeps the original marker panel separate
from the planes retained after background subtraction.

## Input

Pass the run directory containing `qc/params.yml` or one
`pipeline_info/params_*.json`. The default read needs a registration and
marker panel. It also reads declared Backsub outputs, TMA cores and their
tissue masks, and available segmentation and MCQuant results.

```python
from spatialdata_io import mcmicro

sdata = mcmicro("run")
```

For several registrations, pass the exact `dataset_id` without the TIFF
extension or terminal `.ome`. Read each sample separately. Flat numbered
cores require a unique parent, even with an explicit sample ID. If both
workflow reports exist, select `pipeline="labsyspharm"` or
`pipeline="nf_core"`. Multiple nf-core parameter reports are ambiguous.

## Output

| Product | SpatialData keys | Meaning |
| --- | --- | --- |
| `registered_image` | `images["registered_image"]` | Original registered fluorescence, including the full TMA mosaic |
| `background_subtracted_image` | `images["background_subtracted_image"]` | Corrected full-resolution planes with the reduced panel |
| `core_images` | `images["core_<n>_image"]` | Numbered full-resolution crops |
| `tissue_masks` | `labels["core_<n>_tissue_mask"]` | Independent, possibly downsampled Coreograph masks |
| `segmentations` | `labels["<method>_<product>_labels"]` | Instance labels, prefixed with `core_<n>_` for TMA |
| `table` | `tables["table"]` and measured labels | One row per measured mask instance |

Images have axes `(c, y, x)` and retain their source dtype. Labels retain
integer dtype and axes `(y, x)`. `sdata.attrs["mcmicro"]` records `pipeline`,
`dataset_id`, a safe workflow revision when available and `regions` keyed by
emitted instance label. The region record includes the original mask
basename, method, normalized product, compartment and image source, plus
the core ID and parent image role for crops. Output keys are independent of
the sample and the other products requested.

### AnnData tables

`X` is a float64 SciPy CSR array of finite mean intensities. `var` retains
the measured panel in plane order. Each repeated labsyspharm marker receives
a one-based suffix, including the first occurrence. For example, `A, B, A`
becomes `A_1, B, A_2`. Generated collisions fail. nf-core requires unique
marker names and cycle/channel pairs.

Rows follow numeric core order, then lexical method and product, then CSV
row order. Observation names are zero-based row numbers as strings.
`obs["region"]` points to the exact emitted label key. `obs["CellID"]`
is a positive uint64 within the label dtype range. The pair is unique.
Different segmenters can measure the same tissue, and ID numbers can repeat
across masks. Counting all rows as distinct biological cells is unsafe.

```python
table = sdata.tables["table"]
instances_per_mask = table.obs["region"].value_counts()
regions = sdata.attrs["mcmicro"]["regions"]
```

MCQuant files need `CellID`, the canonical marker columns and both
`X_centroid` and `Y_centroid`. All selected files must have the same set
of fields. Column order can differ. Duplicate or empty names fail. Known
morphology fields are nullable float64. Only an empty optional numeric
field means missing. Area is positive and bounded by the pixel count,
axis lengths are nonnegative, shape ratios lie in [0, 1] and orientation
is in radians between −π/2 and π/2. Additional fields retain literal text,
including leading zeros, empty values and quoted newlines. Arrow accepts
hexadecimal IDs and surrounding spaces or tabs. Floating values round
directly to float64.

## Supported layouts

### labsyspharm MCMICRO

The reader uses the modern double-hyphen MCQuant filenames. A whole-slide
run with optional correction and measurements has the following structure.

```text
run/
├── qc/params.yml
├── markers.csv
├── registration/<sample>.ome.tif
├── background/
│   ├── <sample>_backsub.ome.tif
│   └── markers_bs.csv
├── segmentation/<method>-<id>/<product>.ome.tif
└── quantification/<id>--<method>_<token>.csv
```

`workflow.tma` is a YAML boolean. `workflow.background` enables correction.
The measured ID is the original sample or its `_backsub` ID. The first
hyphen separates the method from the complete ID. MCQuant uses the mask
basename before its first dot as the token. A sample-only segmentation
directory is unsupported. For a TMA, use the same registration and panel
layout with numbered downstream products.

```text
run/
├── dearray/
│   ├── <n>.ome.tif
│   └── masks/<n>_mask.tif
├── segmentation/<method>-<n>/<product>.ome.tif
└── quantification/<n>--<method>_<token>.csv
```

### nf-core/mcmicro 2.0.0

```text
run/
├── pipeline_info/params_<timestamp>.json
├── prelude/markers_markersheet_mqc.tsv
├── registration/ashlar/<sample>.ome.tif
├── backsub/
│   ├── <sample>_backsub.ome.tif
│   └── <sample>_backsub.csv
├── tma_dearray/
│   ├── <n>.tif
│   └── masks/<n>_mask.tif
├── segmentation/<directory>/<mask>
└── quantification/mcquant/<method>/<measurement>.csv
```

`backsub` and `tma_dearray` determine which optional branches apply.
The `segmentation` declaration lists method IDs. For WSI the owner is
`<sample>`. For TMA it is `<sample>_<n>`. MCCellpose publishes
`mccellpose/<owner>_mask.ome.tif`. Mesmer publishes
`deepcell_mesmer/<owner>_mask.tif` and uses method `mesmer`. Cellpose
can publish `cellpose/<owner>_mask.tif` or the input-derived
`*_cp_masks.tif`. Flow diagnostics are excluded. Both the normalized
`<owner>.csv` and workflow-specific composite names such as
`1_TEST1_1_mask.csv` for Mesmer are recognized. Conflicting core numbers, competing matches and
filenames shared by two registered samples fail.

The [published TEST1 run](https://github.com/mc2-center/spatialdata-io/releases/tag/test-data)
verifies uncorrected MCCellpose WSI output. TMA, correction and alternative
segmenter cases are based on pinned producer code and synthetic fixtures.
Custom publication rules, arbitrary segmenter modules and resampled grids
are outside this contract.

## Selecting elements

An explicit nonempty `elements` sequence replaces the defaults. Every
requested product must be available. Select the registered image and its
measured regions in TEST1 with the following call.

```python
from spatialdata_io import mcmicro

sdata = mcmicro("run", elements=("registered_image", "table"), dataset_id="TEST1")
sdata.write("sample.zarr")
```

The result contains `registered_image`, `mccellpose_cell_labels` and `table`.
For an image without any measurement dependencies request
`elements=("registered_image",)`. Segmentation alone skips marker panels
and measurement CSVs. Table alone reads measured image metadata and returns
only targets with rows. Add `"segmentations"` to include unmeasured masks.

`core_ids` accepts positive numbers and `segmentation_methods` accepts exact
method IDs. Both filters together require each named pair for the requested
family. For an explicit table request each group needs rows. An empty peer
still participates in schema and grid checks but adds no table region.
An entirely header-only selection fails. With defaults, absent measurements
leave the table out.

`markers_file` supplies the original wide CSV relative to the run root or by
absolute path. The default nf-core report reconstructs marker names in numeric
`row_id` order from `variable_name` and `value`. Diagnostic check symbols are
ignored. Supply the original CSV if a name is lost in the report. The reader
never follows paths embedded in workflow parameters. Use `path_policy="relaxed"`
for intentionally staged external symlinks.

## Coordinates and transformations

Every raster begins at the corner of pixel (0, 0). Complete OME XY sizes in
µm, nm or mm determine a scale into micrometres. Missing or partial sizes
retain an identity in the pixel frame.

| Grid | Micrometre frame | Pixel frame |
| --- | --- | --- |
| Whole slide | `global` | `image_pixels` |
| TMA registration | `global` | `tma_map_pixels` |
| Core | `core_<n>` | `core_<n>_pixels` |
| Tissue mask | `core_<n>_mask` | `core_<n>_mask_pixels` |

The original registered TIFF supplies spacing for the native corrected
grid and full-resolution crops, even when omitted from the result.
Backsub can copy the X spacing to Y, and version 0.4.1 can write a numeric
X value in µm regardless of its original unit. A recognized rewrite warns
and uses the parent spacing. Unexplained conflicts fail. ASHLAR itself can
write fallback values. Verify the registration metadata before interpreting
physical distances.

Instance labels share their source image's shape and transform. Label
metadata cannot complete a partial source declaration. Tissue masks
use only their own sizes. The reader never infers crop translations from
QC centroids.

`obsm["spatial_pixels"]` stores native float64 XY centroids in zero-based
pixel-index coordinates, bounded by width and height minus one. When all
measured grids are calibrated, `obsm["spatial"]` stores
`(xy + 0.5) * spacing_xy_um`. The positions declaration records frame and
unit information. For multiple grids, `obs["spatial_pixel_frame"]` and,
when calibrated, `obs["spatial_frame"]` distinguish the local coordinates.

## Format-specific behavior

- S3segmenter 1.5.6 can write the same nuclei to `cell` and `nuclei` when
  `ignoreCytoplasm` is active. The corresponding products remain `cell`
  and `nucleus` even when both compartments are nuclear. Check the region
  record before interpreting intensities. Uncertain compartments are
  `unknown`. Cytoplasm and ring products keep distinct keys.
- Corrected images use their own marker CSV. Backsub 0.4.1 retains channel
  number gaps while 0.5.1 renumbers retained channels. Declared corrected
  TIFF names must match raw marker order before suffixing. Coreograph must
  retain all parent planes.
- MCQuant can overwrite a mean with a mask or intensity property before
  writing the CSV. The reader rejects ambiguous names, including `Area`,
  `perimeter`, `bbox-0` and `A_intensity_max` alongside `A`. The supported
  extra property options are `perimeter`, `bbox` and `intensity_max`.
  Unrecognized property options fail for selected tables.

## Performance and memory

TIFF pixels stay lazy. Keep the sources available until computation or writing
finishes. Native metadata is checked eagerly. Use `scale_factors=()` for a
single scale. The default `"auto"` uses spatial chunk sizes to determine
pyramid depth. The default CYX chunks are `(1, 1024, 1024)`. Small reads
decode intersecting tiles or strip bands, which can span the whole width.

MCQuant data is eager. The reader converts float64 expression batches to CSR
before stacking. Each record must fit a 1 MiB source block. IDs are checked
against the mask dtype and within-region uniqueness. Verifying actual pixel
membership requires computing the labels and is left to downstream analysis.

## CLI examples

The command below performs the same TEST1 selection as Python. Choose a fresh
destination for each conversion.

```bash
python -m spatialdata_io mcmicro -i run -o sample.zarr \
    --elements registered_image --elements table --dataset-id TEST1
```

Repeat `--core-ids` or `--segmentation-methods` once per desired value.
Use `--markers-file` for staged panels. Missing requested products fail
before the writer starts.

## References

- [MCMICRO input and output](https://mcmicro.org/io.html) and [workflow defaults](https://github.com/labsyspharm/mcmicro/blob/65d528e9407f6e32f8d7e7cc3252026a381edf1c/config/defaults.yml)
- [nf-core/mcmicro 2.0.0 results](https://nf-co.re/mcmicro/2.0.0/docs/output) and [publication rules](https://github.com/nf-core/mcmicro/blob/2.0.0/conf/modules.config)
- [S3segmenter mask products](https://github.com/HMS-IDAC/S3segmenter/blob/1.5.6/S3segmenter.py#L535-L549) and [MCQuant measurements](https://github.com/labsyspharm/quantification/blob/1.6.0/mcquant/SingleCellDataExtraction.py)
- [Coreograph crop extraction](https://github.com/HMS-IDAC/UNetCoreograph/blob/2.2.9/UNetCoreograph.py#L743-L769)
- [Backsub 0.4.1](https://github.com/SchapiroLabor/background_subtraction/blob/v0.4.1/background_sub.py) and [0.5.1 OME metadata](https://github.com/SchapiroLabor/background_subtraction/blob/v0.5.1/backsub/ome_writer.py)
