# MCMICRO

{func}`spatialdata_io.mcmicro` reads a single sample from a labsyspharm
MCMICRO or nf-core/mcmicro run. Select a whole slide or numbered tissue
microarray (TMA) cores. The reader keeps the original marker panel separate
from the planes retained after background subtraction.

## Input

Pass the run directory containing `qc/params.yml` or one
`pipeline_info/params_*.json`. To inspect the registered image without
loading cell measurements, start with a run containing one registration
and its original marker panel.

## Quick conversion

Choose one method and a new output directory. Keep the input available
until writing finishes.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import mcmicro

sdata = mcmicro("run", elements=("registered_image",))
sdata.write("sample.zarr")
```
:::
:::{tab-item} Command line
:sync: cli

```bash
python -m spatialdata_io mcmicro -i run -o sample.zarr \
    --elements registered_image
```
:::
::::

This writes just the `registered_image` element.
[Reopen the store](../user-guide/spatialdata/saving.md) or check the
{option}`command options <python -m spatialdata_io mcmicro --input>`.

### Inspect the result in Python

Continue with `sdata` from the Python tab.

```python
products = sdata.attrs["spatialdata_io"]["elements"]
channels = products["registered_image"]["channels"]
marker_names = [channel["marker"] for channel in channels]
```

To include measurements, see
[selecting elements](#selecting-elements). Omitting `elements` requires the
registration and marker panel, any declared Backsub outputs and, for TMA,
the cores and their tissue masks. The default adds available segmentations
and MCQuant measurements. A run without measurements can have no table.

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
integer dtype and axes `(y, x)`. Output keys are independent of the sample
and the other products requested.

### Import metadata

Use `metadata = sdata.attrs["spatialdata_io"]`. The `dataset` record contains
`dataset_id` and a `source` with `pipeline` and, when available, a validated
labsyspharm `revision`. Look up each returned image or mask by its key in
`metadata["elements"]`.

Each image has its own `channels` list in C order. The registered image keeps
the original panel. Backsub images use the reduced panel, and cores inherit
the panel of the image they were cropped from. For each channel,

- `name` matches the image coordinate, including any duplicate suffix.
- `source_name` and `marker` both come from `marker_name`. A marker can
  describe a dye or background. Absolute paths and URLs are invalid labels.
- Optional `source` fields `cycle`, `cycle_number` and `channel_number` retain
  decimal identifiers as text, including leading zeros. Other measured
  panel annotations stay in `table.var`.

Each instance mask records `method`, `compartment` and `grid_role`. Its
`source` contains the mask basename in `mask` and the normalized `product`.
For example, an S3 `cell` product can measure the `nucleus` compartment.
The grid role is `registered_image`, `background_subtracted_image` or
`core_image`. It describes the measurement grid even if you omit the image.

Core images and instance masks carry a decimal string `core_id` and a
`parent_grid_role` identifying the original or corrected mosaic. Tissue
masks carry only `core_id` because they have independent grids.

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

MCQuant files need `CellID`, the canonical marker columns and both
`X_centroid` and `Y_centroid`. All selected files must have the same set
of fields. Column order can differ. Duplicate or empty names fail. Known
morphology fields are nullable float64. Only an empty optional numeric
field means missing. Area is positive and bounded by the pixel count,
axis lengths are nonnegative, shape ratios lie in [0, 1] and orientation
is in radians between −π/2 and π/2. Additional fields retain literal text,
including leading zeros, empty values and quoted newlines. IDs accept hexadecimal
and surrounding spaces or tabs. Measurements use float64.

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

In both pipelines, the reader selects numbered Coreograph outputs. It
ignores unnumbered files such as `TMA_MAP.tif`, `Coremask.tif` and
`centroidsY-X.txt`. A filename beginning with a digit or a signed number
must match the layout's crop or tissue mask pattern. Core numbers start
at one and cannot have leading zeros.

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
`1_TEST1_1_mask.csv` for Mesmer are recognized. MCQuant uses the part of
the mask name before the first dot. For example, the Mesmer mask
`S.2_mask.tif` for slide `S.2` can produce `S.2_S.csv`. The reader also
accepts composites retaining the full Mesmer or MCCellpose owner token.
Conflicting core numbers, competing matches and filenames shared by two
registered samples fail.

The [published TEST1 run](https://github.com/mc2-center/spatialdata-io/releases/tag/test-data)
contains an uncorrected whole slide measured with MCCellpose. The TMA,
correction and other segmenter layouts above follow nf-core 2.0.0 publication
rules and have been checked with synthetic data. Custom publication rules,
other segmenters and resampled grids are unsupported.

## Selecting elements

With `elements="all"`, follow the same workflow declarations as the default read.
These already include every applicable family. Missing measurements can leave
masks without a table. Declared corrections and TMA grids remain required.

An explicit nonempty `elements` sequence replaces the defaults. Every
requested product must be available. To count measured objects by mask,
select `table` and provide MCQuant results with their matching segmentations.
For the nf-core TEST1 run, read the registered image alongside those results.

```python
from spatialdata_io import mcmicro

sdata = mcmicro("run", elements=("registered_image", "table"), dataset_id="TEST1")
table = sdata.tables["table"]
instances_per_mask = table.obs["region"].value_counts()
products = sdata.attrs["spatialdata_io"]["elements"]
mask = products["mccellpose_cell_labels"]
sdata.write("sample-python.zarr")
```

In TEST1, `instances_per_mask` reports 2,119 measurements for
`mccellpose_cell_labels`. Each row has four marker intensities. Look up
`mask["method"]` and `mask["compartment"]` to identify the measured population.
Use a fresh destination or run the [equivalent command](#cli-examples).

| Task | `elements` | What else is read |
| --- | --- | --- |
| Inspect the original slide | `("registered_image",)` | Original marker panel |
| Inspect segmentation masks | `("segmentations",)` | Source grid metadata, without marker panels or measurement CSVs |
| Analyze measured objects | `("table",)` | Measured panel, source grid metadata and masks with rows |
| Include masks without measurements | `("table", "segmentations")` | All selected masks alongside the table |

`core_ids` accepts positive numbers and `segmentation_methods` accepts exact
method IDs. Both filters together require each named pair for the requested
family. For an explicit table request each group needs rows. An empty peer
still participates in schema and grid checks but adds no table region.
An entirely header-only selection fails. With defaults, absent measurements
leave the table out.

`markers_file` supplies the original wide CSV relative to the run root or by
absolute path. The default nf-core report reconstructs marker names in numeric
`row_id` order from `variable_name` and `value`. All three columns are
required. The reader ignores extra report columns, including diagnostic
checks and unnamed indexes. Supply the original CSV if a
name is lost in the report. The reader never follows paths embedded in
workflow parameters. Use `path_policy="relaxed"` for intentionally staged
external symlinks.

## Coordinates and transformations

Every raster begins at the corner of pixel (0, 0). A grid uses micrometres
when the OME metadata gives both X and Y pixel sizes. Otherwise it keeps
pixel coordinates.

| Grid | Micrometre frame | Pixel frame |
| --- | --- | --- |
| Whole slide | `global` | `image_pixels` |
| TMA registration | `global` | `tma_map_pixels` |
| Core | `core_<n>` | `core_<n>_pixels` |
| Tissue mask | `core_<n>_mask` | `core_<n>_mask_pixels` |

The reader warns when it uses a registered image with incomplete XY spacing.
The registration and grids that inherit its spacing stay in pixels.
The original registered TIFF supplies spacing for the native corrected
grid and full-resolution crops, even when omitted from the result.
Backsub can copy the X spacing to Y, and version 0.4.1 can write a numeric
X value in µm regardless of its original unit. A recognized rewrite warns
and uses the parent spacing. Unexplained conflicts fail. ASHLAR itself can
write fallback values. Verify the registration metadata before interpreting
physical distances.

Instance labels share their source image's shape and transform. Label
metadata cannot complete a partial source declaration. Tissue masks use
their own spacing and stay in pixels without a warning when it is incomplete.
The reader never infers crop translations from QC centroids.

`obsm["spatial_pixels"]` stores native float64 XY centroids in zero-based
pixel-index coordinates, bounded by width and height minus one. When all
measured grids are calibrated, `obsm["spatial"]` stores
`(xy + 0.5) * spacing_xy_um`. The positions declaration records frame and
unit information. For multiple grids, `obs["spatial_pixel_frame"]` and,
when calibrated, `obs["spatial_frame"]` distinguish the local coordinates.

## Format-specific behavior

- S3segmenter 1.5.6 can write the same nuclei to `cell` and `nuclei` when
  `ignoreCytoplasm` is active. The corresponding products remain `cell`
  and `nucleus` even when both compartments are nuclear. Check the
  [mask record](#import-metadata) before interpreting intensities. Uncertain compartments are
  `unknown`. The `Ring` suffix on `cell`, `nuclei` or `cyto` adds `_ring` to
  the product key. The reader skips the `spots` product and previews whose
  product names end in `Outlines` before the optional `.ome` and TIFF suffixes.
- Corrected images use their own marker CSV and cannot have more planes
  than the registration. Backsub 0.4.1 preserves the original nf-core channel
  and cycle order, allowing gaps after removal. Backsub 0.5.1 renumbers the
  retained channels. Declared corrected TIFF names must match raw marker
  order before suffixing. Coreograph must retain all parent planes.
- MCQuant can overwrite a mean with a mask or intensity property before
  writing the CSV. The reader rejects ambiguous names, including `Area`,
  `perimeter`, `bbox-0` and `A_intensity_max` alongside `A`. The supported
  extra property options are `perimeter`, `bbox` and `intensity_max`.
  Unrecognized property options fail for selected tables.

## Performance and memory

Keep TIFFs available until computation or writing finishes. Even a small
crop can read a full-width strip. See [image chunks and pyramids](../user-guide/spatialdata/rasters.md)
to choose the output resolution.

Allow memory for the complete MCQuant annotations and sparse intensity
table. Each CSV record must fit in 1 MiB. The reader checks ID range and
uniqueness within each mask. To verify that an ID occurs in the mask,
inspect its [native label grid](../user-guide/spatialdata/rasters.md).

## CLI examples

As an alternative to the Python write, convert TEST1 to a fresh store.
Both examples select the same image, linked table and measured mask.

```bash
python -m spatialdata_io mcmicro -i run -o sample-cli.zarr \
    --elements registered_image --elements table --dataset-id TEST1
```

Repeat `--core-ids` or `--segmentation-methods` once per desired value.
Use `--markers-file` for staged panels. Missing requested products fail
before the writer starts.

Reopen the store to inspect the panel and the grid used for segmentation.

```python
from spatialdata import read_zarr

stored = read_zarr("sample-cli.zarr")
products = stored.attrs["spatialdata_io"]["elements"]
markers = [channel["marker"] for channel in products["registered_image"]["channels"]]
grid_role = products["mccellpose_cell_labels"]["grid_role"]
```

## References

- [MCMICRO input and output](https://mcmicro.org/io.html) and [workflow defaults](https://github.com/labsyspharm/mcmicro/blob/65d528e9407f6e32f8d7e7cc3252026a381edf1c/config/defaults.yml)
- [nf-core/mcmicro 2.0.0 results](https://nf-co.re/mcmicro/2.0.0/docs/output) and [publication rules](https://github.com/nf-core/mcmicro/blob/2.0.0/conf/modules.config)
- [S3segmenter mask products](https://github.com/HMS-IDAC/S3segmenter/blob/1.5.6/S3segmenter.py#L535-L549) and [MCQuant measurements](https://github.com/labsyspharm/quantification/blob/1.6.0/mcquant/SingleCellDataExtraction.py)
- [Coreograph crop extraction](https://github.com/HMS-IDAC/UNetCoreograph/blob/2.2.9/UNetCoreograph.py#L743-L769)
- [Backsub 0.4.1](https://github.com/SchapiroLabor/background_subtraction/blob/v0.4.1/background_sub.py), [0.5.1 channel numbering](https://github.com/SchapiroLabor/background_subtraction/blob/v0.5.1/backsub/background_sub.py) and [0.5.1 OME metadata](https://github.com/SchapiroLabor/background_subtraction/blob/v0.5.1/backsub/ome_writer.py)
