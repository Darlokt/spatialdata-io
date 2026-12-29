# MCMICRO

{func}`spatialdata_io.mcmicro` reads a whole slide or numbered tissue
microarray (TMA) cores from one labsyspharm MCMICRO or nf-core/mcmicro sample.

## Input

Pass the run directory with `qc/params.yml` or one `pipeline_info/params_*.json`.
The example needs one registered image and its original marker panel.
For several registrations, pass `dataset_id` without the TIFF or terminal
`.ome` suffix. If both reports exist, select `pipeline="labsyspharm"` or
`pipeline="nf_core"`.

## Quick conversion

Choose one method and a new output directory. Keep the input available
until writing finishes.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import mcmicro

sdata = mcmicro(
    "run",
    elements=("registered_image",),
)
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
[Reopen the store](../user-guide/spatialdata/saving.md#reopen-the-store) or check the
{option}`command options <python -m spatialdata_io mcmicro --input>`.

### Inspect the result in Python

Use `sdata` from the Python tab or set `sdata = stored` after reopening.

```python
products = sdata.attrs["spatialdata_io"]["elements"]
channels = products["registered_image"]["channels"]
marker_names = [channel["marker"] for channel in channels]
print(len(marker_names), marker_names[:5])
```

Check the channel count and order against the original panel.
Background subtraction can remove channels. Corrected images and their
measurements use the reduced panel.

## Selecting elements

| Task | `elements` | Required sources |
| --- | --- | --- |
| Inspect the original slide | `("registered_image",)` | Registration and original panel |
| Inspect corrected channels | `("background_subtracted_image",)` | Registration grid, Backsub image and reduced panel |
| Read TMA crops | `("core_images",)` | Numbered crops, parent grid and panel |
| Read tissue masks | `("tissue_masks",)` | Numbered Coreograph masks |
| Inspect segmentations | `("segmentations",)` | Instance masks and source grids |
| Analyze measured objects | `("table",)` | MCQuant CSVs, measured panel, masks with rows and source grids |
| Include unmeasured masks too | `("table", "segmentations")` | Same inputs plus remaining segmentations |

Omitting `elements` and passing `"all"` both require the registration and
panel, declared Backsub outputs and, for TMA, cores and tissue masks.
Available segmentations and measurements are included. **Request `table`
explicitly if measurements are essential.**

An [explicit selection](../user-guide/spatialdata/selection.md) replaces the defaults.
Use `core_ids` for positive TMA core numbers and `segmentation_methods`
for exact method IDs. With both filters, each requested pair is required.
An explicit table request needs rows for every requested group. Header-only
files still need valid schemas and grids.

## Output

Images are lazy CYX arrays in source dtype. `registered_image` and
`background_subtracted_image` keep their selector names. Crops become
`core_<n>_image`. Lazy integer YX labels include `core_<n>_tissue_mask`
and `<method>_<product>_labels`. TMA instances add `core_<n>_`.

| nf-core method ID | Whole-slide label key | Compartment |
| --- | --- | --- |
| `mccellpose` | `mccellpose_cell_labels` | Cell |
| `mesmer` | `mesmer_nucleus_labels` | Nucleus |
| `cellpose` | `cellpose_instance_labels` | Unknown |

**Check the compartment before interpreting intensities.** With
`ignoreCytoplasm`, S3segmenter can write the same nuclei to `cell` and
`nuclei`. If the option is absent, the reader assumes this default for
1.5.0–1.5.7 and leaves the compartment unknown for other releases.

### AnnData tables

Selecting `table` also returns the measured instance masks. The unique pair
`obs["region"]` and `obs["CellID"]` identifies the mask key and positive
uint64 label. IDs may repeat across masks. Rows follow numeric core,
lexical method and product, then CSV order, with zero-based string names.

`X` is an eager float64 CSR array of finite mean intensities. `var` follows
the measured panel. Repeated labsyspharm markers `A, B, A` become
`A_1, B, A_2`. Generated collisions fail.

### Count measured objects by mask

For the [nf-core TEST1 run](#supported-layouts), read the registered
image alongside the table and its masks.

```python
from spatialdata_io import mcmicro

sdata = mcmicro("run", elements=("registered_image", "table"), dataset_id="TEST1")
table = sdata.tables["table"]
instances_per_mask = table.obs["region"].value_counts()
products = sdata.attrs["spatialdata_io"]["elements"]
mask = products["mccellpose_cell_labels"]
print(instances_per_mask.head(), table.n_vars)
print(mask["method"], mask["compartment"])
sdata.write("sample-python.zarr")
```

Expect 2,119 measurements for `mccellpose_cell_labels`, four intensities
per row and compartment `cell`.

## Select a dataset on the command line

Convert the same TEST1 selection. Repeat `--core-ids` or
`--segmentation-methods` for multiple values.

```bash
python -m spatialdata_io mcmicro -i run -o sample-cli.zarr \
    --elements registered_image --elements table --dataset-id TEST1
```

## Coordinates and transformations

Raster origins are the upper-left pixel edge. Complete OME XY sizes
calibrate the registered slide. Otherwise the reader warns and uses pixels.

| Grid | Micrometre frame | Pixel frame |
| --- | --- | --- |
| Whole slide | `global` | `image_pixels` |
| TMA registration | `global` | `tma_map_pixels` |
| Core | `core_<n>` | `core_<n>_pixels` |
| Tissue mask | `core_<n>_mask` | `core_<n>_mask_pixels` |

Corrected images and full-resolution crops inherit registration spacing,
even when the registration is omitted. Each core has its own origin.
QC centroids cannot establish crop translations. Instance labels share
their image grid. Tissue masks use independent grids and default to pixels
without warning if spacing is incomplete.

`obsm["spatial_pixels"]` stores float64 XY centroids as zero-based pixel
indices. If every measured grid is calibrated, `obsm["spatial"]` gives
`(xy + 0.5) * spacing_xy_um`. For multiple grids, group rows by
`obs["spatial_pixel_frame"]` or the calibrated `obs["spatial_frame"]`
before comparing positions.

## Performance and memory

The Python reader returns lazy rasters. Keep TIFFs available
until computation or writing finishes. A crop can read a full-width strip.
Check label membership on the [native grid](../user-guide/spatialdata/rasters.md).
The reader checks ID range and uniqueness without scanning pixels.

Allow memory for all MCQuant annotations and sparse intensities.
Each CSV record must fit in 1 MiB.

## Supported layouts

### labsyspharm MCMICRO

For whole slides, `workflow.tma` is false. `workflow.background` enables
correction. The measured ID is the sample or its `_backsub` ID.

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

Use the same registration and panel layout with `workflow.tma` set to
true for numbered downstream products.

```text
run/
├── dearray/
│   ├── <n>.ome.tif
│   └── masks/<n>_mask.tif
├── segmentation/<method>-<n>/<product>.ome.tif
└── quantification/<n>--<method>_<token>.csv
```

Both workflows require positive core numbers without leading zeros.
Flat numbered cores need a unique parent even with `dataset_id`.
Map images and QC centroids are ignored.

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

`backsub` and `tma_dearray` enable optional branches. The `segmentation`
declaration names methods. Only one nf-core parameter report is allowed.

The [published TEST1 run](https://github.com/mc2-center/spatialdata-io/releases/tag/test-data)
contains an uncorrected whole slide measured with MCCellpose. The TMA,
correction and other segmenter layouts above follow nf-core 2.0.0 publication
rules and have been checked with synthetic data. Custom publication rules,
other segmenters and resampled grids are unsupported.

## Marker panels and measurements

For an incomplete nf-core marker report, supply the original wide CSV
as `markers_file`. [Relative paths](../user-guide/spatialdata/paths.md)
start at the run root. Backsub always uses its own reduced panel.

Verify registration metadata before measuring distances. ASHLAR can
write fallback values. A recognized Backsub spacing rewrite warns and
uses the parent spacing. Unexplained conflicts fail.

:::{dropdown} Match mask and measurement filenames

- labsyspharm splits the directory at the first hyphen and uses the mask
  basename before its first dot as the CSV token. S3 `cell`, `nuclei` and
  `cyto` become `cell`, `nucleus` and `cytoplasm`. `Ring` adds `_ring`.
  `spots` and `Outlines` previews are skipped.
- nf-core uses `<sample>` or `<sample>_<n>` as owner. Look for
  `mccellpose/<owner>_mask.ome.tif`, `deepcell_mesmer/<owner>_mask.tif`
  or `cellpose/<owner>_mask.tif`. Cellpose also accepts `*_cp_masks.tif`.
- MCQuant accepts `<owner>.csv` and composites such as `1_TEST1_1_mask.csv`.
  A dot in `S.2_mask.tif` can yield `S.2_S.csv`. Mesmer and MCCellpose also
  accept the full owner token. Ambiguous owners or conflicting cores fail.
:::

:::{dropdown} Check marker panels and MCQuant columns

- Wide panels require `marker_name`. nf-core needs unique names and
  unique positive decimal cycle/channel pairs without leading zeros.
  Original numbering starts at channel 1 and allows no gaps or reversals.
  The prelude report needs `row_id` (contiguous from 1), `variable_name`
  and `value`. Extra report columns are ignored.
- Corrected TIFF names must follow retained marker order. Backsub 0.4.1
  keeps nf-core numbering with gaps. Version 0.5.1 renumbers channels.
  Cores retain every parent plane.
- MCQuant needs `CellID`, all canonical marker names, `X_centroid` and
  `Y_centroid`. Use the same nonempty unique fields in any order across
  files. `region` is reserved. IDs accept decimal or hexadecimal with
  surrounding spaces or tabs. Measurements and morphology require finite
  float64 values. Only empty optional numeric fields mean missing.
  Extra fields retain literal text, including empty strings and quoted newlines.
- Centroids must lie in `[0, size - 1]`. Area ranges from one to the pixel
  count, axis lengths are nonnegative, shape ratios lie in [0, 1] and
  orientation in [−π/2, π/2] radians.
- MCQuant can overwrite means with properties. Ambiguous names such as
  `Area` or `A_intensity_max` alongside `A` fail. Supported extra properties
  are `perimeter`, `bbox` and `intensity_max`.
:::

### Import metadata

In `sdata.attrs["spatialdata_io"]`, `dataset` identifies `dataset_id` and
`source.pipeline` with any known labsyspharm `revision`. Under `elements`,
image `channels` follow C order. `name` includes duplicate suffixes.
`marker` and `source_name` retain `marker_name`. Decimal `cycle`,
`cycle_number` and `channel_number` stay as text in `source` when available.

Mask records give `method`, `compartment`, `grid_role`, `source.mask`
and `source.product`. Core images and instance masks also give `core_id`
and `parent_grid_role`. Tissue masks carry only `core_id`.

## References

- [MCMICRO input and output](https://mcmicro.org/io.html) and [workflow defaults](https://github.com/labsyspharm/mcmicro/blob/65d528e9407f6e32f8d7e7cc3252026a381edf1c/config/defaults.yml)
- [nf-core/mcmicro 2.0.0 results](https://nf-co.re/mcmicro/2.0.0/docs/output) and [publication rules](https://github.com/nf-core/mcmicro/blob/2.0.0/conf/modules.config)
- [S3segmenter mask products](https://github.com/HMS-IDAC/S3segmenter/blob/1.5.6/S3segmenter.py#L535-L549) and [MCQuant measurements](https://github.com/labsyspharm/quantification/blob/1.6.0/mcquant/SingleCellDataExtraction.py)
- [Coreograph crop extraction](https://github.com/HMS-IDAC/UNetCoreograph/blob/2.2.9/UNetCoreograph.py#L743-L769)
- [Backsub 0.4.1](https://github.com/SchapiroLabor/background_subtraction/blob/v0.4.1/background_sub.py), [0.5.1 channel numbering](https://github.com/SchapiroLabor/background_subtraction/blob/v0.5.1/backsub/background_sub.py) and [0.5.1 OME metadata](https://github.com/SchapiroLabor/background_subtraction/blob/v0.5.1/backsub/ome_writer.py)
