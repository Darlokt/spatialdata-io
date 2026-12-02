# MACSima

{func}`spatialdata_io.macsima` reads processed MACSima exports written by MACS iQ View (MACSiQView): one single-plane OME-TIFF per channel. It returns one lazy channel stack and one metadata-only channel table per processed folder, plus an optional separate stack of nuclear-stain channels. Raw instrument data is not supported.

## Input

Pass a processed MACS iQ View folder with one single-plane OME-TIFF per
channel. Use `parsing_style="processed_multiple_folders"` when the parent
directory contains one folder per stack. See [Folder layouts](#folder-layouts).

```python
from spatialdata_io import macsima

sdata = macsima("run")
channels = sdata.tables["run_table"].var
first_channel = sdata.images["run_image"].isel(c=0)
```

## Output

| Element | Contract |
| --- | --- |
| `images["<stack>_image"]` | Lazy `(c, y, x)` channel stack in source dtype. |
| `tables["<stack>_table"]` | Metadata of the channels of `<stack>_image`. |
| `images["<stack>_nuclei_image"]` | Separate nuclear-stain stack when the selected channels exceed `split_threshold_nuclei_channel` (two DAPI channels by default). |
| `tables["<stack>_nuclei_table"]` | Channel metadata, returned with the separate nuclei stack. |

Channels are ordered by cycle, then by the `name` column (the marker, with `_background` for bleach images), then by the discovered file path. A symlink contributes its own path to that order under either path policy. `exclude_cycles` removes cycles first. A channel is named after its marker, or `R<cycle> <marker>` with `include_cycle_in_channel_names=True`. Repeated names are numbered in channel order, for example `DAPI (1)` and `DAPI (2)`; names are assigned once per stack, so a channel has the same name in both images, and generated names that collide with a real marker fail.

When a stack contains more stain channels named exactly `nuclei_channel_name` than `split_threshold_nuclei_channel`, all of them form the nuclei stack and the main stack keeps only the first and the last of them: the registration reference and the end-of-run image. `split_threshold_nuclei_channel=None` never splits. Bleach images such as `DAPI_background` are never nuclear channels.

The selected channels of a stack must share one dtype, one pixel size, one acquisition profile, and one well and ROI where these are recorded. Different stacks can use different profiles. Each channel is placed on a common pixel grid by its OME plane position, which must be an integral number of pixels; absent positions mean the origin. Position integrality is checked on the decoded OME float64 values; original XML precision beyond float64 is not recovered. The canvas starts at the smallest plane position and spans every channel; uncovered pixels are zero, and padding emits a warning. A position shared by all channels is therefore not represented in the transformation.

Every stack is calibrated in micrometres through its square OME pixel size (declared in micrometres or nanometres). Converted sizes must stay finite and positive and agree within a relative tolerance of `1e-12` across axes and channels. The X size of the first selected channel in stack order supplies the scale. One selected stack uses `global`. Multiple stacks are not registered to each other, so each keeps its own micrometre coordinate system named `<stack>`. A split nuclei stack shares its parent frame. Excluding folders can leave one stack, which then uses `global`.

### AnnData tables

Each table has no observations, `X=None` and one `var` row per image channel, with `var_names` equal to the channel names. It annotates no element.

| Column | Type | Content |
| --- | --- | --- |
| `name` | string | Marker name; bleach images end in `_background`. |
| `cycle` | uint64 | Acquisition cycle from 0 through the uint64 maximum. |
| `imagetype` | string | `stain`, `bleach` or `autofluorescence`. |
| `well` | string | Plate well, or missing. |
| `ROI` | nullable UInt64 | Exact ROI number from 0 through the uint64 maximum, or missing; integers retain precision alongside missing values. |
| `fluorophore` | string | Fluorophore, or missing. |
| `clone` | string | Antibody clone, or missing. |
| `exposure` | float64 | Exposure time in milliseconds, or NaN. |

`sdata.attrs["macsima"]["stacks"][stack_name]` contains the distinct declared `software_versions` and `format_versions`, each as a sorted list. Releases come from `SoftwareVersion` or `Software version`, and preserve the declared spelling. If both keys occur, their values must describe the same release. A leading `v` on a numeric release is equivalent for this comparison. The `SoftwareVersion` spelling supplies the returned text when both keys occur.

Format versions come from `MetadataVersion`. `sdata.attrs["spatialdata_io_format_version"]` is available when every returned channel declares the same metadata version. For example, the OMAP-23 export records metadata `v1.1` and software `1.1.1`. OMAP-10 declares software `v0.15.3` and leaves `MetadataVersion` unset. [OMAP-10 export](https://doi.org/10.5281/zenodo.18196366) · [OMAP-23 export](https://doi.org/10.5281/zenodo.18196452)

## Folder layouts

With `parsing_style="processed_single_folder"` (the default), every TIFF below the folder forms one stack:

```text
run/
├── <channel>.tif
└── <subfolder>/<channel>.ome.tif
```

With `parsing_style="processed_multiple_folders"`, every immediate subfolder forms one stack; TIFFs directly in the root are not read:

```text
experiment/
├── <stack_a>/<channel>.tif
└── <stack_b>/<channel>.tiff
```

Discovery follows these rules:

- TIFFs are found recursively by a case-insensitive `.tif` or `.tiff` suffix and ordered by path. Directories with such a suffix are ignored; any other match must be a regular file, so a dangling symlink fails with `FileNotFoundError` instead of silently dropping a channel.
- Paths beginning with `.` and `__MACOSX` are ignored, so macOS archive metadata is never read. Hidden folders are not even entered, so an unreadable one (a cache, for example) does not fail the read.
- A TIFF without OME-XML is not a channel, and a subfolder without TIFFs is not a stack; both are skipped with a warning.
- `exclude_folder_names` omits subfolders by their exact names, each of which must exist; it is invalid in single-folder mode.
- File names are never interpreted, and renamed files remain readable: an OME `TiffData` UUID equal to the file's own UUID refers to the file itself.

Each stack is named after its folder. A folder name that is not a valid SpatialData element name is repaired with a warning (`my run` becomes `my_run`); rename the folder to choose the name. Folder names that collide after this repair, ignoring case, fail before any TIFF is read.

The public example exports keep one ROI per folder, with file names such as `C-001_S-000_S_APC_R-01_W-D01_ROI-01_A-CD3_C-REA1151.tif` that spell the cycle, acquisition type, fluorochrome, well, ROI, antigen and clone. The reader takes all of these from the OME metadata instead.

## Channel metadata

Every channel file must contain exactly one OME image with one plane (`SizeC`, `SizeZ` and `SizeT` of one), whose TIFF shape matches the OME `SizeY` and `SizeX`. Exactly one of the `MICS cycle type` and `ScanType` annotations must be populated. That key selects the acquisition profile. A newer software release can be read when its export follows one of these profiles. [OMAP-10 export](https://doi.org/10.5281/zenodo.18196366) · [OMAP-23 export](https://doi.org/10.5281/zenodo.18196452)

| Field | `MICS cycle type` profile | `ScanType` profile |
| --- | --- | --- |
| Marker name | screen reagent name before `__` | `Biomarker`, else `Dye` |
| Clone | screen reagent name after `__` | `Clone` |
| Fluorophore | `Fluorochrome` | `Fluorochrome`, else `Dye` |
| Cycle | `Cycle`, else `MICS cycle ID` | `Cycle` |
| Acquisition type | `MICS cycle type`: `AntigenCycle`, `BleachCycle` | `ScanType`: `S`, `B`, `AF` |
| ROI | `ROI ID` | `RoiId` |
| Exposure | `Exposure time`, `Exposure time unit` | `ExposureTime`, `ExposureTimeUnit` |

The well comes from the OME plate's external well identifier. A file may record at most one well. The `MICS cycle type` profile reads at most one screen reagent, and the `ScanType` profile uses the map annotations for the marker and clone. Acquisition types become `stain`, `bleach` or `autofluorescence`. Bleach images append `_background` to the marker name. The marker name, cycle and acquisition type are required. Cycles and ROI IDs are non-negative decimal integers from 0 through 18,446,744,073,709,551,615 (the uint64 maximum). For example, `001` represents ROI 1. Exposure times are finite, non-negative milliseconds, parsed as float64 (`1e-400` becomes zero).

Blank annotation values count as absent. Used keys must agree across annotation groups. Unused keys and fields outside the selected profile are ignored. Missing or competing acquisition type keys and unsupported codes, units or values raise `ReaderFormatError` with the reader, artifact, file path and `MetadataVersion` when present.

## Options and execution

`scale_factors` and `chunks` follow the shared [raster options](../user/rasters.md): by default a single scale and images in `(1, 1024, 1024)` chunks. Vendor-written pyramid levels are not used.

Pixels remain lazy. Computing a small region can require adjacent TIFF tiles or strips, and a whole-plane strip can require the whole plane. Keep source files available until computation or writing finishes.

## Python and command line

```python
from spatialdata_io import macsima

sdata = macsima("experiment", parsing_style="processed_multiple_folders", scale_factors=(2, 2, 2))
sdata.write("experiment.zarr")
```

The CLI mirrors the reader. Repeat list options, and pass `none` to never split nuclei channels:

```bash
python -m spatialdata_io macsima --input experiment --output experiment.zarr \
    --parsing-style processed_multiple_folders --exclude-cycles 15 --split-threshold-nuclei-channel none
```
