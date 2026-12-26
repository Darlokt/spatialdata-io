# 10x Genomics Atera

```{index} !experiment.spatial
```

Use {func}`spatialdata_io.atera` for a native region of interest (ROI)
with `experiment.spatial`. For a preview converted to `experiment.xenium`,
use [Xenium](xenium.md).

The experimental Atera writers can [save a cell-feature matrix](../writers/atera.md#save-a-cell-feature-matrix)
or [export transcripts for Proseg](../writers/atera.md#prepare-transcripts-for-proseg).

## Input

Pass the extracted directory of one ROI. Keep the manifest, 2D focus
OME-TIFF and its linked channel files, and `cells.zarr.zip` together.
Leave the inner ZIPs intact. The default read returns the focus image
and cell mask in the same physical frame.

## Quick conversion

Choose one method and a new output directory. Keep the input available
until writing finishes.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import atera

sdata = atera("ROI")
print(
    list(sdata.images),
    list(sdata.labels),
)
sdata.write("sample.zarr")
```
:::
:::{tab-item} Command line
:sync: cli

```bash
python -m spatialdata_io atera -i ROI -o sample.zarr
```
:::
::::

The store contains the focus image `morphology_focus` and the mask `cell_labels`.
[Reopen the store](../user-guide/spatialdata/saving.md#reopen-the-store) or check the
{option}`command options <python -m spatialdata_io atera --input>`.

### Read expression for one gene

Select the table and its target together. The following example needs
`cell_feature_matrix.zarr.zip` and `cells.zarr.zip` beside the manifest, and
a panel containing the TOX3 feature ID. The [file tree](#supported-layouts)
shows where to find other products.

```python
from spatialdata_io import atera

sdata = atera(
    "ROI",
    elements=("table", "cell_labels"),
    feature_ids=("ENSG00000103460",),
)
cells = sdata.tables["table"]
print(cells.var["feature_name"].to_dict())  # {'ENSG00000103460': 'TOX3'}
mask_ids = cells.obs[["cell_id", "label_id"]]
```

This gives one expression column in `cells.X` and the cell mask. Use
`label_id` for the [native mask](../user-guide/spatialdata/rasters.md#select-the-base-array)
and `cell_id` to match transcripts or outlines. To restrict a region,
[choose a window](#select-cells-in-a-window) for the table or outlines.

## Output

| Element | SpatialData collection | Representation |
| --- | --- | --- |
| `morphology_focus` (default) | images | Lazy uint16 CYX focus image in ROI µm |
| `cell_labels` (default) | labels | Lazy uint32 YX cell mask in ROI µm |
| `nucleus_labels` | labels | Lazy uint32 YX nucleus mask in ROI µm |
| `cell_boundaries` | shapes | Eager cell polygons in µm indexed by packed cell ID |
| `nucleus_boundaries` | shapes | Eager nucleus polygons in µm indexed by nucleus ordinal |
| `morphology_3d` | images | Lazy uint16 CZYX volume in its own calibrated frame |
| `he_image`, `if_image` | images | Independent lazy post-run TIFFs in ROI µm when registered, otherwise in pixels |
| `table` | tables | Eager cell-by-feature expression and annotations |
| `transcripts` | points | Lazy float32 XYZ molecules in ROI µm, including controls and unassigned molecules |

### AnnData tables

| AnnData field | Contents |
| --- | --- |
| `X` | Sparse CSR counts in matrix order. The default retains Gene Expression. |
| `obs_names`, `obs["barcode"]` | Source cell barcodes. |
| `obs["cell_id"]` | Exact signed 64-bit packed cell IDs. |
| `var_names`, `var["feature_id"]` | Stable source feature IDs. Use these for `feature_ids`. |
| `var["feature_name"]`, `var["feature_type"]` | Display name and source feature type. Display names can repeat. |
| `obs["centroid_column"]`, `obs["centroid_row"]`, `obsm["spatial"]` | Optional [float64 XY centroids](../user-guide/spatialdata/legacy_anndata.md) in `global` µm |
| `obs["region"]` | Linked target. Use positive uint32 `label_id` for `cell_labels` or `cell_id` for `cell_boundaries`. |

**Keep `cell_id` as an integer** to preserve values above 2⁵³.
See [decoded transcripts](#decoded-transcripts) for unassigned molecules.

## Selecting elements

Omit `elements` for just the focus image and cell mask. An
[explicit sequence](../user-guide/spatialdata/selection.md) requires every
named product. `elements="all"` discovers declared archives and images,
available masks and polygon sets, and matching post-run stains.
Missing required references fail.

| Task | Selection | Files besides `experiment.spatial` |
| --- | --- | --- |
| Read counts alone | `elements=("table",), table_target=None` | `cell_feature_matrix.zarr.zip` |
| Link counts to the mask | `elements=("table", "cell_labels")` | Matrix and `cells.zarr.zip` |
| Link counts to outlines | `elements=("table", "cell_boundaries"), table_target="cell_boundaries"` | Matrix and `cells.zarr.zip` |
| Read molecules | `elements=("transcripts",)` | `transcripts.zarr.zip` |
| Read a volume | `elements=("morphology_3d",)` | Declared 3D TIFFs |

### Choosing a feature selector

| What to select | Python | CLI |
| --- | --- | --- |
| One expression column by exact matrix ID | `feature_ids=("ENSG00000103460",)` | `--feature-ids ENSG00000103460` |
| All columns of one matrix type | `feature_types=("Gene Expression",)` | `--feature-types "Gene Expression"` |
| Every matrix column, including controls | `feature_types="all"` | `--feature-types all` |
| Individual molecules by exact transcript name | `transcript_feature_names=("TOX3",)` | `--transcript-feature-names TOX3` |

Choose either `feature_ids` or `feature_types` for the table. Repeat CLI
options for multiple values and pass `all` alone. Transcript selection is
independent. Unknown or ambiguous molecule names fail.

Display names can repeat. To find the ID for a symbol, inspect all matches
in an unfiltered gene expression table or the source panel.

```python
from spatialdata_io import atera

counts = atera("ROI", elements=("table",), table_target=None)
features = counts.tables["table"].var
matching_ids = features.index[features["feature_name"] == "TOX3"].tolist()
print(matching_ids)  # ['ENSG00000103460']
```

### Select cells in a window

Use `table_cell_ids` or `table_bbox` to select table rows in matrix order.
A table window needs `cells.zarr.zip` even for an unlinked table.
Use `cell_boundary_bbox` with `cell_boundary_level` for gridded outlines.
Level zero is the finest gridded detail. Omit both for full-resolution outlines.

```python
from spatialdata_io import atera

window = (0, 0, 500, 500)  # Replace with a populated region in your ROI.
region = atera(
    "ROI",
    elements=("table", "cell_boundaries"),
    table_target="cell_boundaries",
    cell_boundary_level=0,
    cell_boundary_bbox=window,
)
```

Both windows use `(xmin, ymin, xmax, ymax)` in `global` µm. A cell's source
box must overlap the window with positive area. Touching edges are excluded.
The example keeps complete outlines and their linked table rows. Adding
`table_bbox` intersects the two selections for a boundary-linked table.
Masks, images, nuclei and points stay uncropped. An unlinked table may be
empty. Empty linked tables and empty requested shape sets fail.

## Coordinates and transformations

The `global` ROI frame uses µm with X right and Y down. OME metadata gives
channel order and names. Selected masks must agree with each other and
the full-resolution focus image in YX dimensions.

Masks use zero for background and one-based ordinals for labels. Nucleus
ordinals are independent of cell ordinals. Nuclei carry the parent's
`cell_id`, which can repeat. Cell shapes carry `label_id`. A positive
half-mask-pixel translation in X and Y registers source vertices to
their masks. Use the shape transform for overlays.

:::{dropdown} Check pixel calibration

If the manifest omits `pixel_size`, select a morphology image with isotropic
OME spacing or a calibrated mask alongside any registered stain. OME takes
precedence over rounded mask gains. Masks retain their exact inverse gains.
Invalid declarations or disagreements beyond float32 rounding fail.

On recovery, the reader warns and records `pixel_size_um` and
`calibration_source` (`morphology_ome` or `mask_transform`) in
`sdata.attrs["spatialdata_io"]["dataset"]["pixel_calibration"]`.
:::

### Register a volume to transcript coordinates

`morphology_focus_level` and `morphology_3d_level` independently select
stored XY grids starting at zero. Each step needs one common integer XY
reduction with floor-rounded edges. The volume keeps every Z plane and
the exported Z step in `morphology_3d_um`. To place it in `global`, measure
the first plane centre in transcript Z. The focus image has no single Z position.

First verify the XY grids share an origin and orientation and Z increases
in the same direction. The first voxel centre is half a step from the origin.
With 3 µm steps and a measured centre of 0.75 µm, translate by −0.75 µm
**after** scaling. This example selects the second stored XY grid.

```python
from spatialdata.transformations import (
    Sequence,
    Translation,
    get_transformation,
    set_transformation,
)

from spatialdata_io import atera

sdata = atera(
    "ROI",
    elements=("morphology_3d", "transcripts"),
    morphology_3d_level=1,
    scale_factors=(),
)
volume = sdata.images["morphology_3d"]
scale = get_transformation(volume, to_coordinate_system="morphology_3d_um")
axes = ("x", "y", "z")
step_um = scale.to_affine_matrix(axes, axes)[2, 2]
first_plane_um = 0.75  # Replace with the measured centre in transcript Z.
shift = Translation([first_plane_um - step_um / 2], axes=("z",))
set_transformation(volume, Sequence([scale, shift]), to_coordinate_system="global")
```

Plane `k` now maps to `first_plane_um + k * step_um` in `global`.
The original transform remains available and pixels stay lazy.

### Post-run H&E and IF

Select `he_image` or `if_image` for `*he_image.ome.tif` or `*if_image.ome.tif`.
After removing `.ome.tif`, append `alignment.csv` for a matrix or
`_keypoints.csv` for landmarks. H&E also recognizes `<sample>_keypoints.csv`.
Competing H&E landmark files are ambiguous.

In automatic mode a matrix maps stain pixels to full-resolution DAPI pixels.
The reader applies the native pitch once, regardless of selected level.
With landmarks alone, it warns and fits a similarity (uniform scale,
rotation or reflection, and translation). Without registration, it warns
and uses `he_image_pixels` or `if_image_pixels`.

**Only H&E** checks a matrix against paired landmarks. An unreadable
check or a median residual above ten full-resolution DAPI pixels warns.
The matrix remains in use. IF with a matrix skips keypoints.
For H&E use `he_alignment="similarity"` or `"affine"` to fit landmarks
directly, bypassing any matrix. Affine allows shear and unequal axis scales.

For a separate TIFF use {func}`spatialdata_io.xenium_aligned_image` with
the ROI's native `pixel_size` and a matrix or keypoints. See the
[standalone alignment examples](xenium_alignment.md#register-a-separate-image).

## How counts and transcripts relate to cells

### Expression and segmentation

Keep the primary CSR archive for counts and annotations. For all cells,
a feature-ID or control-only selection may also use the optional CSC copy.
An invalid copy fails if selected. Gene Expression, mixed types, `"all"`
and row filters use the primary archive.

Expression and segmentation must cover the same cells before selection.
Zero vertices indicate an absent outline. Gridded outlines may cover only
a subset. Nuclei use full-resolution records to distinguish individual nuclei.

`invalid_geometries="keep"` retains representable invalid shapes.
Use `"raise"` to reject them or `"drop"` to remove them. Only `"drop"`
can skip gridded rings with too few vertices. Malformed full rings fail.
**Only a boundary-linked table loses rows** when outlines disappear.
Dropping a nucleus leaves its cell intact.

### Decoded transcripts

The count matrix uses the producer's Q20 threshold. Points include calls
at every quality. Unassigned molecules have a missing `cell_id`.

```python
from spatialdata_io import atera

points = atera("ROI", elements=("transcripts",)).points["transcripts"]
unassigned = points[points["cell_id"].isna()]
```

Each point retains its tile-order row ordinal, float32 XYZ and `qv`,
uint32 `codeword` and `feature_index`, categorical `feature_name`,
nullable int64 `cell_id` and boolean `overlaps_nucleus`. Feature indices
refer to the molecule vocabulary and can differ from table column positions.
A known feature with no molecules returns empty points. Parquet readback
can lose unused categories on empty points.

## Performance and memory

Allow memory for counts, annotations, embeddings, selected shapes and the
complete cell index when matching sources. A gridded window limits vertex
reads. The reader still checks owners outside it.

Images, masks and transcripts load on demand. Keep files available until
computation or writing finishes. Bad codewords, missing data or mismatched
cell assignments can fail then. Feature selection requires tile offsets.

Use the [raster options](../user-guide/spatialdata/rasters.md) to choose chunks and pyramid
levels. Explicit scale factors reduce Z as well as Y and X and must fit
every selected raster. Use `scale_factors=()` for native resolution only.

## Supported layouts

The manifest identifies the native files for an ROI. Keep the inner Zarr v2
ZIPs intact. This example includes the four-channel profile, the optional
column index and post-run images. The two-channel profile has DAPI and 18S.

```text
ROI/
  experiment.spatial
  cells.zarr.zip
  cell_feature_matrix.zarr.zip
  csc_cell_feature_matrix.zarr.zip
  transcripts.zarr.zip
  morphology_2d/
    ch0000_dapi.ome.tif
    ch0001_atp1a1_cd45_e-cadherin.ome.tif
    ch0002_18s.ome.tif
    ch0003_alphasma_vimentin.ome.tif
  morphology_3d/
    ch0000_dapi_3d.ome.tif
  sample_he_image.ome.tif
  sample_he_imagealignment.csv
  sample_keypoints.csv
  sample_if_image.ome.tif
  sample_if_imagealignment.csv
```

The tested native bundle uses manifest 1.2, cells 6.3, transcripts 6.0 and
matrix 0.1. Each declares its own version. Other version numbers are accepted
when the selected fields, encodings and coordinate contracts agree.

The default `path_policy="strict"` confines manifest references to the ROI.
Use `"relaxed"` for staged symlinks to external files. OME-linked peers
must resolve alongside the entry TIFF. Each selected stain requires exactly
one matching sibling TIFF. Unselected images and their sidecars are ignored.

### Import metadata

`sdata.attrs["spatialdata_io"]` records the reader, package version and manifest
`format_version`. If the manifest supplies a single-token producer release,
look under `dataset["source"]["analysis_sw_version"]`. A recovered XY pitch
belongs to `dataset["pixel_calibration"]`. Each selected post-run image has
its own `elements[image_key]["registration"]` record.

See the [shared registration fields](xenium_alignment.md#check-the-alignment)
for the frame, fit model and H&E landmark diagnostics.

:::{dropdown} Matrix annotations and archive checks

The primary archive retains extra columns in declared order, categorical
vocabularies, RGBA palettes, differential expression statistics and embeddings.
Storage-name collisions fail. `uns["atera"]` holds `clusterings` and
`cell_annotations` as JSON strings. Supported fields include names, prefixes,
methods, counts, resolution, annotation levels, categories and differential
expression methods. Unrecognized fields are discarded, including inside
encoded hyperparameters. Malformed supported fields fail.

The optional CSC copy must match primary barcodes, packed cell IDs,
feature IDs, order and count dtype. Control types are Deprecated Codeword,
Genomic Control, Negative Control Codeword, Negative Control Probe and
Unassigned Codeword.

The low 32 bits of a packed ID hold the unsigned prefix and the high bits
hold the dataset suffix. Two all-ones words encode an unassigned molecule
(−1), invalid for a cell. The transcript archive's `number_rnas` gives
the total, which can differ from the manifest. Dask reserves
`__UNKNOWN_CATEGORIES__` even for a feature subset. Missing chunks fail
on access unless the archive specifies a fill value, which can mask data loss.
:::

## Select counts, molecules or stains on the command line

Use a fresh destination for each conversion. This command matches the TOX3
selection above and writes the linked table and mask.

```bash
python -m spatialdata_io atera -i ROI -o cells.zarr \
    --elements table --elements cell_labels --feature-ids ENSG00000103460
```

For individual TOX3 molecules, use the name from the transcript archive.

```bash
python -m spatialdata_io atera -i ROI -o molecules.zarr \
    --elements transcripts --transcript-feature-names TOX3
```

To force a general affine fit for a post-run H&E image, use the matching
landmark file beside the TIFF.

```bash
python -m spatialdata_io atera -i ROI -o he.zarr --elements he_image --he-alignment affine
```

## References

- [10x Genomics, Atera output bundle](https://www.10xgenomics.com/support/software/atera-onboard-analysis/latest/analysis/output-understanding-outputs)
- [10x Genomics, Cell segmentation Zarr output](https://www.10xgenomics.com/support/jp/software/atera-onboard-analysis/latest/analysis/output-zarr-cell)
- [10x Genomics, Transcript Zarr output](https://www.10xgenomics.com/support/cn/software/atera-onboard-analysis/latest/analysis/output-zarr-tx)
- [10x Genomics, Cell-feature matrix Zarr output](https://www.10xgenomics.com/support/jp/software/atera-onboard-analysis/latest/analysis/output-zarr-cfmatrix)
- [10x Genomics, Atera experiment file metadata and versions](https://www.10xgenomics.com/support/software/atera-onboard-analysis/latest/advanced/experiment-file)
- [10x Genomics, Generating the 3D morphology image](https://www.10xgenomics.com/support/software/atera-onboard-analysis/latest/algorithms-overview/algo1_3d-image)
- [10x Genomics, Image alignment in 10x Explorer](https://www.10xgenomics.com/support/software/tenx-explorer/latest/tutorials/image-alignment)
