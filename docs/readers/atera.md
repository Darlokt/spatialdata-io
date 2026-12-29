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

The default returns the focus image and cell mask. An
[explicit selection](../user-guide/spatialdata/selection.md) replaces
those defaults. Use `elements="all"` to read available
images, masks, outlines, counts and transcripts. Keep the files that
`experiment.spatial` lists for those products.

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

If `experiment.spatial` lacks `pixel_size`, include a morphology image
with equal X and Y spacing or a calibrated mask when registering a stain.
Check the recovered `pixel_size_um` and `calibration_source` under
`sdata.attrs["spatialdata_io"]["dataset"]["pixel_calibration"]`.

:::

### Register a volume to transcript coordinates

Use `morphology_focus_level` and `morphology_3d_level` to select stored XY
resolutions independently. Level 0 is full resolution. The volume keeps
every Z plane and its original Z spacing in `morphology_3d_um`. To place
it in `global`, measure the first plane centre in transcript Z. The focus
image has no single Z position.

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

Select `he_image` or `if_image` for a stain in the ROI directory.
Use the same [filenames and alignment options as Xenium](xenium_alignment.md#use-a-stain-in-the-bundle).
A matrix maps stain pixels to full-resolution DAPI pixels, even if you
selected a coarser focus image. With only landmarks, automatic alignment
fits a similarity transform.

Before overlaying cells, [check the registration](xenium_alignment.md#check-the-alignment).
Without alignment, each stain stays in its own pixel frame.
For a [separate TIFF](xenium_alignment.md#register-a-separate-image), use
{func}`spatialdata_io.xenium_aligned_image` with the ROI's native pixel size.

## How counts and transcripts relate to cells

### Expression and segmentation

Use `cell_feature_matrix.zarr.zip` for counts. Keep it even if you have
the optional `csc_cell_feature_matrix.zarr.zip`. Expression and segmentation
must cover the same cells before selection. Some cells have no outline,
and gridded outlines can cover only a subset.

By default, invalid polygons are kept when possible. Choose
`invalid_geometries="raise"` to reject them or `"drop"` to skip them.
Dropping a cell outline removes its table row only when the table links
to outlines. Dropping a nucleus leaves its cell intact. Malformed
full-resolution rings always raise an error.

### Decoded transcripts

The count matrix uses the producer's Q20 threshold. Points include calls
at every quality. Unassigned molecules have a missing `cell_id`.

```python
from spatialdata_io import atera

points = atera("ROI", elements=("transcripts",)).points["transcripts"]
unassigned = points[points["cell_id"].isna()]
```

Points include XYZ in µm, quality (`qv`), `codeword`, `feature_index`,
`feature_name`, `cell_id` and `overlaps_nucleus`. Use the feature name to
look up a molecule. Its `feature_index` can differ from the corresponding
table column number. A known feature with no molecules returns empty points.

## Performance and memory

Counts, annotations, embeddings and selected polygons load into memory.
A gridded window reduces the number of vertices loaded, but you still
need memory for the full cell index.

Images, masks and transcripts load on demand. Keep files available until
computation or writing finishes. Missing data or mismatched transcript
assignments can surface at that point.

Use the [raster options](../user-guide/spatialdata/rasters.md) to choose chunks and pyramid
levels. Explicit scale factors reduce Z as well as Y and X and must fit
every selected raster. Use `scale_factors=()` for native resolution only.

## Supported layouts

Each file has its own format version. Common combinations include
`experiment.spatial` **1.x**, cell and transcript archives **6.x** and
count matrices **0.x**. Other major versions trigger a warning. You can
still read the selected elements if their fields and encodings match.

This example shows four focus channels. Two-channel exports contain DAPI
and 18S.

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

Keep the files named in `experiment.spatial` inside the ROI directory.
For trusted symlinks to external files, use
[`path_policy="relaxed"`](../user-guide/spatialdata/paths.md).
Keep linked OME-TIFF channels together.

### Import metadata

In `sdata.attrs["spatialdata_io"]`, `format_version` identifies the manifest.
For the files used in this import, look under the following keys.

| To check | Look under |
| --- | --- |
| Analysis software | `dataset["source"]["analysis_sw_version"]` |
| Cell archive | `dataset["source"]["cells"]["archive_version"]` |
| Count matrix | `dataset["source"]["count_matrix"]["format_version"]` |
| Optional column index | `dataset["source"]["csc_count_matrix"]["format_version"]` |
| Transcript archive | `elements["transcripts"]["source"]["archive_version"]` |

The table keeps available clustering and cell annotation details in
`table.uns["atera"]`.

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
