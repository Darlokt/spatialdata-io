# 10x Genomics Atera

```{index} !experiment.spatial
```

Use {func}`spatialdata_io.atera` for a native region of interest (ROI)
with `experiment.spatial`. For a preview converted to `experiment.xenium`,
use [Xenium](xenium.md).

The experimental Atera writers can [save a cell-feature matrix](../writers/atera/cell-feature-matrix.md)
or [export transcripts for Proseg](../writers/atera/proseg.md).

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
[Reopen the store](../user-guide/spatialdata/saving.md) or check the
{option}`command options <python -m spatialdata_io atera --input>`.

### Read expression for one gene

Select the table and its target together. The following example needs
`cell_feature_matrix.zarr.zip` and `cells.zarr.zip` beside the manifest, and
a panel containing the TOX3 feature ID. The [file tree](#supported-layouts)
shows where to find other products.

```python
from spatialdata_io import atera

sdata = atera("ROI", elements=("table", "cell_labels"), feature_ids=("ENSG00000103460",))
cells = sdata.tables["table"]
print(cells.var["feature_name"].to_dict())  # {'ENSG00000103460': 'TOX3'}
mask_ids = cells.obs[["cell_id", "label_id"]]
```

This gives one expression column in `cells.X` and the cell mask. Use
`label_id` for the [native mask](../user-guide/spatialdata/rasters.md#select-the-base-array)
and `cell_id` to match transcripts or outlines. To restrict a region,
[choose a window](#selecting-elements) for the table or outlines.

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

The source files must remain accessible while lazy data are in use.

### Import metadata

`sdata.attrs["spatialdata_io"]` records the reader, package version and manifest
`format_version`. If the manifest supplies a single-token producer release,
look under `dataset["source"]["analysis_sw_version"]`. A recovered XY pitch
belongs to `dataset["pixel_calibration"]`. Each selected post-run image has
its own `elements[image_key]["registration"]` record.

### AnnData tables

| AnnData field | Contents |
| --- | --- |
| `X` | Eager CSR-array counts, with cells in barcode order and features in source order. The default retains Gene Expression. |
| `obs_names`, `obs["barcode"]` | Source cell barcodes. |
| `obs["cell_id"]` | Exact signed 64-bit packed cell IDs. |
| `var_names`, `var["feature_id"]` | Stable source feature IDs. Use these for `feature_ids`. |
| `var["feature_name"]`, `var["feature_type"]` | Display name and source feature type. Display names can repeat. |
| `obs["centroid_column"]`, `obs["centroid_row"]`, `obsm["spatial"]` | When present, the matrix columns give X and Y in `global` micrometres. You can [export these float64 centroids to AnnData](../user-guide/spatialdata/legacy_anndata.md) without an image or pixel size. |
| `obs["region"]`, `obs["label_id"]` | For the default table target `cell_labels`, the region names the mask and `label_id` holds its positive uint32 ordinal. For `table_target="cell_boundaries"`, linkage uses `cell_id` instead of `label_id`. |

Both indexes are unnamed and retain their literal columns. IDs pack the
unsigned 32-bit prefix into the low word and the dataset suffix into the high
word of a signed 64-bit integer. Keep the integer representation to preserve
values above 2⁵³. Only two all-ones words together indicate an unassigned
molecule. That sentinel (−1) is invalid for a cell.

The primary archive supplies annotations, including extra columns in its
declared order, full categorical vocabularies, RGBA palettes, differential
expression statistics and embeddings. Column names are sanitized for
storage and collisions fail. The reader retains recognized clustering names,
prefixes, methods, counts and resolution, annotation levels, category names
and differential expression methods as JSON strings in `uns["atera"]` under
`clusterings` and `cell_annotations`. It discards unfamiliar descriptor fields,
including those inside encoded hyperparameters. Malformed supported fields fail.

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

## Selecting elements

With `elements="all"`, read declared primary archives, available native masks and
polygon sets, declared focus and volume images, and matching post-run stains.
Missing required references fail. If the optional CSC copy is absent, use CSR for
feature projection.

Omit `elements` for exactly the two default products. Explicit selections
must contain distinct names from the output table. Passing a bare product name,
an empty selection or options for absent products raises an error.

- A linked `table` requires its target in `elements`. Select `cell_labels`
  for the default target or `cell_boundaries` with `table_target="cell_boundaries"`.
  Use `elements=("table",), table_target=None` for an unlinked table without
  region or instance linkage.
- Select rows by `table_cell_ids` or `table_bbox`. The latter requires
  `cells.zarr.zip` for physical boxes, even for an unlinked table.
- Select columns by `feature_ids` or literal `feature_types`. The default is
  Gene Expression. The scalar `"all"` includes every type. Both axes keep
  matrix order regardless of request order.
- Select molecules independently by exact `transcript_feature_names`.
  Unknown or ambiguous names fail. Projecting the table leaves the full
  transcript vocabulary available.
- Select `cell_boundary_level` for stored gridded outlines, optionally
  restricted by `cell_boundary_bbox`. Zero is the finest gridded detail.
  Omission reads full-resolution polygons. Nuclei use full-resolution records
  because the gridded owner alone cannot identify an individual nucleus.
- Both windows use `(xmin, ymin, xmax, ymax)` in global µm. A source cell box
  must overlap the window with positive area. Touching edges are excluded.
  Only a boundary-linked table intersects both selections. Neither crops
  masks, images, nuclei or points. An unlinked query can return zero rows.
  Empty linked tables and empty requested shape sets fail.

### Choosing a feature selector

| What to select | Python | CLI |
| --- | --- | --- |
| One expression column by exact matrix ID | `feature_ids=("ENSG00000103460",)` | `--feature-ids ENSG00000103460` |
| All columns of one matrix type | `feature_types=("Gene Expression",)` | `--feature-types "Gene Expression"` |
| Every matrix column, including controls | `feature_types="all"` | `--feature-types all` |
| Individual molecules by exact transcript name | `transcript_feature_names=("TOX3",)` | `--transcript-feature-names TOX3` |

Use either `feature_ids` or `feature_types` with `table`. Repeat the CLI
option once per value. Pass `all` alone. Transcript selection requires
`transcripts` and works independently of either table filter.

If you know only the symbol, look up its ID in the panel or in a table
containing all gene expression features. For example, the following read
loads the expression matrix without a mask. Reuse an existing table if you
already have one.

```python
from spatialdata_io import atera

counts = atera("ROI", elements=("table",), table_target=None)
features = counts.tables["table"].var
matching_ids = features.index[features["feature_name"] == "TOX3"].tolist()
print(matching_ids)  # ['ENSG00000103460']
```

Display names can repeat. Inspect all matches before choosing IDs. A
filtered table only contains the columns you previously requested. Other
features, such as controls, can have IDs in a different format. The reader
matches the stored ID exactly.

## Coordinates and transformations

The `global` ROI frame is in micrometres, with X to the right and Y down.
OME plane mappings determine channel names and order. The manifest and OME
metadata supply the XY pitch. The reader inverts the mask's physical-to-pixel
gain and checks its calibration. Selected masks must agree with one another
and with the **full-resolution** focus YX dimensions when focus is selected.


When the manifest omits `pixel_size`, the reader can recover the native
XY pitch from a selected morphology image with complete isotropic OME
spacing or from the inverse XY gains of a validated mask transform.
When both are available, they must agree within float32 rounding.
Morphology and post-run alignment use the native OME pitch in preference
to rounded mask gains. Masks retain their exact inverse gains. The reader
warns and records `calibration_source` (`morphology_ome` or `mask_transform`)
and `pixel_size_um` in `sdata.attrs["spatialdata_io"]["dataset"]["pixel_calibration"]`.
An invalid declared
pitch or conflicting evidence still fails validation. A post-run matrix
or keypoint fit needs the native pitch from the manifest or another
selected product. Transcript coordinates already in µm need no pitch.

`morphology_focus_level` and `morphology_3d_level` select stored XY grids
independently, starting at zero. Each step must have a unique common integer
XY reduction consistent with floor-rounded edges. The volume retains every
stored Z plane and uses the exported Z step. Its `morphology_3d_um` frame
keeps it separate until an axial landmark establishes the offset between
the first plane centre and transcript Z.

Masks use zero for background and one-based source ordinals. Nucleus ordinals
are independent of cell ordinals. Each nucleus carries its parent `cell_id`,
which may repeat. Cell shapes carry `label_id`. Shapes retain their source
vertices and segmentation methods. On the native example, a **positive
half-mask-pixel translation** along X and Y registers the vertices to their
mask labels. The reader applies this transform to polygons alone.

### Register a volume to transcript coordinates

The volume has calibrated voxel spacing. The transcript coordinates already
use `global` micrometres, but spacing alone cannot locate the first image
plane along transcript Z. The 2D focus image has no single Z position.

If you have verified that the XY grids share an origin and orientation and
that Z increases in the same direction, a measured first-plane centre is
enough. SpatialData places voxel centres at 0.5, 1.5, … along each axis.
For a Z step of 3 µm, the first centre is therefore at 1.5 µm in
`morphology_3d_um`. If a landmark places it at 0.75 µm in `global`,
translate by −0.75 µm **after** applying the scale. This example uses the
second stored XY grid. Omit `morphology_3d_level` for full resolution.

```python
from spatialdata.transformations import Sequence, Translation, get_transformation, set_transformation

from spatialdata_io import atera

sdata = atera("ROI", elements=("morphology_3d", "transcripts"), morphology_3d_level=1, scale_factors=())
volume = sdata.images["morphology_3d"]
scale = get_transformation(volume, to_coordinate_system="morphology_3d_um")
axes = ("x", "y", "z")
step_um = scale.to_affine_matrix(axes, axes)[2, 2]
first_plane_um = 0.75  # Example only. Replace with your measured centre in transcript Z.
shift = Translation([first_plane_um - step_um / 2], axes=("z",))
set_transformation(volume, Sequence([scale, shift]), to_coordinate_system="global")
```

This adds a second transform, preserves the calibrated frame and leaves
pixels lazy. Plane `k` now maps to `first_plane_um + k * step_um` in
`global`. If an axis is reversed or XY also differs, use a registration
that accounts for those differences.

### Post-run H&E and IF

Select `he_image` or `if_image` for `*he_image.ome.tif` or `*if_image.ome.tif`.
After removing `.ome.tif`, append `alignment.csv` for a matrix or
`_keypoints.csv` for landmarks. H&E also recognizes `<sample>_keypoints.csv`.
Competing H&E landmark files are ambiguous.

The reader warns for each selected post-run image that remains in its own
pixel frame. It also warns when automatic registration fits a similarity
transform from landmarks because the matrix is absent. An explicit
`he_alignment="similarity"` or `"affine"` requests a fit directly.

Inspect each selected post-run image at
`sdata.attrs["spatialdata_io"]["elements"][image_key]["registration"]`.
The `transform_source` is `matrix`, `keypoints` or `unregistered`.
Registered images use `frame="global"` and `units="micrometer"`. An unregistered
image uses its own frame (`he_image_pixels` or `if_image_pixels`) and
`units="pixel"`. Only a keypoint fit records `fit_model`.

The `landmark_check` field distinguishes `passed` and `high_residual` from
`unavailable` (the check failed), `not_supplied` (matrix alone) and
`not_applicable` (fitted or unregistered). A completed matrix check also stores
`landmark_count`, `median_residual_px` and `max_residual_px` in full-resolution
morphology pixels. The image retains its actual transform.

Automatic registration uses the supplied matrix, including any shear.
With landmarks alone, it fits an Explorer-style similarity with uniform
scale, rotation or reflection, and translation. For H&E, choose
`he_alignment="affine"` to allow shear and unequal axis scales or
`he_alignment="similarity"` to force a similarity fit. Both explicit modes
require usable keypoints and bypass the matrix. With a matrix and paired
landmarks, an unreadable diagnostic or a median residual above ten full-resolution
DAPI pixels triggers a warning. The supplied matrix remains authoritative.

The mapping takes moving stain pixels to full-resolution DAPI pixels and then
applies the native pitch once, independently of the selected level. Images
without registration use `he_image_pixels` or `if_image_pixels`. For a separate
file, {func}`spatialdata_io.xenium_aligned_image` accepts the ROI's `pixel_size`
and a matrix or keypoints. Landmarks default to similarity there too. Use
`keypoint_model="affine"` for an explicit affine fit.

## Format-specific behavior

### Expression and segmentation

Always keep the primary CSR archive for counts and annotations. For all
cells, a feature-ID selection or an explicit control-only selection can
also use `csc_cell_feature_matrix.zarr.zip` when present. Its barcodes, packed
IDs, feature IDs, order and count dtype must match the primary matrix.
An invalid selected archive fails the read. A row filter or selection by
Gene Expression, mixed types or `"all"` uses the primary archive.

Control types are Deprecated Codeword, Genomic Control, Negative Control
Codeword, Negative Control Probe and Unassigned Codeword.

Whenever segmentation and expression participate, the complete populations
must agree before selection. Full cell polygons have a record per cell in mask
order, including zero-vertex placeholders. Gridded cells can be a subset.
The reader checks the selected tile directory and owner indices, decodes
uint8 coordinates relative to the cell box using 255 as the denominator
and closes each ring. Zero vertices mean the outline is absent.

`invalid_geometries="keep"` preserves representable invalid shapes. Use
`"raise"` to reject them or `"drop"` to remove them. Gridded rings with too few
vertices to construct can only be omitted under `"drop"`. Malformed full
rings fail. A boundary-linked table keeps only cells with surviving shapes.
Mask-linked and unlinked rows remain independent of shape omissions.
Dropping a nucleus never removes a cell.

### Decoded transcripts

The count matrix uses the producer's Q20 threshold. Raw points include every
quality and preserve original row ordinals in declared tile order. The
archive's `number_rnas` supplies the total, which can differ from the manifest.
Each point has `qv` (float32), `codeword` and `feature_index` (uint32),
categorical `feature_name`, nullable int64 `cell_id` and boolean
`overlaps_nucleus`. Indices refer to the molecule vocabulary and can differ
from table column positions. A valid feature with no molecules yields a typed
empty result. Dask reserves the feature name `__UNKNOWN_CATEGORIES__` even
when selecting a subset of the vocabulary. Parquet readback can lose unused categories on empty points.

## Performance and memory

Counts, annotations, embeddings and selected shapes use memory immediately.
The table's `X` is a canonical SciPy `csr_array` that remains usable after
the matrix archives close. When filtering features from CSR, the reader
checks the selected rows and counts retained entries before allocating the
output. It then reads the counts once in bounded batches.
Allow for a complete cell index when matching sources. A gridded window
limits the vertices read, but the reader still checks owners outside it.

Transcripts load on demand. Feature selection requires tile offsets.
Invalid codewords, missing data or mismatched cell assignments can surface
during a read or write. Keep the bundle available until writing finishes.
An omitted chunk with a declared fill value is indistinguishable from a
lost chunk with the same fill value. Without a fill value, accessing a
missing chunk fails.

Use the [raster options](../user-guide/spatialdata/rasters.md) to choose chunks and pyramid
levels. Explicit scale factors reduce Z as well as Y and X and must fit
every selected raster. Use `scale_factors=()` for native resolution only.

## CLI examples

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
