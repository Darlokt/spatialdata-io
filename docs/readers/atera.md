# 10x Genomics Atera

## Input

Pass the extracted directory of one native region of interest (ROI) to
{func}`spatialdata_io.atera`. Keep `experiment.spatial`, the 2D focus OME-TIFF
and its linked channel files, and `cells.zarr.zip` for the default read.

```python
from spatialdata_io import atera

sdata = atera("ROI")
```

Use `elements` to specify the **complete list of required outputs**. For
example, to load just the cell mask and TOX3 counts from the tiny ROI, keep
the primary matrix ZIP alongside the manifest and cells ZIP.

```python
from spatialdata_io import atera

sdata = atera("ROI", elements=("table", "cell_labels"), feature_ids=("ENSG00000103460",))
```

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

The result records the reader, package version and manifest format version.
A supplied single-token producer release becomes `atera_analysis_sw_version`.
The source files must remain accessible while lazy data are in use.

### AnnData tables

| AnnData field | Contents |
| --- | --- |
| `X` | Eager CSR-array counts, with cells in barcode order and features in source order. The default retains Gene Expression. |
| `obs_names`, `obs["barcode"]` | Source cell barcodes. |
| `obs["cell_id"]` | Exact signed 64-bit packed cell IDs. |
| `var_names`, `var["feature_id"]` | Stable source feature IDs. Use these for `feature_ids`. |
| `var["feature_name"]`, `var["feature_type"]` | Display name and source feature type. Display names can repeat. |
| `obs["centroid_column"]`, `obs["centroid_row"]`, `obsm["spatial"]` | When both numeric centroid columns are present, they supply float64 XY cell centroids in `global` micrometres. |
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
when the selected fields, encodings and coordinate contracts agree. Use
{func}`spatialdata_io.xenium` for a converted preview with `experiment.xenium`.

The default `path_policy="strict"` confines manifest references to the ROI.
Use `"relaxed"` for staged symlinks to external files. OME-linked peers
must resolve alongside the entry TIFF. Each selected stain requires exactly
one matching sibling TIFF. Unselected images and their sidecars are ignored.

## Selecting elements

Omit `elements` for exactly the two default products. Explicit selections
must contain distinct names from the output table. Passing a single string,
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

## Coordinates and transformations

The `global` ROI frame is in micrometres, with X to the right and Y down.
OME plane mappings determine channel names and order. The manifest and OME
metadata supply the XY pitch. The reader inverts the mask's physical-to-pixel
gain and checks its calibration. Selected masks must agree with one another
and with the **full-resolution** focus YX dimensions when focus is selected.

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

### Post-run H&E and IF

Select `he_image` or `if_image` for `*he_image.ome.tif` or `*if_image.ome.tif`.
After removing `.ome.tif`, append `alignment.csv` for a matrix or
`_keypoints.csv` for landmarks. H&E also recognizes `<sample>_keypoints.csv`.
Competing H&E landmark files are ambiguous.

Automatic registration uses the supplied matrix, including any shear.
With landmarks alone, it fits an Explorer-style similarity with uniform
scale, rotation or reflection, and translation. For H&E, choose
`he_alignment="affine"` to allow shear and unequal axis scales or
`he_alignment="similarity"` to force a similarity fit. Both explicit modes
require usable keypoints and bypass the matrix. With a matrix and paired
landmarks, an unreadable diagnostic or a median residual above ten full-resolution
DAPI pixels triggers a warning. The supplied matrix remains authoritative.

The mapping takes moving stain pixels to full-resolution DAPI pixels and then
applies the manifest pitch once, independently of the selected level. Images
without registration use `he_image_pixels` or `if_image_pixels`. For a separate
file, {func}`spatialdata_io.xenium_aligned_image` accepts the ROI's `pixel_size`
and a matrix or keypoints. Landmarks default to similarity there too. Use
`keypoint_model="affine"` for an explicit affine fit.

## Format-specific behavior

### Expression and segmentation

When reading all cells, a feature-ID selection or an explicit
control-only selection such as `feature_types=["Negative Control Probe"]` can read
selected columns from the optional CSC archive. The control types are
Deprecated Codeword, Genomic Control, Negative Control Codeword, Negative Control
Probe and Unassigned Codeword. Gene Expression, mixed type selections, `"all"`
and selections with a row filter use the CSR archive. The CSR also supplies
counts when the CSC archive is absent, and it always supplies the cell and feature
annotations. The returned counts are an eager CSR array.
A boundary window selects CSR rows only for a boundary-linked table.
The observed CSC archive keeps the logical cell-by-feature shape. It must
agree with the primary matrix on ordered barcodes, packed cell IDs, feature
IDs and count dtype. An invalid selected CSC fails.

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
empty result. Parquet readback can lose unused categories on empty points.

## Performance and memory

Counts are sparse. Memory includes the final CSR array, selected annotations,
embeddings, shapes and any complete cell index required for reconciliation.
The reader batches sparse reads and uses the optional column index for
eligible projections. A gridded selection retains physical boxes and reads
all owners, even outside the window, while projecting vertex payloads.

Constructing points reads tile headers and checks optional gene and codeword
totals. A projection also reads each nonempty tile's half-open gene offsets.
It checks aggregate interval widths against declared totals where available.
Delayed tasks verify decoded codewords against each selected interval and
assigned cells against any complete population already loaded. Tasks return
at most 1,048,576 rows. Projections target 64 MiB of decoded native chunks,
excluding the output frame and scheduler overhead. One row can require larger
chunks. Tasks reopen their files on demand. A payload error may surface at
compute or write time.

A missing selected native chunk with null fill has undefined contents and
fails on access. A declared fill value remains valid for omitted chunks.
There is no way to distinguish a deliberately omitted zero-filled chunk from
a lost one using that declaration alone. Skipped payloads are not validated.

`scale_factors="auto"` uses the [output chunks](../user/rasters.md) to choose
generated levels. An empty sequence requests one scale. Explicit factors
reduce spatial axes including Z and must fit every selected raster. The
selected native grid becomes `scale0`. Output chunks default to CYX
`(1, 1024, 1024)` or CZYX `(1, 8, 256, 256)` with C omitted for labels.

## CLI examples

The command matching the TOX3 selection above writes the linked table and mask.

```bash
python -m spatialdata_io atera -i ROI -o cells.zarr \
    --elements table --elements cell_labels --feature-ids ENSG00000103460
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
