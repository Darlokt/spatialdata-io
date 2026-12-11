# 10x Genomics Atera

{func}`spatialdata_io.atera` reads one native 10x Atera ROI.

## Input

Pass the extracted ROI directory containing `experiment.spatial`. The
default read needs the manifest's 2D focus TIFF and `cells.zarr.zip`. For
expression, also keep the native count archive and set `include_table=True`.
See [ROI layout](#roi-layout) for the other optional artifacts.

```python
from spatialdata_io import atera

sdata = atera("ROI")
focus = sdata.images["morphology"]
```

## Output

| Element | When returned |
| --- | --- |
| `images["morphology"]` | On by default (`morphology_level=0`). Lazy CYX focus image. |
| `labels["cell_labels"]` | On by default (`include_cell_labels=True`). Lazy YX cell mask. |
| `images["morphology_3d"]` | With `morphology_3d_level=0` or another stored level. Lazy CZYX stain stack. |
| `labels["nucleus_labels"]` | With `include_nucleus_labels=True`. Lazy YX mask with one ordinal per nucleus. |
| `shapes["cell_boundaries"]`, `shapes["nucleus_boundaries"]` | With `include_cell_boundaries=True` or `include_nucleus_boundaries=True`, respectively. Eager polygons. |
| `images["he_image"]`, `images["if_image"]` | With `include_aligned_images=True` when the corresponding TIFFs are present. |
| `tables["table"]` | With `include_table=True`. Eager sparse cell-by-feature expression. |
| `points["transcripts"]` | With `include_transcripts=True`. Lazy XYZ molecule records in ROI micrometres. |

The focus image and masks use `global` in ROI micrometres. The stain stack
uses its own `morphology_3d_um` frame.

```{warning}
Whole-transcriptome matrices can require several gigabytes even in sparse form.
Use `feature_ids` to read a subset by stable feature ID.
```

```python
one_gene = atera("ROI", include_table=True, feature_ids=["ENSG00000121410"])
table = one_gene.tables["table"]
counts = table.X
```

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

Set `feature_types="all"` for every type, supply a sequence of exact type names,
or supply `feature_ids`. Unknown, duplicate or empty feature selections raise
an error. When reading all cells, a feature-ID selection or an explicit
control-only selection such as `feature_types=["Negative Control Probe"]` can read
selected columns from the optional CSC archive. The control types are
Deprecated Codeword, Genomic Control, Negative Control Codeword, Negative Control
Probe and Unassigned Codeword. Gene Expression, mixed type selections, `"all"`
and selections with a row filter use the CSR archive. The CSR also supplies
counts when the CSC archive is absent, and it always supplies the cell and feature
annotations. The returned counts are an eager CSR array. [10x matrix format](https://www.10xgenomics.com/support/software/atera-onboard-analysis/latest/analysis/output-zarr-cfmatrix)

When present, the table retains source categories, colours, feature statistics
and embeddings. Read the producer's clustering and cell-annotation descriptors
with `json.loads(table.uns["atera"]["clusterings"])` or the corresponding
`cell_annotations` key. Set `include_cell_boundaries=True` when targeting
`cell_boundaries`, or `table_target=None` for an unlinked table.

`table_cell_ids` accepts exact packed cell IDs. `table_bbox=(xmin, ymin, xmax, ymax)`
selects cells whose source bounding boxes overlap the window with positive area.
The bounds use ROI micrometres. Choose one row selector and set `include_table=True`.
The reader reads selected CSR rows, preserves the matrix row order, and keeps
the original label ordinals. Masks, images, shapes and transcripts are independent
of table row selection. An empty window produces an empty unlinked table with
`table_target=None`. Linked tables require at least one represented cell.

## ROI layout

The reader uses the paths and format version in `experiment.spatial`. Keep the inner Zarr ZIPs intact. Only selected products need to be present. With `path_policy="relaxed"`, manifest paths may be symlinks to external files. OME-linked peers must resolve within the entry TIFF’s directory. The example tree shows the four-channel stain profile. The two-channel profile has just DAPI and 18S in `morphology_2d/`. [10x output guide](https://www.10xgenomics.com/support/software/atera-onboard-analysis/latest/analysis/output-understanding-outputs)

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
```

The released native datasets checked here use manifest format 1.2, cells 6.3, transcripts 6.0 and native matrix 0.1. The reader obtains major and minor numbers from the artifacts. The selected products determine which field, encoding and coordinate contracts it validates. The reader accepts a different reported version when the same contracts hold. It records the actual manifest version and the analysis software version when supplied. The public dataset labelled as a converted Xenium preview has an `experiment.xenium` layout. [10x version fields](https://www.10xgenomics.com/support/software/atera-onboard-analysis/latest/advanced/experiment-file)

## Images, masks and coordinates

The two level options select resolutions of **different images**. Each image takes its channel count, names and order from its own OME series. Use `None` to omit that image, `0` for its finest stored resolution, or a higher index for a coarser native level. For example, `atera(roi, morphology_3d_level=1)` returns the full-resolution 2D focus image and the second stored XY resolution of the volume. The number of available levels can differ between the images. Selecting an unavailable level raises an error. Images preserve uint16 intensities. Both masks preserve uint32 labels with zero background.

The focus image has DAPI and 18S, with two additional channels when
segmentation stains are used. The released stack examples have one DAPI
channel. The cell mask's positive labels identify rows in the cells store,
starting at one. One cell can own several nuclei.

`scale_factors=(2, 2)` asks SpatialData to generate two levels for each selected image or mask. The selected native resolution is `scale0`. Each factor reduces the spatial dimensions of the preceding resolution, including Z for volumes. An empty tuple returns single-scale rasters. Explicit factors require at least one selected raster and must fit every selected raster's spatial dimensions. On the CLI, repeat `--scale-factors` for each generated level.

`chunks` controls output chunking for every image and mask, including aligned
images. The source TIFF and Zarr reads follow their native layout.
[Raster options](../user/rasters.md)

The `global` frame uses ROI micrometres, with X to the right and Y down. The focus image uses the manifest and OME calibration. The reader accepts a coarser native level when the stored XY dimensions establish one common integer reduction at each step from full resolution, allowing floor-rounded odd edges. Length-one axes may stay length one. For masks, the reader inverts the physical-to-pixel gain from the cells store. The volume uses `morphology_3d_um` with calibrated XY and Z distances from its intrinsic leading edges.

```{important}
The export supplies Z spacing and orientation. Establishing an absolute offset
between the first DAPI plane centre and transcript Z requires an axial landmark.
[10x DAPI volume](https://www.10xgenomics.com/support/software/atera-onboard-analysis/latest/algorithms-overview/algo1_3d-image)
```

`include_cell_boundaries` and `include_nucleus_boundaries` return eager full-resolution polygons named `cell_boundaries` and `nucleus_boundaries`. They retain source XY vertices in micrometres. A SpatialData translation of half a mask pixel along X and Y registers those vertices to the mask. Centroids and transcripts already have physical positions. Each shape carries its segmentation method. Cell shapes use packed cell IDs as their index and carry `label_id`. Nucleus shapes use nucleus mask ordinals and carry the parent `cell_id`. A zero-vertex placeholder has no outline.

`invalid_geometries="keep"` preserves representable invalid polygons. `"raise"` identifies invalid instances. `"drop"` removes them from their shape set. A table targeting cell boundaries keeps the rows whose outlines are returned. This excludes cells with zero-vertex placeholders and cells whose polygons were dropped. A table targeting the mask keeps those rows, and dropping a nucleus never removes a cell. An entirely empty requested shape set raises an error. [10x segmentation arrays](https://www.10xgenomics.com/support/software/atera-onboard-analysis/latest/analysis/output-zarr-cell)

For a display overview, set `include_cell_boundaries=True` and
`cell_boundary_level` to select a native gridded detail level. Level zero is
the finest gridded representation. Its vertices are quantized by the source.
`cell_boundary_bbox` selects owners by overlap with their source boxes, in
the same XY units and order as `table_bbox`. Cell IDs and mask ordinals stay
stable across levels. Gridded nucleus records identify their owner but carry
no independent nucleus ordinal. `include_nucleus_boundaries=True` reads the
full-resolution nucleus set, which provides those ordinals.

### Post-run H&E and IF

Set `include_aligned_images=True` to read `*he_image.ome.tif` and
`*if_image.ome.tif` beside `experiment.spatial` as `he_image` and `if_image`.
Keep the matching `*imagealignment.csv` beside its TIFF. If the matrix is
absent, `<image stem>_keypoints.csv` (for example `sample_he_image_keypoints.csv`)
can supply the registration. H&E also accepts the vendor's shorter
`<sample>_keypoints.csv` name. With `he_alignment="auto"` (the default), H&E
uses the supplied matrix when present and fits a general affine when only
keypoints are available. When both H&E sidecars are present in `"auto"`, the
reader checks the matrix against the landmarks.
A median residual above 10 full-resolution morphology pixels warns with the
median and maximum distances in pixels and micrometres and the landmark count.
Unreadable or malformed paired keypoints also warn. These checks use only the CSVs.
The transformation maps to full-resolution DAPI pixels first, then to ROI
micrometres, independently of `morphology_level`. An image without a sidecar
has its own `he_image_pixels` or `if_image_pixels` coordinate system. TIFF
pixels stay lazy and channel names follow the TIFF's colour model or OME
metadata. [10x Explorer alignment](https://www.10xgenomics.com/support/software/tenx-explorer/latest/tutorials/image-alignment)

Set `he_alignment="similarity"` to use the 10x Explorer model with a single
scale, rotation or reflection, and translation. Set `he_alignment="affine"`
for a general fit that allows unequal scales and shear. Either choice fits
matching keypoints even when a matrix exists, and requires
`include_aligned_images=True`, an H&E TIFF, and usable keypoints.

```bash
python -m spatialdata_io atera -i ROI -o roi.zarr --include-aligned-images --he-alignment similarity
```

Use the standalone {func}`spatialdata_io.xenium_aligned_image` reader to fit
an Atera H&E image from an explicit set of landmarks. Supply the `pixel_size`
from `experiment.spatial` so the result uses the ROI's `global` coordinates.
The standalone default is a general affine. Select `keypoint_model="similarity"`
for the 10x Explorer model.

```python
import json
from pathlib import Path

from spatialdata_io import xenium_aligned_image

roi = Path("ROI")
pixel_size = json.loads((roi / "experiment.spatial").read_text())["pixel_size"]
sdata["he_image"] = xenium_aligned_image(
    roi / "sample_he_image.ome.tif",
    keypoints_file=roi / "sample_keypoints.csv",
    keypoint_model="similarity",
    pixel_size=pixel_size,
)
```

## Decoded transcripts

```python
points = atera(
    roi,
    include_cell_labels=False,
    morphology_level=None,
    include_transcripts=True,
    transcript_features=["A1BG"],
).points["transcripts"]
```

`transcripts` is a lazy Dask points element. Its stable integer index is the row ordinal in the archive's declared tile order. A feature selection projects source ranges in each tile and preserves those ordinals. XYZ are float32 in global micrometres. The annotations include `qv` (float32), `codeword` and `feature_index` (uint32), categorical `feature_name`, nullable int64 `cell_id`, and boolean `overlaps_nucleus`. Both 32-bit assignment words set to their maximum indicate an unassigned molecule. Raw points include low-quality, control and unassigned molecules. The table and point selectors are independent. `feature_index` addresses the transcript archive’s vocabulary. A projected count table can have a different column order or length. To compare counts across products, match the source feature identities and account for repeated display names. An empty selection result retains the typed columns and the in-memory feature vocabulary. Upstream Parquet readback of an entirely empty element can lose unused category names. [10x transcript arrays](https://www.10xgenomics.com/support/software/atera-onboard-analysis/latest/analysis/output-zarr-tx)

Keep selected source files accessible while computing lazy products. To materialize and detach a result, write it to a SpatialData Zarr store.

```bash
python -m spatialdata_io atera -i ROI -o preview.zarr
python -m spatialdata_io atera -i ROI -o counts.zarr --include-table --feature-ids ENSG00000121410
python -m spatialdata_io atera -i ROI -o window.zarr --include-table --table-bbox 0 0 100 100
python -m spatialdata_io atera -i ROI -o histology.zarr --include-aligned-images
python -m spatialdata_io atera -i ROI -o points.zarr --morphology-level none --no-include-cell-labels --include-transcripts
```
