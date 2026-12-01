# 10x Genomics Atera

Pass the extracted directory of **one ROI** to `spatialdata_io.atera`. The default opens the 2D focus image and the cell mask. Both keep their native chunks and load pixels on demand. Set `include_table=True` to materialize cell-by-feature expression. Whole-transcriptome matrices can require several gigabytes even in sparse form.

```python
from spatialdata_io import atera

preview = atera(roi)
expression = atera(roi, include_table=True)
one_gene = atera(roi, include_table=True, feature_ids=["ENSG00000121410"])
```

## Input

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

| Selection | Returned element | What it contains |
| --- | --- | --- |
| `morphology_level=0` | `morphology` | CYX focus image. The documented protocols include DAPI and 18S, with two additional channels when segmentation stains are used. |
| `morphology_3d_level=None` | `morphology_3d` when enabled | CZYX stack. The released examples have one DAPI channel. Every stored Z plane is kept at the selected native level. |
| `include_cell_labels=True` | `cell_labels` | YX cell mask. A positive label identifies a cells-store row, starting at one. |
| `include_nucleus_labels=True` | `nucleus_labels` | YX nucleus mask. Each nucleus has its own ordinal. One cell can own several nuclei. |

The two level options select resolutions of **different images**. Each image takes its channel count, names and order from its own OME series. Use `None` to omit that image, `0` for its finest stored resolution, or a higher index for a coarser native level. For example, `atera(roi, morphology_3d_level=1)` returns the full-resolution 2D focus image and the second stored XY resolution of the volume. The number of available levels can differ between the images. Selecting an unavailable level raises an error. Images preserve uint16 intensities. Both masks preserve uint32 labels with zero background.

`scale_factors=(2, 2)` asks SpatialData to generate two levels for each selected image or mask. The selected native raster is `scale0` and keeps its native chunks. Each factor reduces the spatial dimensions of the preceding resolution, including Z for volumes. The default empty tuple returns single-scale rasters. Nonempty factors require at least one selected raster and must fit every selected raster's spatial dimensions. On the CLI, repeat `--scale-factors` for each generated level.

The `global` frame uses ROI micrometres, with X to the right and Y down. The focus image uses the manifest and OME calibration. The reader accepts a coarser native level when the stored XY dimensions establish one common integer reduction at each step from full resolution, allowing floor-rounded odd edges. Length-one axes may stay length one. For masks, the reader inverts the physical-to-pixel gain from the cells store. The volume uses `morphology_3d_um` with calibrated XY and Z distances from its intrinsic leading edges. The export supplies Z spacing and orientation. Establishing an absolute offset between the first DAPI plane centre and transcript Z requires an axial landmark. [10x DAPI volume](https://www.10xgenomics.com/support/software/atera-onboard-analysis/latest/algorithms-overview/algo1_3d-image)

`include_cell_boundaries` and `include_nucleus_boundaries` return eager full-resolution polygons named `cell_boundaries` and `nucleus_boundaries`. They retain source XY vertices in micrometres. A SpatialData translation of half a mask pixel along X and Y registers those vertices to the mask. Centroids and transcripts already have physical positions. Each shape carries its segmentation method. Cell shapes use packed cell IDs as their index and carry `label_id`. Nucleus shapes use nucleus mask ordinals and carry the parent `cell_id`. A zero-vertex placeholder has no outline.

`invalid_geometries="keep"` preserves representable invalid polygons. `"raise"` identifies invalid instances. `"drop"` removes them from their shape set. A table targeting cell boundaries loses rows for dropped cell polygons. A table targeting the mask keeps its rows, and dropping a nucleus never removes a cell. An absent source cell outline prevents boundary linkage. An entirely empty requested shape set raises an error. [10x segmentation arrays](https://www.10xgenomics.com/support/software/atera-onboard-analysis/latest/analysis/output-zarr-cell)

## Counts, annotations and linkage

`table` holds an owned AnnData with eager canonical SciPy CSR-array counts in native cells-by-features orientation. Rows keep barcode order and exact signed 64-bit packed cell IDs. Columns keep stable feature IDs and source order, including when display names repeat. The default retains Gene Expression. Set `feature_types="all"` for every type, supply a sequence of exact type names, or supply `feature_ids`. Explicit feature IDs can read selected spans from the optional CSC archive. A CSR-only ROI supports the same selection. The authoritative CSR supplies the row and feature annotations in either case. [10x matrix format](https://www.10xgenomics.com/support/software/atera-onboard-analysis/latest/analysis/output-zarr-cfmatrix)

When present, the table retains source categories and colors, feature statistics and embeddings. `obsm["spatial"]` contains float64 XY cell centroids in global micrometres when the source provides the centroid columns. `table_target="cell_labels"` links each row to its positive `label_id` using the independent cell-ID sequence. Set `table_target="cell_boundaries"` and enable cell boundaries to link through packed `cell_id`. Set `table_target=None` for an unlinked table. Unknown, duplicate or empty feature selections raise an error.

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
python -m spatialdata_io atera -i ROI -o points.zarr --morphology-level none --no-include-cell-labels --include-transcripts
```
