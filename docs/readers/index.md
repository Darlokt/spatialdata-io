# Find a reader

Search for a vendor, technology or distinctive filename from your export.
If several readers match, compare the files around it. The [examples below](#similar-exports)
show how to tell similar layouts apart. Check the tested versions or layouts,
then open the guide and follow **Quick conversion**.

## Which reader should I use?

:::{div} reader-catalog

```{raw} html
<div class="reader-filter" hidden>
  <label for="reader-query">Filter by technology, vendor or filename fragment</label>
  <input id="reader-query" type="search" placeholder="Try MERFISH, 10x or binned_outputs">
  <output for="reader-query" aria-live="polite"></output>
</div>
```

| Reader | Look for | Tested versions or layouts |
| --- | --- | --- |
| [Akoya QPTIFF](akoya_qptiff.md) | Standalone `.qptiff`, `.er.qptiff` or inForm QPI component TIFF (PerkinElmer, Akoya, Quanterix) | PhenoCycler-Fusion 1.0.5 and 2.3.1, CODEX Instrument Manager (CIM), Vectra Polaris 1.1, PhenoImager HT 2.2 and inForm 2.2.1 |
| [Atera](atera.md) | 10x Genomics ROI with `experiment.spatial`, often beside `cells.zarr.zip` and `transcripts.zarr.zip` | Atera output format 1.2 |
| [CODEX](codex.md) | Akoya Processor CSV or FCS cell tables, marker TIFFs, CIM or explicit Fusion `.qptiff` references or Nolan Uploader montages | Regional exports, `reg001_montage.tif` and `channelNames.txt`. Calibration JSON 1.5.0.38 and 1.7.0.6 |
| [CosMx](cosmx.md) | NanoString or Bruker `_metadata_file.csv` and `_exprMat_file.csv` | 2021 SMI and AtoMx flat files. Check [registration limits](cosmx.md#coordinates-and-transformations) for images. |
| [Curio Seeker](curio.md) | Curio or Takara Bio `_anndata.h5ad` with optional analysis reports | Unversioned Primary Analysis Pipeline export |
| [DBiT-seq](dbit.md) | Prepared H5AD and `barcode_list.txt`, or tissue image | Single acquisition, unversioned |
| [Generic](generic.md) | One image such as `slide.ome.tif` or a GeoJSON polygon file | TIFF and OME-TIFF (`.tif`, `.tiff`, `.btf`), PNG (`.png`), JPEG (`.jpg`, `.jpeg`) or `.geojson` |
| [{abbr}`ISS (In situ sequencing)` {bdg}`Experimental`](iss.md) | In situ sequencing, `raw.ome.tif`, `label.ome.tif` or `iss.h5ad` with a mask | Cartana example, one registered 2D field |
| [MACSima](macsima.md) | Miltenyi Biotec MACS iQ View, one registered OME-TIFF per measurement such as `CD3.ome.tif` | OME annotations with `MICS cycle type` or `ScanType`, tested on 0.15.3 and 1.1.1 |
| [MCMICRO](mcmicro.md) | Labsyspharm `qc/params.yml` or nf-core/mcmicro `pipeline_info/params_*.json` | Registered images, Backsub, TMA cores and linked MCQuant measurements |
| [MERSCOPE](merscope.md) | Vizgen MERFISH region with `cell_by_gene.csv`, `cell_metadata.csv`, `cell_boundaries.parquet`, `detected_transcripts.csv` and mosaic images | Instrument output and VPT Cellpose, Cellpose2 and Watershed |
| [Pyxa {bdg}`Experimental`](pyxa.md) | Stellaromics versioned pairs such as `cell_by_gene_v1.csv` and `cell_metadata_v1.csv` | Flat or instrument export of one region |
| [seqFISH](seqfish.md) | Spatial Genomics GenePS `_CellxGene.csv` and `_CellCoordinates.csv` | Flat export with pixel-index boundaries |
| [Steinbock](steinbock.md) | `ome/`, `masks/` or `cells.h5ad` with its segmentation | Unversioned Steinbock project |
| [Stereo-seq](stereoseq.md) | STOmics SAW with `.cellbin.gef`, `.tissue.gef`, analysis H5ADs or images | SAW 7.0/7.1 numbered and 8.0/8.1/8.2 outs layouts, compact numbered and flat exports |
| [Visium](visium.md) | 10x Genomics Space Ranger with `filtered_feature_bc_matrix.h5` and CSV positions in `spatial/` | Space Ranger 1.x `tissue_positions_list.csv` or 2.0+ `tissue_positions.csv`. Optional `tissue_hires_image.png`. |
| [Visium HD](visium_hd.md) (`visium-hd`) | 10x Genomics `binned_outputs/` with `tissue_positions.parquet` and `filtered_feature_bc_matrix.h5`. Optional `segmented_outputs/` or CytAssist images. | Space Ranger 3.0, 3.1, 4.0 and 4.1. Optional `tissue_hires_image.png` inside a bin directory. |
| [Xenium](xenium.md) | 10x Genomics `experiment.xenium` beside `cells.parquet`, `cells.zarr.zip`, `cell_boundaries.parquet`, `cell_feature_matrix.h5` or `morphology_focus/`. Look for `transcripts.parquet`, `transcripts.csv.gz` or `transcripts.zarr.zip` | [XOA 1.0–4.x](xenium.md#bundle-families), including 3.0 and 4.0, and corresponding Xenium Ranger layouts |

:::

## Similar exports

- **Space Ranger.** A preview can belong to either layout.
  Use [Visium HD](visium_hd.md) for a run with
  `binned_outputs/`, even if you only need segmented cells. Use
  [Visium](visium.md) for classic spot positions in a CSV file.
- **10x manifests.** For an Atera preview converted to `experiment.xenium`,
  use [Xenium](xenium.md). Use [Atera](atera.md) for the native ROI.
- **Akoya.** Use [Akoya QPTIFF](akoya_qptiff.md) for a standalone scan
  (including CIM), paired encodings or a tagged inForm component TIFF.
  Choose [CODEX](codex.md) for Processor measurements, regional marker
  planes, Nolan montages or [CIM and Fusion references](codex.md#qptiff-references).

## Individual image and shape files

Use [Generic](generic.md) to read one image or polygon file in a coordinate
frame you specify. When a file belongs to a supported experiment, its dataset
reader can recover relationships from companion files. For an older spatial
AnnData, [import its stored coordinates and library images](../user-guide/spatialdata/legacy_anndata.md#import-an-older-spatial-anndata).

## Experimental readers

Import [ISS](iss.md) and [Stellaromics Pyxa](pyxa.md) from
`spatialdata_io.experimental`. Their CLI commands are `iss` and `pyxa`.
Check the documented export layout before using either reader.

If you cannot find a supported layout, [propose or write a reader](../development/add-reader.md).

## Select and inspect outputs

Follow [Convert your own dataset](../getting-started/conversion.md) for the full workflow.
[Choose the elements to keep](../user-guide/spatialdata/selection.md) before converting.
See the [Python API](../reference/api.md) or [CLI reference](../reference/cli.md) for arguments.
After writing, [reopen the store](../user-guide/spatialdata/saving.md) to check the element
keys and table links.
