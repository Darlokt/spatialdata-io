# Reader guides

Choose the guide for the format that produced your data. Each guide opens
with **Input** and **Output** sections. **Input** lists the files to pass and
shows a Python example. **Output** lists element keys, the options that select
them, and the fields and linkage of any returned AnnData tables.

For shared conventions, see [reader tables](../user/tables.md) and
[coordinate systems](../user/coordinates.md). See the [Python API](../api.md)
for signatures and the [command-line reference](../cli.md) for options.

## Main readers

Use the instrument or pipeline that produced your files to choose a reader.

| Technology or pipeline | Input to look for | Tested versions or export layouts |
| --- | --- | --- |
| [Atera](atera.md) | Native 10x Atera ROI counts, morphology, segmentation and transcripts | Atera output format 1.2 |
| [CODEX](codex.md) | Processor cell tables, marker TIFFs, Uploader montages, CIM QPTIFF and supplied masks | Regional and montage layouts. Calibration JSON tested with 1.5.0.38 and 1.7.0.6 |
| [CosMx](cosmx.md) | Cell metadata plus the selected matrix, event or raster files | 2021 SMI and AtoMx flat-file layouts |
| [Curio Seeker](curio.md) | Primary H5AD with optional analysis reports | Unversioned Primary Analysis Pipeline export |
| [DBiT-seq](dbit.md) | Prepared H5AD and axis map, or tissue image | Single acquisition, unversioned |
| [MACSima](macsima.md) | Registered MACS iQ View channel TIFFs and metadata tables | OME annotations with `MICS cycle type` or `ScanType`, tested on 0.15.3 and 1.1.1 exports |
| [MCMICRO](mcmicro.md) | Labsyspharm and nf-core/mcmicro results | Registered images, Backsub, TMA cores and linked MCQuant measurements |
| [MERSCOPE](merscope.md) | Vizgen region directory, optionally with a VPT analysis | Instrument output and VPT Cellpose, Cellpose2 and Watershed layouts |
| [PhenoCycler](phenocycler.md) | Whole-slide QPTIFF or component TIFF | Fusion 1.0.5 and 2.3.1, CODEX Instrument Manager, Vectra Polaris 1.1, PhenoImager HT 2.2 and inForm 2.2.1 |
| [seqFISH](seqfish.md) | Select per-ROI tables, rasters, molecules and cell shapes | Flat Spatial Genomics export with pixel-index boundaries |
| [Steinbock](steinbock.md) | OME images, masks or an H5AD table with its segmentation | Unversioned Steinbock project |
| [Stereo-seq](stereoseq.md) | SAW or flat exports with selected GEF, H5AD or image products | SAW 7.0/7.1 numbered and 8.0/8.1/8.2 outs layouts, compact numbered and flat exports |
| [Visium](visium.md) | Classic Space Ranger counts and spot positions | Space Ranger 1.x headerless and 2.0+ headered positions |
| [Visium HD](visium_hd.md) | Space Ranger HD binned or segmented outputs | Space Ranger 3.0, 3.1, 4.0 and 4.1 |
| [Xenium](xenium.md) | XOA or Xenium Ranger output with `experiment.xenium` | XOA 1.0–4.x and Xenium Ranger outputs in the corresponding bundle families |

```{toctree}
:hidden:
:maxdepth: 1

atera
codex
cosmx
curio
dbit
macsima
mcmicro
merscope
phenocycler
seqfish
steinbock
stereoseq
visium
visium_hd
xenium
```

## Individual image and shape files

Use the [generic reader](generic.md) for a single TIFF, BTF, PNG, JPEG or polygonal
GeoJSON file. Supply a coordinate frame for every read. The converter and CLI
create a store by default and require explicit append for existing stores.

```{toctree}
:hidden:
:maxdepth: 1

generic
```

## Experimental readers

[In situ sequencing (ISS)](iss.md) reads either or both registered
rasters and can link expression to the cell mask. [Stellaromics Pyxa](pyxa.md) selects cells, transcripts,
shapes, registered images and 3D labels from one region. Both readers are in
`spatialdata_io.experimental`.

```{toctree}
:hidden:
:maxdepth: 1

iss
pyxa
```
