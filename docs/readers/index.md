# Reader guides

Start with the files you have. Each guide shows the input directory, a
minimal Python read, the names of the returned elements and a matching
command-line conversion.

## Which reader should I use?

| If you have… | Choose… |
| --- | --- |
| Space Ranger `outs/` with spot positions under `spatial/` | [Visium](visium.md) for a classic slide. For HD data with `binned_outputs/`, use [Visium HD](visium_hd.md), even if you only need segmented cells. |
| A 10x experiment manifest | [Atera](atera.md) for a native ROI with `experiment.spatial`. Use [Xenium](xenium.md) for a supported bundle with `experiment.xenium`. |
| Akoya cell measurements or a scan | [CODEX](codex.md) for Processor tables, marker planes or a CODEX Instrument Manager scan with cell measurements. Use [PhenoCycler](phenocycler.md) for a standalone QPTIFF or inForm component image. |
| One image or a polygon file | [Generic](generic.md) to read an individual element. If the file belongs to a supported experiment, its dataset reader can also recover relationships from companion files. |
| A spatial AnnData from a previous analysis | [Import a legacy AnnData](../user/legacy_anndata.md#import-an-older-spatial-anndata) using its stored coordinates and library images. |

## Main readers

| Technology or pipeline | Input to look for | Tested versions or export layouts |
| --- | --- | --- |
| [Atera](atera.md) | Native 10x Atera ROI counts, morphology, segmentation and transcripts | Atera output format 1.2 |
| [CODEX](codex.md) | Processor cell tables, marker TIFFs, Uploader montages, CIM QPTIFF and supplied masks | Regional and montage layouts. Calibration JSON tested with 1.5.0.38 and 1.7.0.6 |
| [CosMx](cosmx.md) | Cell metadata plus the selected matrix, event or raster files | 2021 SMI and AtoMx flat files. Check [registration limits](cosmx.md#coordinates-and-transformations) before selecting images. |
| [Curio Seeker](curio.md) | Primary H5AD with optional analysis reports | Unversioned Primary Analysis Pipeline export |
| [DBiT-seq](dbit.md) | Prepared H5AD and axis map, or tissue image | Single acquisition, unversioned |
| [MACSima](macsima.md) | Registered MACS iQ View OME-TIFFs, one per measurement | OME annotations with `MICS cycle type` or `ScanType`, tested on 0.15.3 and 1.1.1 exports |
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
GeoJSON file. Supply a coordinate frame for every read. In Python, `generic()`
returns one image or shapes element. Use `generic_to_zarr()` or the
`generic` command to create a store or explicitly append a new element.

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


## Select and inspect outputs

Dataset readers return a SpatialData object. A default read can include
optional files when present. For readers with `elements`, an explicit list
replaces the defaults and requires every requested product. Check the
guide for pairs that belong together, such as a table and its segmentation.
A single choice can create several elements.

Use `elements="all"` in Python or `--elements all` once on the command line
to read every available product within the selected dataset and sources.
This can read a partial dataset even if some defaults are absent. It can
also include extra products such as derived geometry. Missing dependencies,
ambiguous matches and malformed inputs still fail. A table keeps its chosen
target. Feature filters and opt-in analyses retain their own settings.

Discovery can increase memory use and change the output keys when files
are added. Specify exact names when a workflow requires a fixed set.
Curio and Generic have fixed outputs and do not accept this option.

Use `print(sdata)` to see the keys and coordinate systems in your result.
Check [which spatial objects the table describes](../user/tables.md) and
[which units the coordinates use](../user/coordinates.md) before analysis.
The [Python API](../api.md) lists arguments and the [CLI reference](../cli.md)
shows how to run a conversion from a shell.
