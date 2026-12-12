# spatialdata-io

```{image} _static/img/spatialdata_horizontal.svg
:alt: SpatialData
:class: dark-light
```

Open an instrument export in Python or convert it to a SpatialData Zarr
store from the command line. A dataset can include images, segmentation
masks, transcripts, shapes and expression tables. The reader records how
they fit together so you can match a cell to its mask or locate a spot on
a tissue image.

## Start with your data

| What do you have? | Where to start |
| --- | --- |
| An experiment or pipeline output | [Find your reader](readers/index.md) and check which directory and files it needs. |
| A single image or polygon file | [Read a TIFF, PNG, JPEG or GeoJSON](readers/generic.md) and choose a coordinate system. |
| An existing AnnData object | [Import a spatial AnnData](user/legacy_anndata.md#import-an-older-spatial-anndata) with its locations and library images. |
| A SpatialData Zarr store | Open it with [`read_zarr`](user/first-conversion.md#write-and-reopen-the-experiment) and inspect its [tables](user/tables.md) and [coordinates](user/coordinates.md). |

## Try a conversion

[Install spatialdata-io](user/installation.md), then choose a walkthrough.

- [Convert a small Xenium experiment](user/first-conversion.md). Match expression rows to segmented cells and check the counts after saving.
- [Convert a two-channel image](user/first-image.md). Create the TIFF locally and verify a row of pixels. No dataset download is needed.
- [Convert from the command line](cli.md). Select a table and its mask, write a store and check the result in Python.

If a read or write fails, [troubleshoot the conversion](user/troubleshooting.md).
For analysis and visualization after conversion, see the
[SpatialData documentation](https://spatialdata.scverse.org/en/stable/).

## About the project

If you use SpatialData in your work, please cite {cite:t}`marconatoSpatialDataOpenUniversal2024`.
spatialdata-io is part of [scverse](https://scverse.org/about/roles)
{cite:p}`Virshup_2023` and is fiscally sponsored by
[NumFOCUS](https://numfocus.org/project/scverse). To contribute a format,
see the [reader submission guide](contributing_io.md).

```{toctree}
:caption: Getting started
:hidden:
:maxdepth: 1

user/installation
user/first-conversion
user/first-image
```

```{toctree}
:caption: Read and convert
:hidden:
:maxdepth: 2

readers/index
cli
user/paths
user/rasters
user/legacy_anndata
```

```{toctree}
:caption: Understand the result
:hidden:
:maxdepth: 1

user/tables
user/coordinates
user/troubleshooting
```

```{toctree}
:caption: Reference
:hidden:
:maxdepth: 1

api
changelog
references
```

```{toctree}
:caption: Contributing
:hidden:
:maxdepth: 2

development/index
```
