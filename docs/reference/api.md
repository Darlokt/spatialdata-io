# Python API reference

Choose a [reader by file layout](../readers/index.md) or look up a function
below. Pass the input as `path` and supply additional options by keyword.

## Technology readers

```{py:module} spatialdata_io
```

Import these functions from `spatialdata_io`. Each returns a SpatialData
object. For example, select the expression table and cell mask from the
[tutorial experiment](../getting-started/first-conversion.md#get-the-experiment).

```python
from spatialdata_io import xenium

sdata = xenium("mouse-ileum", elements=("table", "cell_labels"))
print(sdata)
```

Most readers take a directory. CODEX and PhenoCycler also accept an
individual scan and resolve relative file options from its parent directory.
See [dataset paths](../user-guide/spatialdata/paths.md), [raster options](../user-guide/spatialdata/rasters.md) and
[table conventions](../user-guide/spatialdata/tables.md) for shared behavior.

```{eval-rst}
.. currentmodule:: spatialdata_io

.. autosummary::
    :toctree: api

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

## Single-file readers

These operations return one image or shapes element. Use
{func}`spatialdata_io.generic_to_zarr` to create a store or append one element.

```{eval-rst}
.. autosummary::
    :toctree: api

    generic
    image
    geojson
```

## Experimental readers

The ISS reader selects an intensity image, a cell mask or both from a 2D
field. An optional H5AD table links to the mask. The Stellaromics Pyxa reader imports
RNA counts and registered 3D spatial data. Select a native mosaic grid to
include lazy 3D cell labels. Import these functions from `spatialdata_io.experimental`.

```{eval-rst}
.. autosummary::
    :toctree: api

    experimental.iss
    experimental.pyxa
```

## Conversion functions

Use [the AnnData converters](../user-guide/spatialdata/legacy_anndata.md) to import legacy library
images or export a table with stored positions or recalculated centroids.
Standalone `obsm["spatial"]` holds pixel or physical XY for one frame.
Specify `coordinate_system_units` when importing undeclared XY without images.
Embedded previews stay in the table. Separate images stay in SpatialData. Use [Generic](../readers/generic.md) to save an individual image
or polygon file to Zarr.

```{eval-rst}
.. currentmodule:: spatialdata_io

.. autosummary::
    :toctree: api

    converters.legacy_anndata.from_legacy_anndata
    converters.legacy_anndata.to_legacy_anndata
    generic_to_zarr
```

## Experimental writers

Export [Atera transcripts for Proseg](../writers/atera/proseg.md)
directly from an ROI or [write a native count matrix](../writers/atera/cell-feature-matrix.md)
from an Atera table.

```{eval-rst}
.. autosummary::
    :toctree: api

    write_atera_cell_feature_matrix
    write_atera_proseg
```

## Xenium images and selections

Use these functions to add a registered image or interpret a region exported
from Xenium Explorer. See the [Xenium guide](../readers/xenium.md) for examples.

```{eval-rst}
.. currentmodule:: spatialdata_io

.. autosummary::
    :toctree: api

    xenium_aligned_image
    xenium_explorer_selection
```

## Format errors

If a read fails, compare the reported path with the layout expected by the
reader. See [troubleshooting](../user-guide/troubleshooting.md) for missing inputs,
incompatible selections and errors that surface during a write.

```{eval-rst}
.. currentmodule:: spatialdata_io.readers._utils.errors

.. py:exception:: ReaderFormatError

   A :exc:`ValueError` raised when a dataset violates a reader's format
   requirements. The message explains the failed requirement. The diagnostic
   identifies the reader, artifact and, when known, path and format version.

.. py:exception:: RasterFormatError

   A :exc:`ValueError` raised for malformed or unsupported image metadata
   or encoded pixels. For a multi-file TIFF, check that all referenced
   images are present together. A pixel decoding error can first appear
   when computing a selection or writing the store.
```

Handle failures by exception type. For filesystem errors, use attributes
such as `errno` and `filename`. Messages and exception notes are for people
and their wording can change. Python tracebacks include notes that
`str(error)` omits. Use `logger.exception(...)` inside an exception
handler to log the full diagnostic.
