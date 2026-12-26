# Python API reference

[Find a reader by input file](../readers/index.md) or go directly to
[technology readers](#technology-readers), [single files](#single-file-readers),
[experimental readers](#experimental-readers), [converters](#conversion-functions),
[Atera writers](#experimental-writers), [Xenium helpers](#xenium-images-and-selections)
or [format errors](#format-errors).

## Technology readers

```{py:module} spatialdata_io
```

Import these functions from `spatialdata_io`. Each returns a SpatialData
object. Pass the input as `path` and other arguments by keyword.
For example, select the expression table and cell mask from the
[tutorial experiment](../getting-started/first-conversion.md#get-the-experiment).

```python
from spatialdata_io import xenium

sdata = xenium("mouse-ileum", elements=("table", "cell_labels"))
print(sdata)
```

Most readers take a directory. CODEX and Akoya QPTIFF also accept an
individual scan and resolve relative file options from its parent directory.
See [dataset paths](../user-guide/spatialdata/paths.md), [raster options](../user-guide/spatialdata/rasters.md) and
[table conventions](../user-guide/spatialdata/tables.md) for shared behavior.

```{eval-rst}
.. currentmodule:: spatialdata_io

.. autosummary::
    :toctree: api

    akoya_qptiff
    atera
    codex
    cosmx
    curio
    dbit
    macsima
    mcmicro
    merscope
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

Import [ISS](../readers/iss.md) and [Pyxa](../readers/pyxa.md) from
`spatialdata_io.experimental`.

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
Embedded previews stay in the table. Separate images stay in SpatialData.
Use [Generic](../readers/generic.md) to save an individual image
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

Export [Atera transcripts for Proseg](../writers/atera.md#prepare-transcripts-for-proseg)
directly from an ROI or [write a native count matrix](../writers/atera.md#save-a-cell-feature-matrix)
from an Atera table.

```{eval-rst}
.. autosummary::
    :toctree: api

    write_atera_cell_feature_matrix
    write_atera_proseg
```

## Xenium images and selections

Use these functions to add a registered image or interpret a region exported
from Xenium Explorer. See [Xenium image alignment and selections](../readers/xenium_alignment.md) for examples.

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

The two format errors are independent subclasses of `ValueError`. Catch
them together to handle either kind of malformed input. Catching every
`ValueError` also catches invalid options and can hide programming mistakes.
Filesystem failures such as `FileNotFoundError` retain their native fields.
Use `error.filename` and `error.errno` when deciding how to recover.

### Log a failed read

Source details can appear in exception notes. Python includes them in a
traceback and omits them from `str(error)`. Use `logging.exception()` in a
handler to keep the notes and any underlying parser failure. This example
reads a small window of the [tutorial mask](../getting-started/first-conversion.md#get-the-experiment)
inside the handler's scope because decoding can fail during computation.

```python
import logging

from spatialdata_io import xenium
from spatialdata_io.readers._utils.errors import (
    RasterFormatError,
    ReaderFormatError,
)

try:
    sample = xenium("mouse-ileum", elements=("cell_labels",), scale_factors=())
    mask = sample.labels["cell_labels"]
    window = mask.isel(y=slice(0, 64), x=slice(0, 64)).compute()
except (ReaderFormatError, RasterFormatError, OSError):
    logging.exception("Could not read the Xenium cell mask")
    raise
```

The bare `raise` lets the calling workflow handle the original exception.
Treat the message, notes and their order as human-readable diagnostics.
For automated decisions, use the exception type and documented attributes.
