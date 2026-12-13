# Working with SpatialData

A dataset reader returns a SpatialData object. It groups related data into
named **elements**. For example, a Xenium expression table can refer to
cells in a segmentation mask by their integer labels. The name
`cell_labels` identifies the mask, and a label value identifies a cell
within it.

```{toctree}
:hidden:
:maxdepth: 1

selection
paths
large-datasets
Image chunks and pyramids <rasters>
Tables and spatial links <tables>
Coordinates and calibration <coordinates>
AnnData import and export <legacy_anndata>
saving
```

## What's in a dataset?

Use `print(sdata)` after a read to see the available elements and coordinate
systems. The contents depend on the input files and your selection.

| Collection | Example | What to check |
| --- | --- | --- |
| `sdata.images` | A multichannel tissue scan | Channel order and [native resolution](rasters.md#select-the-base-array) |
| `sdata.labels` | A cell segmentation | Which integer value identifies each object |
| `sdata.points` | Transcript locations | The coordinate frame and feature names |
| `sdata.shapes` | Cell outlines or spot circles | Geometry and object identifiers |
| `sdata.tables` | Cell-by-gene counts | Which objects the rows describe and what the values measure |

A table link identifies an object. A coordinate transformation tells you
where it is. See [table links](tables.md) and [coordinate systems](coordinates.md)
for worked examples using the same cell.

## Common tasks

- [Choose elements](selection.md) and [resolve file paths](paths.md) before reading.
- [Plan a large conversion](large-datasets.md) and [choose image chunks and pyramids](rasters.md).
- [Save and reopen a Zarr store](saving.md) to work independently of the original export.
- [Use AnnData tools](legacy_anndata.md) on a table or import an older spatial library.

To start from raw export files, [convert your own dataset](../../getting-started/conversion.md).
