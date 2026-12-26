# Proseg transcripts {bdg}`Experimental`

Use {func}`~spatialdata_io.write_atera_proseg` to prepare an Atera region of
interest (ROI) for segmentation. The writer reads the original ROI directly
so it can recover storage tile names and native transcript IDs when present.
These fields can be missing from converted SpatialData points.

## Export from the ROI

Keep `experiment.spatial` and the transcript ZIP it names together. You can
skip the count matrix, images and segmentation archives. Choose a new
Parquet file in an existing directory on a filesystem that supports hard links.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import write_atera_proseg

write_atera_proseg("ROI", "transcripts.parquet")
```
:::
:::{tab-item} Command line
:sync: cli

```bash
python -m spatialdata_io write-atera-proseg -i ROI -o transcripts.parquet
```
:::
::::

Check the exported row count and fields before running segmentation.
This reads only the Parquet metadata.

```python
import pyarrow.parquet as pq

metadata = pq.read_metadata("transcripts.parquet")
print(metadata.num_rows, metadata.schema.names)
```

Expect one row per molecule, including controls and low-quality detections.

## Run Proseg

With [Proseg](https://github.com/dcjones/proseg/tree/v3.2.0#xenium) installed
separately, use its Xenium input preset.

```bash
proseg --xenium transcripts.parquet --output-spatialdata refined.zarr
```

## What the Parquet file contains

The file keeps source order. Proseg applies its own filters. The file preserves
XYZ in µm, quality scores, feature names and the nucleus overlap flag.
This flag tells Proseg which assigned molecules lie inside a nucleus.
Unassigned cells use `UNASSIGNED`. Other cell IDs are exact decimal strings.
`fov_name` identifies a storage tile. If any populated tile lacks native
transcript IDs, `transcript_id` is the zero-based row number across all tiles.
Keep the original coordinates for registration because Proseg normalizes Z.
