# Command-line reference

Run the CLI with the Python environment where you installed spatialdata-io.
List the available commands or inspect a reader's options with:

```bash
python -m spatialdata_io --help
python -m spatialdata_io xenium --help
```

Dataset commands take an input directory and write a SpatialData Zarr store.
The `atera` command opens the 2D focus image and cell labels by default. Use `--elements table --elements cell_labels` for linked sparse counts or `--elements morphology_3d` for the 3D stack at its finest XY resolution. [Atera reader guide](readers/atera.md)

For `merscope`, repeat `--elements` to replace the default products. Pair
`--elements cell_boundary_slices` with `--boundary-z-layers` for source
outlines. Use `--mosaic-z-layers` independently with `--elements mosaics`.
[MERSCOPE reader guide](readers/merscope.md#selecting-elements)

[CODEX](readers/codex.md#cli-examples) and [PhenoCycler](readers/phenocycler.md#cli-examples) also accept an
individual scan. Repeat `--elements` to request the full selection. Use
`--label-files REGION FILE` with `--elements cell_labels` for CODEX or
`--elements instance_labels` for PhenoCycler. CODEX table selections
must also include the chosen target, which defaults to `cell_circles`.

The `pyxa` command writes a label volume with `--elements cell_labels`.
Refine its native mosaic grid with `--label-level` (default 0). The highest
label ID wins where outlines overlap at a voxel centre.

Readers with `--scale-factors` size their pyramids by chunks by default.
Pass `--scale-factors none` for one scale or repeat the option with integer
factors to specify each coarser level.
[Pyxa reader guide](readers/pyxa.md) · [Pyramid options](user/rasters.md)
The [`generic` command](readers/generic.md#coordinate-systems-and-stores) takes
one file and requires `--coordinate-system`. Creation requires an absent path.
Use `--append` to add an unused key to an existing store. For the expected input layout and interpretation of the output, see the
[reader guides](readers/index.md). For datasets stored with git-annex or DVC,
see [dataset paths and symlinks](user/paths.md).

For [classic Visium](readers/visium.md#selecting-elements), repeat `--elements`
to specify the complete selection. This command writes the linked `table`
and `spot_circles` together with `hires_image`.

```bash
python -m spatialdata_io visium -i outs -o slide.zarr --dataset-id slide \
    --elements spots --elements hires_image
```

For [Visium HD](readers/visium_hd.md#selecting-elements), repeat `--bin-sizes`
to select stored resolutions. This command writes only the 8 and 16 µm label
grids and their linked count tables.

```bash
python -m spatialdata_io visium-hd --input "outs" --output "bins.zarr" \
    --elements bins --bin-sizes 8 --bin-sizes 16
```

For [Stereo-seq](readers/stereoseq.md#selecting-elements), the default reads original
cells and their centroids. Select stored square bins explicitly. Sizes are in
DNA nanoball grid units.

```bash
python -m spatialdata_io stereoseq -i task -o bins.zarr --elements bins --bin-sizes 50
```

## Output encoding

Commands that can write images or labels accept `--raster-compressor CODEC LEVEL`.
Choose `lz4` or `zstd` and an integer from `0` to `9`. The setting applies to
every image and label at every pyramid level. Omit it to use the SpatialData
writer default.

Commands that can write shapes accept `--shapes-geometry-encoding wkb` or
`--shapes-geometry-encoding geoarrow`. SpatialData defaults to WKB for
compatibility with GeoParquet readers. GeoArrow can promote polygons to
multipolygons within a mixed geometry column. Choose this option when your
downstream tools support GeoArrow.

```bash
python -m spatialdata_io xenium -i xenium_run -o xenium.zarr --raster-compressor zstd 3
python -m spatialdata_io xenium -i xenium_run -o cells.zarr --elements table --elements cell_labels
python -m spatialdata_io curio -i curio_run -o curio.zarr --analysis --shapes-geometry-encoding geoarrow
```

With `generic`, the compression flag applies to images and the geometry flag
applies to GeoJSON. When appending, the option applies to the new element.

```{eval-rst}
.. click:: spatialdata_io.__main__:cli
    :prog: python -m spatialdata_io
    :nested: full
```
