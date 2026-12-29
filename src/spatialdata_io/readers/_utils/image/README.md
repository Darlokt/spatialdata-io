# Raster I/O boundary

This package is the nominal pixel-decoding boundary for `spatialdata-io` readers.
It turns one validated raster file or store into a lazy Dask array.

## Responsibilities

The package owns:

- metadata inspection without pixel decoding before graph construction;
- TIFF series, pyramid-level, axes, shape, dtype, and native-chunk discovery;
- complete typed OME metadata parsing and base spatial-grid validation;
- path-based, serializable Dask graphs;
- task-local file and store ownership;
- Zarr v2 and v3 reads aligned to logical chunks in local directories or ZIP stores;
- delayed PNG and JPEG decoding;
- explicit, lazy axis selection and normalization;
- validation of a caller's `data_axes` override and TIFF series and level
  indexes, and the rule that a file read without a series selection holds
  exactly one series;
- the colour model each source declares for its samples, the correspondence
  between a raster's channel axis and the file's samples axis and OME channel
  records, and the one rule that labels raster channels from them;
- the agreement check between two pixel-size declarations of one grid;
- the normalization of a 2D image to `c, y, x` from its declared axes or a
  caller's `data_axes`, with its channel names.

A vendor reader owns:

- layout and version discovery;
- choosing a file, TIFF series, and pyramid level;
- interpreting or overriding source axes;
- selecting channels, time points, and z planes;
- stacking files, and deciding which source axis becomes the channel axis;
- image-versus-label semantics;
- transformations, coordinate systems, and SpatialData model construction;
- requested/model rechunking after the native read layer.

## Validate a scaled preview

`preview.validate_preview_grid(shape, scale)` checks
that a preview's declared scale is positive and finite and its width and
height fit in full-resolution pixels. Pass the original image as
`reference=PreviewReference(shape, name)` or a previously validated preview
as `reference=PreviewReference(shape, name, scale)`. Both shapes are in
width, height order. Each preview contributes one pixel of rounding per
axis, converted to the current grid using the ratio of declared scales.
The reader chooses the reference and checks the final physical transform.

## Shared raster options

Readers that offer generated pyramids and output rechunking expose
`scale_factors` and `chunks` with one meaning, validated by
`make_raster_options()`. Resolve factors for each selected grid with
`RasterOptions.image_scale_factors()` or `RasterOptions.label_scale_factors()`
and pass the result to the SpatialData model. Compare the validated options
with `DEFAULT_RASTER` to detect nondefault planar settings.

Planar readers that also expose `data_axes` and an optional `tiff_series`
can call `make_image_options()` once before discovery. It validates those
selections first and returns the same planar options in `ImageOptions.raster`.
The reader checks which products and formats accept the selections. For
example, classic Visium uses the supplied suffix and Visium HD checks for
a TIFF signature before falling back to the suffix.

- `scale_factors`: integer downsampling factors of at least two, one per
  generated pyramid level, applied equally to images and labels.
  The default `"auto"` halves each spatial axis above 1.5 times its output chunk size
  until every axis fits. The rule uses the same spatial chunk sizes as the
  model.
  An empty sequence returns a single scale.
- `chunks`: one positive size for every axis or three `c, y, x` sizes; labels
  use the spatial sizes. Volume readers also accept four `c, z, y, x` sizes
  and default to eight Z planes per chunk when given a CYX tuple.
  Omitted chunks use `DEFAULT_CHUNKS = (1, 1024, 1024)` for planar rasters
  and `DEFAULT_VOLUME_CHUNKS = (1, 8, 256, 256)` for volumes.
  `DEFAULT_CHUNKS = (1, 1024, 1024)` gives one channel per chunk and square
  1024-pixel tiles.

Readers import the constants directly from `spatialdata_io._raster_defaults`
as signature defaults, so a default changes in one place.
`RasterOptions.image_chunks()` and `label_chunks()` return explicit
per-axis sizes for the SpatialData model: without them the multiscale image
builder rechunks to 256-pixel tiles and merges all channels. Square is only
the default; any regular chunk grid is valid Zarr.
The methods reject explicit factors that would shrink an element below one
pixel. `label_scale_factors()` keeps 64-bit labels single-scale in automatic
mode and rejects explicit factors for those labels, whose IDs SpatialData's
downsampling can round. Readers name the element in the message.

## Public workflow

Readers dispatching on file content can use `inspect_tiff_if_recognized()`.
It returns metadata for all four classic TIFF and BigTIFF signatures, returns
`None` for other formats, and reports malformed recognized TIFFs.

In an OME-TIFF, each logical image plane must map unambiguously to a file and
an IFD present in that file. Each IFD can belong to only one logical plane.
Inspection checks the declared Z/C/T starting coordinates and overlapping
ranges in both directions. Overlapping declarations of the same assignment are
accepted. These checks run on mapping intervals before any pixel tasks are
constructed. An explicit zero plane count raises because the TIFF decoder would
otherwise read planes the block does not declare. Inspection also compares
OME X, Y and Z dimensions to the level-zero storage axes. Singleton X and Y
stay present, and an omitted Z represents one plane. Packed samples do not
count as spatial dimensions. This check applies to the base grid even when
the reader selects a reduced level or reinterprets the axes. A fallback
series without a verified OME association cannot supply OME calibration.
Each linked file's plane geometry must also match the declared base XY grid.

TIFF inspection and reading are separate because readers may need metadata to
choose a series or level:

```python
from spatialdata.models import Image2DModel

from spatialdata_io.readers._utils.errors import SourceIdentity, reading
from spatialdata_io.readers._utils.image.cyx import normalize_cyx_image
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level

identity = SourceIdentity("example", "fullres_image")
with reading(identity, path):
    metadata = inspect_tiff(path)
    selection = select_level(metadata, None, 0)
    raster = read_tiff(selection, identity=identity)
    data, names = normalize_cyx_image(raster, data_axes)
image = Image2DModel.parse(
    data,
    dims=("c", "y", "x"),
    c_coords=names,
    rgb=False,
    chunks=options.image_chunks(),
    scale_factors=options.image_scale_factors(data, element="the image"),
)
```

For a grayscale channel or mask, use
`axes.normalize_yx_plane(raster)`. It returns a lazy YX array,
preserves spatial singletons and native chunks, and rejects nonspatial axes
longer than one. The reader checks the pixel dtype and registration.

`normalize_cyx_image(raster, data_axes)`
is the shared 2D image contract of CODEX, DBiT, Visium, Visium HD and the
Xenium aligned image. It reads the file's declared axes, or the caller's
`data_axes` validated by `validate_data_axes`; maps the samples axis `S` to
`C`; drops named singletons and adds a missing `C` (`normalize_raster_axes`);
attributes a failure by its origin (below); and returns the lazy `c, y, x`
array with the names from `channel_names`. The selection attached to a TIFF
series raster supplies its OME channel records when they describe the output
channel axis. Encoded sources and physical TIFF pages use their own declared
colour or positional names. Readers choose files, levels, pyramid
settings, transformations and element names. Readers with a different output
axis contract can compose the lower-level helpers, as the Generic reader does
for caller-declared 3D images.

`select_level(metadata, series, level, option=...)` returns a
selection that keeps the source, indices and exact level storage together.
Without a series index the file must have exactly one series. An ambiguous
selection raises `ReaderFormatError` with the number of series and the
reader's option name when supplied. An out-of-range index raises `IndexError`
with the invalid index. `read_tiff` accepts
this selection or a physical page returned by `select_page`.
Use `include_base_planes=True` during inspection for readers that need the
physical source, IFD index, Orientation and Compression of each contributing
plane in logical order. This includes linked OME members and skips reduced
levels. For a grid that requires top-left orientation, call
`selection.require_top_left()` on that base level. It accepts tag 274
absent or equal to 1. `include_pages=True` describes top-level IFDs in
entry-file order.

Readers validate caller indexes
before any I/O with `validate_tiff_index(value, parameter=..., optional=...)`:
`TypeError` naming the type found for a non-integer or boolean (and for `None`
unless the selection is optional), `ValueError` for a negative index.

PNG and JPEG have no selectable series or levels, so their entry points combine
header inspection with lazy graph construction. Ancillary PNG and JPEG payloads
are skipped without materialization; no total header-size ceiling is imposed:

```python
from spatialdata_io.readers._utils.image.jpeg import read_jpeg
from spatialdata_io.readers._utils.image.png import read_png

png = read_png(png_path, identity=identity)
jpeg = read_jpeg(jpeg_path, identity=identity)
```

Each raster exposes `data`, `path`, `axes` and `color`. TIFF returns a
`TiffRaster` with its exact selection, while PNG and JPEG return a
`LazyRaster`. Shape and dtype are available from the Dask array. Interleaved samples are the axis `s` for every format: TIFF `S`, and the
gray+alpha, RGB or RGBA components of PNG and JPEG. `color` is the colour model
the source declares for that axis (see below).

TIFF, PNG and JPEG entry points take an `ArtifactFile` already validated by the shared path
package and do not resolve or kind-check it again; the canonical path is
stored in delayed tasks. The reader identifies the source during TIFF
inspection. `read_png()` and `read_jpeg()` already annotate header failures.
When building the graph, supply the reader, artifact
role and any known version as immutable task identity. Each task can then
identify its source and selection on failure, even in another process.
Keep distinct logical products separate when Dask combines graphs.

Malformed encoded raster storage raises `RasterFormatError` from
`spatialdata_io.readers._utils.errors`. The error type is centralized with other
reader utility errors, while its raster-specific meaning and all decisions about
when to raise it remain owned by this package. Axis-option and array-contract
failures retain their precise `TypeError` or `ValueError` contracts.

`normalize_raster_axes` raises a plain `ValueError`. For axes declared
by the file, chain a `ReaderFormatError` from that exception. For axes
given by the caller's `data_axes`, keep the `ValueError`.
`normalize_cyx_image` handles both cases. `normalize_yx_plane` uses only
file-declared axes.

## TIFF and OME metadata

`TiffMetadata.series` describes the arrays that `tifffile` can read. Every
level records its actual `shape`, `dtype`, declared `axes`, `native_chunks` and
samples `color`. These are storage facts and may differ between pyramid levels.

`inspect_tiff(..., include_pages=True)` also records top-level image file
directories (IFDs) in physical order. Each `TiffPageMetadata` includes the same
raster description, its index, and standard tags for description, software,
resolution, position, orientation, photometric interpretation, and sample
counts and bounds. Descriptions and software tags are limited to 1 MiB each.
Resolutions and positions retain their source numerators and denominators.
`select_page(metadata, index)` selects the physical page. Pass
that selection to `read_tiff` to build its graph.
Readers interpret the tags and assign page roles.
`inspect_tiff(..., include_imagej_labels=True)` exposes ImageJ Labels in storage
order when present and accepts IJMetadata tags up to 16 MiB. Tifffile can read
tag values, including ImageJ overlays and look-up tables, during IFD parsing and
series discovery before these opt-in limits are applied.

For OME-TIFF, `TiffMetadata.ome` contains the complete parsed `ome_types` model.
It provides logical XYZCT dimensions, physical sizes and units (including Z),
channels, planes, timing, acquisition metadata, and structured annotations:

```python
metadata = inspect_tiff(path)
if metadata.ome is not None:
    pixels = metadata.ome.images[0].pixels
    logical_size = (
        pixels.size_x,
        pixels.size_y,
        pixels.size_z,
        pixels.size_c,
        pixels.size_t,
    )
    physical_size = (
        pixels.physical_size_x,
        pixels.physical_size_y,
        pixels.physical_size_z,
    )
```

Readers must treat the returned OME model as read-only. It is never embedded in
pixel tasks. The package does not copy selected OME fields into parallel custom
types, and readers must not reopen the TIFF to parse metadata already available
through this model.

Linked OME `UUID FileName` references are resolved relative to the inspected
TIFF and must remain within that file's directory. Absolute references, parent
traversal, and symlinks resolving outside that directory are rejected before
linked pixels are opened. A `TiffData` UUID equal to the document's own UUID
refers to the inspected file, whatever its recorded `FileName`, so renamed
single-file OME-TIFFs remain readable. The first external reference to a UUID
must identify its file. Later references may omit the name or resolve to the
same path. Conflicting names for one external UUID fail before the decoder can
reuse the wrong file. Inspection rejects missing image planes.
Lazy tasks recheck their requested planes when reopening the file so the loss
of a linked image raises an error during computation.

Baseline TIFF resolution tags are not automatically interpreted as microscopy
calibration. A supported non-OME format may use them only when its documented
contract establishes their scientific meaning.

## Laziness and resource ownership

`read_zarr(source, identity=...)` builds a Dask array in storage order from a
`ZarrArraySource`. The reader records a validated directory root or ZIP
artifact, exact array key, format version, shape, dtype and logical chunks
while the selected array's metadata is open. This leaves NGFF axes and level selection,
label semantics and transformations with the calling reader. Sharded arrays
use the inner chunk geometry from `array.chunks`.

Constructing the graph performs no store or pixel I/O. Each task reopens its
directory or ZIP store read-only, reads one logical chunk, and closes the
store. This also rereads the selected array metadata and, for ZIP, the
archive's central directory per task. For ZIP members stored without outer
compression or encryption, Zarr can seek to the shard index and the encoded
bytes of the selected inner chunk. An outer compressed ZIP member can amplify
seeks to byte ranges within that member. Data chunks may still use the
source's Zarr codecs.

Directory tasks check the keys they actually read. Strict path policy requires
metadata, chunks and shard members to resolve inside the canonical store.
Relaxed policy permits symlinks to external targets. Absent chunks and
absent directory prefixes retain Zarr fill semantics. A dangling symlink or
a present entry of the wrong kind raises with the affected key and source
context.

TIFF tiles are native chunks. Strips, and tiles as wide as the image, store
whole rows; consecutive ones are grouped into row bands of at most
`STRIP_BAND_BYTES` (16 MiB) decoded bytes. If a plane fits that budget
and the caller supplies no smaller row target, the reader aims for four
bands where storage boundaries allow. This keeps
small spatial reads local before output rechunking. An output chunk spanning
the plane can still require every band. Storage that requires a segment
decoder keeps each band aligned to segment boundaries, and a larger segment
stays whole. Final contiguous storage reads rows directly and can split a
strip. ISS and generic TIFF images also pass `row_target` to `read_tiff`.
Use `selection.storage.row_target(chunks, axes)` to map the interpreted
physical row axis to its canonical output chunk size. Bands respect both
limits down to one indivisible segment or one directly readable row.
If a single row exceeds the band limit, one row is the smallest task.

Dask stores one private path-backed source in a compact blockwise layer. Each
computed selection opens the TIFF, reads only the intersecting tiles or row
bands, and closes every resource before returning. Most layouts are read
through a short-lived tifffile Zarr store. Direct row reads use final
contiguous pixels (uncompressed, default fill order, no predictor or
subsampling) when the page stores its exact decoded byte count. This includes
single-strip planes and contiguous ImageJ stacks where a single IFD describes
several planes. The graph stores paths and immutable selection metadata.

Before falling back to tifffile, each task checks the selected uncompressed
strips in byte-aligned YX, YXS and SYX pages. The required byte count uses
the actual rows in the strip, including a shorter final strip. A short
declaration or a payload extending past the file raises `TiffFileError`
when the band is computed. A sparse strip with zero offset and zero length
retains the decoder's fill value. Compressed, packed and subsampled data
and tiles still depend on the decoder to detect incomplete payloads.

PNG and JPEG do not provide equivalent random tile access here. Their headers
are scanned eagerly using bounded individual reads while seeking over
ancillary payloads. Pixels are decoded in one delayed whole-frame task. Computing even a small selection therefore decodes the
whole frame.

Axis normalization performs only lazy singleton removal, singleton insertion,
and transposition. It never guesses an axis from dimension size. A
non-singleton axis omitted from the target is an error, so no plane is ever
selected implicitly, and a missing target axis requires explicit permission to
insert it. Axis labels are abstract
single-letter names at this boundary: the calling reader must interpret unknown
TIFF axes or replace them with an explicit, validated format-specific override.

`validate_data_axes(data_axes)` is that validation for a 2D reader's
`data_axes` option, before any I/O: `None`, or one string of ASCII letters in
any case naming every stored axis, for example `"CYX"` or `"YXS"`. `S`
(interleaved samples) and `C` both become the channel axis, so the letters must
be distinct once `S` counts as `C`, and `X` and `Y` are required. Another type
raises `TypeError` naming it; invalid letters raise `ValueError`. The result is
lowercase; the rank is checked against the file when it is read. Readers whose
override has another meaning (the generic image reader's permutations, ISS
where `S` is its own axis) keep their own rule.

## Adding another format

Add a format only for a demonstrated reader requirement. Do not add a generic
reader class, inheritance hierarchy, registry, backend selector, or loose
`read_raster()` dispatcher.

Use this process:

1. Define the format's factual storage contract and supported encodings.
2. Inspect enough bounded metadata to know exact output shape, dtype, and axes
   without decoding pixels.
3. Keep format-specific metadata private unless vendor readers need it to make
   an explicit scientific decision.
4. Return `LazyRaster`; do not construct SpatialData models in this package.
5. Put only paths and small immutable values in Dask tasks.
6. Use bounded selection tasks when the storage format supports them. Otherwise,
   document and test a delayed whole-frame task.
7. Validate external bytes and metadata once at inspection. Trust precisely
   typed private state afterward, while verifying decoded shape and dtype at the
   task boundary.
8. Add independent unit tests for metadata parsing and integration tests for
   real decoding, laziness, graph serialization, partial-read behavior where
   applicable, and resource cleanup on success and failure.

Share code across formats only when the resource and decoding contracts are
actually identical. PNG and JPEG, for example, share one whole-frame task but
keep independent header parsers. TIFF remains separate because its series,
pyramids, OME metadata, and native selection behavior are fundamentally richer.

## Prohibited patterns

Reader modules must not:

- call `tifffile.imread`, `tifffile.memmap`, `imageio.imread`, or another pixel
  decoder directly;
- place open resources in a Dask graph;
- call `compute()`, `load()`, or `np.asarray()` on raster data without a
  documented, tested size bound;
- infer semantic axes from the smallest dimension or use unqualified
  `squeeze()`;
- pass arbitrary decoder keyword mappings through public reader APIs;
- introduce alternate TIFF backends or compatibility paths.

## OME physical pixel sizes and channel identities

`ome_pixel_sizes_um(metadata, series=..., axes=...)` returns one
entry per requested axis. It converts each physical OME-XML length to finite
positive micrometres with a single rounding (9 nm gives exactly `0.009`).
The result is `None` when that size is absent. Every entry
is `None` without OME metadata. A malformed present value or unsupported unit
fails even when other sizes are absent, so partial declarations can still be
compared between linked artifacts.

The `units` module separates OME-XML symbols from the OME-Zarr 0.5 spatial
unit names. Pixels and reference frames have no physical conversion.
Pyxa converts both ZYX spacing and signed origin before registering a level.
MACSima further restricts OME sizes to µm and nm.

Readers decide whether an incomplete set
calibrates anything and continue to own axis association, selected
series/levels, dimensions, registration and transformations. The helper
assigns no frame and reads no pixels.

`require_matching_pixel_sizes(declared, reference, axes=...)` checks that
two declarations of one grid agree. For example, compare a segmentation's
OME sizes with its image's. On each axis, two present
sizes must agree within the relative tolerance `PIXEL_SIZE_RTOL = 1e-12`,
otherwise `ReaderFormatError` names the axis and both sizes. The caller
identifies the sources being compared. An absent size
never conflicts; the reader inherits it from the other declaration. The
tolerance absorbs last-bit differences between arithmetic paths (decimal OME
text, an extent/width ratio, a unit conversion), not a float32 round trip
(about `6e-8` relative). ISS, MCMICRO, seqFISH and Steinbock use it; which
declaration calibrates the grid stays theirs.

`ome_channel_names(metadata, series=..., count=..., samples=...)`
returns one OME identifier per raster channel. Each OME channel is identified by
its name when all names are nonempty and unique, otherwise by its OME ID, which
must then be unique. OME declares an interleaved RGB image as one `Channel`
with `SamplesPerPixel="3"`, which `tifffile` exposes as a samples axis `S`.
The reader states with `samples` whether the raster's channel axis is that
samples axis. If it is, every OME channel expands to one identifier per sample,
`<identifier>:sample:<index>` (an unnamed RGB channel gives
`Channel:0:0:sample:0` to `Channel:0:0:sample:2`); these keep the source
record and sample order without assuming a colour interpretation, and are
unique whenever the channel identifiers are. A channel or sample count that
differs from the raster raises instead of falling back to positions. It returns
`None` without OME metadata.

`channel_source(declared, source)` matches the file's lowercase storage axes
to the reader's interpretation of the same dimensions. Both `c` and `s` in
`source` identify the output channel.

| Output channel axis | Correspondence |
| --- | --- |
| Declared `c` | `ome_channels` |
| Declared `s` without `c` | `ome_samples` |
| Declared `s` beside `c` | `samples_beside_channels` |
| A reinterpreted axis other than `c` or `s` | `positional` |
| Added singleton with neither declared `c` nor `s` | `ome_channels` |
| Added singleton with declared `c` or `s` | `positional` |

`channel_names(raster, source, count=...)` uses that correspondence
and the selected raster's OME metadata and colour declaration. It checks OME
records for `ome_channels` and `ome_samples`. A reinterpreted axis gets
positional names without looking up OME records for another axis. Generic and
`normalize_cyx_image` both call this operation.

## Channel labels from declared colour

SpatialData labels colour channels `r, g, b(, a)`, and viewers composite images
with those labels. A raster gets them only from its file's own declaration of
the samples, exposed as `LazyRaster.color` and `TiffLevelMetadata.color`
(`"rgb"`, `"rgba"` or `None`):

| Source | `"rgb"` | `"rgba"` |
| --- | --- | --- |
| TIFF | `PhotometricInterpretation` RGB without `ExtraSamples`, or JPEG-compressed YCbCr with interleaved samples (decoded to RGB) | RGB with one `ExtraSamples` value of associated (1) or unassociated (2) alpha |
| PNG | colour type 2 (RGB) or 3 (palette) | colour type 6, or type 2 or 3 with `tRNS` |
| JPEG | three components (decoded to RGB) | never |

Everything else declares no colour: `MinIsBlack`/`MinIsWhite` samples, RGB with
an unspecified (0) or a second extra sample, uncompressed YCbCr, palette TIFF,
grayscale and grayscale+alpha PNG, and one-component JPEG.

`raster_channel_names(color, samples=..., ome=...)` applies the single
labelling rule; readers must not reimplement it, infer RGB from a channel
count or dtype, or pass `rgb=None` to SpatialData:

1. `samples` (the raster's channel axis is the source's `s` axis) and a declared
   `color`: `["r", "g", "b"]` or `["r", "g", "b", "a"]`;
2. otherwise `ome`, the result of `ome_channel_names` when `channel_source`
   reports `ome_channels` or `ome_samples`;
3. otherwise `None`, which gives positional coordinates `0..n-1`.

OME identifiers are computed and validated before the rule is applied, so
corrupt OME channel records fail even when a colour declaration supplies the
names. CODEX, CosMx, DBiT, the generic image reader, ISS, Stereo-seq, Visium,
Visium HD and the Xenium aligned image use the rule; pass `rgb=False` with the
returned names to `Image2DModel.parse`.
