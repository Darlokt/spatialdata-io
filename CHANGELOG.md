# Changelog

The format follows [Keep a Changelog][], and the project follows [Semantic Versioning][].

## Unreleased

### Added

- [Experimental Atera writers](docs/writers/atera.md) support converting
  transcripts to Parquet for Proseg and writing a cell-feature matrix archive
  from an Atera table in Python or on the command line.

- Readers with selectable outputs accept `elements="all"` and
  `--elements all` to [discover available products](docs/readers/index.md#select-and-inspect-outputs).
  Existing defaults and explicit lists keep their behavior.

- OME-TIFF calibration supports all physical OME-XML length units, including
  centimetres. Format-specific requirements still apply. Pyxa converts
  [OME-Zarr 0.5 spatial units](docs/readers/pyxa.md) for both voxel spacing
  and origin.

- Xenium and Atera match [Explorer registration files](docs/readers/xenium_alignment.md#use-a-stain-in-the-bundle)
  by image stem, including IF keypoints. Both recognize H&E landmark tables
  published as `*_he_imagealignment.csv` and matching `*_he_alignment.csv`
  matrices from 10x preview exports. Competing matrices fail in automatic mode.

- Atera and Xenium support explicit H&E keypoint fits via `he_alignment` in
  Python and `--he-alignment` in the CLI. Automatic alignment uses a supplied
  matrix first. With only keypoints, both readers and the standalone
  `xenium_aligned_image` now fit a 10x Explorer-style similarity. Request
  `he_alignment="affine"` or standalone `keypoint_model="affine"` for unequal scales and shear. [Aligned image guide](docs/readers/xenium_alignment.md#use-a-stain-in-the-bundle)

- MERSCOPE returns source outlines with `elements=("cell_boundary_slices",)`
  and `boundary_z_layers`. The table links only to all-plane footprints.
  [MERSCOPE reader guide](docs/readers/merscope.md#cell-boundaries)

- Read a native 10x Atera ROI with lazy morphology, post-run H&E and IF, masks and transcripts,
  full-resolution and gridded cell outlines, and sparse counts selected by feature, cell ID or
  bounding box. Atera and experimental Pyxa
  accept `scale_factors` to generate image and label pyramids from the selected
  native grids. [Atera reader guide](docs/readers/atera.md) · [Raster options](docs/user-guide/spatialdata/rasters.md)

- The experimental Stellaromics Pyxa reader and CLI now use `elements` to
  select centroid-linked `cells` (default), `transcripts`, `cell_boundaries`,
  `cell_footprints`, `mosaic_image` and `cell_labels` independently. Select
  `analysis` for Studio annotations and `mosaic_source` to override the store.
  Native levels refine selected rasters. Plane shapes retain source row
  numbers and repeated cell IDs. [Pyxa reader guide](docs/readers/pyxa.md)

- Akoya QPTIFF reads processed PhenoCycler scans and inForm component images
  with per-channel metadata and physical coordinates when calibrated. CODEX
  also reads native Processor marker sets and selected regions.
  [Akoya QPTIFF](docs/readers/akoya_qptiff.md), [CODEX](docs/readers/codex.md)

- Generic GeoJSON imports can use top-level Feature IDs as shape indexes.
  [Generic GeoJSON](docs/readers/generic.md#geojson), [#249](https://github.com/scverse/spatialdata-io/issues/249)
- The reader guides show how to locate Xenium cells in H&E pixels and query
  Visium HD expression using QuPath polygons.
  [Xenium H&E coordinates](docs/readers/xenium_alignment.md#locate-a-cell-in-the-h-e-image), [Visium HD region queries](docs/readers/visium_hd.md#query-bins-with-a-qupath-annotation)
- Generic image readers support 2D and 3D grayscale and multichannel data, BigTIFF (`.btf`),
  explicit TIFF series and stored pyramid levels, and calibration from complete OME spatial
  sizes. [Generic images and GeoJSON](docs/readers/generic.md)
- Xenium can import secondary analysis on request. Run metadata, panel identities
  and selected protein feature annotations are available for supported bundles.
  Gene features retain base and current panel coverage separately. Explorer
  selections can be read from annotated CSV or registered image-space GeoJSON.
  The [Xenium guide](docs/readers/xenium_alignment.md#query-cell-expression-in-a-named-explorer-roi)
  shows how to select expression rows for cells fully contained in a named ROI. [#385](https://github.com/scverse/spatialdata-io/issues/385)
  When an H&E alignment matrix is missing, matching exported keypoints can supply the
  transformation. XOA 3.0 Prime layouts have also been verified with public bundles.
  [Xenium](docs/readers/xenium.md), [#180](https://github.com/scverse/spatialdata-io/issues/180)
- Stereo-seq reads selected native GEF counts without an analysis H5AD. The guide
  shows the supported SAW directory layouts and how to read flat exports.
  [Stereo-seq](docs/readers/stereoseq.md), [#161](https://github.com/scverse/spatialdata-io/issues/161), [#322](https://github.com/scverse/spatialdata-io/issues/322), [#355](https://github.com/scverse/spatialdata-io/issues/355)
- Visium HD selects raw or filtered cell counts independently of bin counts, can
  return bins without segmentation elements, and lets callers select the derived
  nucleus table independently of bin counts. Probe-based assays can also
  return the native 2 µm probe matrix with probe IDs and filtering flags.
  [Visium HD](docs/readers/visium_hd.md), [#359](https://github.com/scverse/spatialdata-io/issues/359), [#390](https://github.com/scverse/spatialdata-io/issues/390)
- Readers that accept polygon geometry expose `invalid_geometries`. The default
  `"keep"` preserves source geometry. Use `"raise"` to reject invalid topology or
  `"drop"` to remove it according to the format guide.
- Dataset readers add the detected format version to the reader and package
  provenance in `attrs` when the source identifies it.
- Try a [first conversion](docs/getting-started/first-conversion.md) with a
  public Xenium experiment or [create an image offline](docs/getting-started/first-image.md).
  The [contributing guide](docs/development/contributing.md) includes a
  [walkthrough](docs/development/reader-workflow.md) of a Xenium selection
  from discovery to a reopened store. [#340](https://github.com/scverse/spatialdata-io/issues/340)
- Contributors and CI can fetch optional test datasets by name or reader group
  using the same checksum-verified manifest. Unit and integration tests run
  offline when optional data are excluded. Contributors can register a public dataset,
  download it and run its integration test locally. [Test datasets](docs/development/datasets.md)

### Changed

- [Xenium Explorer transcripts](docs/readers/xenium.md#explorer-archives)
  accept compatible 4.x and 5.x archives with 16-bit or 32-bit codewords.
  Xenium archives and [Atera inputs](docs/readers/atera.md#supported-layouts)
  with unfamiliar major versions warn and remain readable when compatible.
  Both readers record the versions of the selected archives and matrices
  separately from the experiment version.

- Visium, Visium HD and Xenium check declared 10x HDF5 matrix versions
  against the legacy single-genome (1) or modern matrix (2) layout.
  Both layouts remain readable without a version or with an unfamiliar
  positive version. The latter triggers a warning.

- [MERSCOPE](docs/readers/merscope.md) accepts VPT plugins such as InstanSeg
  when their micron-space boundaries identify cells. [MCMICRO](docs/readers/mcmicro.md)
  recognizes the nuclei-only default in S3segmenter 1.5.0–1.5.7.
  [CODEX](docs/readers/codex.md) warns about unfamiliar FCS versions and
  requires compatible event offsets. [Stereo-seq](docs/readers/stereoseq.md)
  warns for GEF versions above 4 and reads compatible files.

- Read [import metadata](docs/user-guide/spatialdata/saving.md#inspect-import-metadata)
  from `sdata.attrs["spatialdata_io"]`. Dataset readers and new Generic
  conversions now store `reader`, `package_version` and the optional
  `format_version` together. This replaces the three flat provenance keys.
  Appending to an existing store preserves its attributes.

- [Visium](docs/readers/visium.md#import-metadata) replaces `attrs["visium"]`
  with `dataset` under `attrs["spatialdata_io"]`. When the resolved `dataset_id`
  differs, `library_id` preserves the original HDF5 name. Rooted paths and
  URLs no longer supply a library ID.
  Read the producer release from `source.spaceranger_version`
  and the former `count_matrix_format_version` from `source.count_matrix.format_version`.

- [Stereo-seq](docs/readers/stereoseq.md#import-metadata) moves the chip serial
  from `attrs["stereoseq"]` to `attrs["spatialdata_io"]["dataset"]["dataset_id"]`.
  Calibrated raster-only imports identify the contributing GEF populations
  and their common pitch in `dataset.source.calibration_gefs`. A single GEF
  cannot represent multiple calibration populations through file aliases.

- [CosMx](docs/readers/cosmx.md#import-metadata) replaces `attrs["cosmx"]`
  with records under `attrs["spatialdata_io"]`. The export prefix moves to
  `dataset.source.file_prefix`, caller calibration to `dataset.pixel_size_um`
  and `transcript_targets` to `elements.transcripts.source.targets`.

- [DBiT](docs/readers/dbit.md#import-metadata) replaces `attrs["dbit"]` with
  `dataset.dataset_id` and element records in `attrs["spatialdata_io"]`.
  Read grid geometry and alignment from `elements.spot_squares` and the
  native image dimensions, frame and TIFF selection from `elements.tissue_image`.

- [seqFISH](docs/readers/seqfish.md#import-metadata) moves `attrs["seqfish"]["rois"]`
  to `attrs["spatialdata_io"]["dataset"]["source"]["rois"]`. ROI names that
  resolve to the same discriminator now fail even when their products differ.

- [Pyxa](docs/readers/pyxa.md#import-metadata) moves `assumed_micrometre_axes`
  from `attrs["pyxa"]` to `attrs["spatialdata_io"]["dataset"]`. The field
  appears only when a selected grid needs a unit assumption.

- [Curio](docs/readers/curio.md#import-metadata) moves the sample ID from
  `attrs["curio"]["sample_id"]` to `attrs["spatialdata_io"]["dataset"]["sample_id"]`.
  Analysis reports stay in the bead table.

- [MERSCOPE](docs/readers/merscope.md#import-metadata) replaces
  `attrs["merscope"]` with records under `attrs["spatialdata_io"]`.
  Region and slide identifiers move to `dataset`, analysis and segmentation
  to `dataset.source`, and event origin to `elements.transcripts.source`.

- [Steinbock](docs/readers/steinbock.md#import-metadata) replaces
  `attrs["steinbock"]` with `attrs["spatialdata_io"]`. Images and masks now
  reference a shared acquisition by original TIFF basename. Calibration
  sources are `images_csv`, `h5ad` and `image_ome`. Segmentation pairing and
  the selected source names move to `elements["table"]`.

- [Atera](docs/readers/atera.md#import-metadata) and
  [Xenium](docs/readers/xenium.md#import-metadata) replace the `atera`,
  `atera_analysis_sw_version` and `xenium` root attributes with records under
  `sdata.attrs["spatialdata_io"]`. Use `dataset["source"]` for declarations,
  `dataset["pixel_calibration"]` for recovered pitch and its `calibration_source`,
  and `elements[image_key]["registration"]` for each former `image_registration`
  entry. Registration now uses `transform_source`, `frame` and singular units.
  Xenium stores protein scaling and Explorer archive details on their respective
  table and transcript records.

- [Visium HD](docs/readers/visium_hd.md#import-metadata) moves the former
  `visium_hd` attributes and per-image diagnostics into `sdata.attrs["spatialdata_io"]`.
  Use `dataset` for library identity and bin choices, `dataset["source"]`
  for calibration and versions including `spaceranger_version_labels`, and
  `dataset["registration"]` for the microscope `transform_source`, frame,
  units and fit errors. CytAssist interpolation
  now survives a Zarr round trip in `elements["cytassist_image"]["interpolation"]`.

- **CODEX (breaking).** Standalone CIM scans now use `akoya_qptiff()`
  or `akoya-qptiff`. CODEX requires a Processor association and accepts
  explicitly selected Fusion references alongside cells. Pair a scan with
  a table using `fullres_image_file` and `cell_table_file`. Registration
  remains explicit. The table calibration option is now `table_pixel_size_um`
  in Python and `--table-pixel-size-um` in the CLI, replacing `pixel_size_um`
  and `--pixel-size-um`. Registered scans no longer warn about missing native
  spacing. Independent scans in multi-region imports use `<region>_image_um`
  or `<region>_image_pixels` to keep their frames distinct from cell tables.
  Cell positions, OME grid extents and inverse scales must be finite.
  [Calibration and registration](docs/readers/codex.md#calibration-and-registration) ·
  [QPTIFF references](docs/readers/codex.md#qptiff-references)

- **CODEX (breaking).** The [import record](docs/readers/codex.md#import-metadata)
  in `sdata.attrs["spatialdata_io"]` replaces `sdata.attrs["akoya"]`.
  Look up images, masks and populations by emitted key in `elements`.
  Image channels follow C order and raster grids live in `acquisitions`.
  Montage labels retain surrounding spaces. Invalid Processor and montage
  labels and malformed FCS identifiers fail.

- CODEX checks regional folders when pairing scans with tables through
  direct inputs and overrides. Montage filenames must agree with numbered
  folders. Export names beginning with `processed_` or `segm-` no longer
  interfere with run discovery.

- CODEX and Akoya QPTIFF reject singular registrations and transformations
  that overflow at the edges of an image or mask.

- **Akoya QPTIFF (breaking).** The scan reader is now `akoya_qptiff()`
  and the command is `akoya-qptiff`. These replace `phenocycler()` and
  `phenocycler`. Use `sdata.attrs["spatialdata_io"]["elements"][key]`
  and its `acquisition_id` to find the scan, grid and measured channels.
  [Import metadata](docs/readers/akoya_qptiff.md#import-metadata)

- Akoya QPTIFF and [CODEX](docs/readers/codex.md) keep XML versions with
  their sources and omit the dataset-level `format_version`. Source cycle
  and channel IDs are decimal strings to preserve large values in JSON.
  Both readers recognize hyphenated `-channels.csv` panels alongside
  the dot and underscore forms.

- Update bookmarks to the [reader guides](docs/readers/index.md),
  [Python API](docs/reference/api.md) and [CLI reference](docs/reference/cli.md).
  Previous URLs no longer redirect.

- [Reader errors](docs/reference/api.md#format-errors) now use Python
  exception notes for source details. Log the traceback to include the
  artifact, path and known version. `str(error)` omits notes. Catch
  `ReaderFormatError` or `RasterFormatError` by type and use native
  filesystem fields such as `filename` and `errno`. The old context
  object and the `found` and `expected` attributes have been removed.

- [Curio Seeker](docs/readers/curio.md) reads the primary H5AD alone by
  default. Use `analysis=True` or `--analysis` for all four matching reports.
  The linked shapes and instance column change from `cells` and `instance_id`
  to `spot_circles` and `bead_id`. Ordered `uns["curio_metrics"]` and
  `uns["curio_cluster_features"]` DataFrames replace per-category dictionaries
  and `Top_cluster_defining_features`. Metrics use named columns. Empty
  feature axes, conflicting storage names and integer XY outside the
  continuous exact float64 integer range now raise errors.

- Atera now uses `elements` in Python and repeatable `--elements` on the CLI.
  The default requires `morphology_focus` and `cell_labels`. Select H&E and IF
  independently and include the target of a linked `table`. Use
  `morphology_focus_level` and `transcript_feature_names` for focus resolution
  and molecule selection. [Atera selection](docs/readers/atera.md#selecting-elements)

- [Akoya QPTIFF](docs/readers/akoya_qptiff.md#selecting-elements) selects
  `fullres_image`, `companion_image` and `instance_labels` through `elements`.
  Use exact scan stems for `regions`, `label_files` and `labels_to_image`.
  Product keys and regional metadata now distinguish acquisitions from their
  bit-depth encodings. The CLI accepts repeated region/file and affine tuples.

- CODEX and MACSima recognize their acquisition metadata by its fields.
  Visium and Visium HD record the producing Space Ranger software separately
  from the encodings of their selected files. Akoya QPTIFF reads the Fusion
  acquisition generation from the scan when checking bit-depth companions.
  [Reader version policy](docs/development/readers.md#bind-format-differences-at-discovery)

- Require SpatialData 0.8 or newer for linked expression tables. AnnData 0.13.5
  or newer avoids deprecation warnings when reading string data with pandas 3.1.

- Tiled TIFF reads can decode a single native tile directly through tifffile.
  This reduces per-tile overhead for crops and whole-image reads while keeping
  pixel access lazy. [Raster I/O](docs/development/implementation/rasters.md)
- **Visium HD calibration.** Visium HD uses the manufactured 2 µm grid to place
  bins, segmented cells and registered images in slide micrometres. It reports
  the maximum and RMS registration error for the microscope image’s affine
  transform. Calibration is faster on position files stored in grid order.
  Shuffled rows remain supported, and duplicate sites are checked across the
  entire grid. [Visium HD coordinates](docs/readers/visium_hd.md#coordinates-and-transformations)
- **Raster options.** Use `chunks` and `scale_factors` to control lazy rasters. The
  default generates a pyramid as needed, with one channel per chunk and 1024 × 1024
  spatial tiles for 2D images. Generic 3D images default to eight Z planes and
  256 × 256 spatial tiles per chunk. Pass `data_axes` as a string such as
  `"CYX"` where supported. TIFF reads follow native tiles or strips. PNG and JPEG decode
  an entire frame when computed. [Raster options](docs/user-guide/spatialdata/rasters.md)
- **Standardized spatial calibration.** Readers with verified calibration express
  registered elements in micrometres, typically in `global`. Independent samples,
  cores and ROIs retain their own frames. For example, Xenium morphology pixels
  map into the same physical frame as cell centroids and transcripts. Classic
  Visium adds micrometre coordinates when the original OME-TIFF declares
  equal X and Y pixel sizes. [Calibration](docs/user-guide/spatialdata/tables.md#check-coordinate-units-and-frames),
  [#441](https://github.com/scverse/spatialdata-io/issues/441)
- **AnnData positions and counts.** Reader-produced `obsm["spatial"]` holds
  float64 `(x, y)` coordinates in micrometres. Where available, native positions
  are identified separately, for example in `obsm["spatial_pixels"]` or
  `obsm["spatial_grid"]`. For tables with declared positions,
  `uns["spatialdata_io_positions"]` records their axes, units, frame and meaning.
  Check position keys, linkage columns and identifier dtypes when combining new
  results with existing stores. Expression uses SciPy CSR arrays. [Tables](docs/user-guide/spatialdata/tables.md)
- **CSV inputs.** Readers parse numeric fields using declared types and validate the full record width,
  including ignored columns. Integer fields such as the Visium spot grid reject decimal
  and exponent spellings. Undeclared annotations in CODEX CSVs and Curio cluster labels,
  metric values and defining features preserve literal text according to their schemas.
  [Tabular sources](docs/development/implementation/tables.md#tabular-sources-and-execution),
  [Curio Seeker](docs/readers/curio.md)
- **Dataset paths.** Discovered artifacts and relative overrides must resolve within the
  dataset root by default. Use `path_policy="relaxed"` or `--path-policy relaxed` for
  supported layouts with externally linked files, such as git-annex or DVC datasets.
  [Dataset paths and symlinks](docs/user-guide/spatialdata/paths.md)
- **Generic.** Pass all options after `path` by keyword, including the required
  `coordinate_system` and the converter's `output`. Use integer or tuple chunks.
  Default store keys are `image` and `shapes`. Appending requires `append=True`
  or `--append` and a validated SpatialData 0.2 store on Zarr 3. An existing
  element name raises `FileExistsError` on append. GeoJSON Features
  require object or null properties and reject explicit raster factors.
  OME inspection rejects inconsistent physical plane layouts, conflicting member
  UUIDs and malformed or duplicate channel IDs before exposing pixels.
  [Generic images and GeoJSON](docs/readers/generic.md)
- **Classic Visium.** Select `spots` for `table` linked to `spot_circles`.
  Select `fullres_image`, `hires_image` and `lowres_image` independently
  with `elements` or repeated `--elements`. The dataset ID names pixel frames
  and library metadata. Positions and scale factors come from `spatial/`.
  Use `counts_source` and `fullres_image_file` to select other inputs.
  Duplicate array sites and off-tissue barcodes in known filtered matrices
  raise errors. [Visium](docs/readers/visium.md)
- **[DBiT](docs/readers/dbit.md).** Even `dbit(path)` now uses X=B and Y=A
  (previously X=A and Y=B). Rows stay in H5AD order and `spatial_grid`
  stores centres. Join previous results by full observation ID and check
  off-diagonal landmarks before enabling `image_alignment="grid_extent"`.
  Images have separate pixel frames by default. Select `spots` for `table`
  linked to `spot_squares` by `spot_id`, or select `tissue_image` independently.
  Use `tissue_image_file` and `spot_inset`. Removed `image_file`, `include_border`,
  `border_scale` and `invalid_geometries` from Python and the CLI.
- **CODEX (breaking).** Select `table`, `cell_circles`, `cell_labels` and
  `fullres_image` with `elements`. These names also form the output keys,
  with stable prefixes for regional data. Replace `read_tables`, `image_file`
  and `labels` with explicit selections, `fullres_image_file` and regional
  `label_files`. Select the table target explicitly when linking a mask.
  CLI affines take six coefficients in row order. [CODEX guide](docs/readers/codex.md)
- **ISS (breaking).** Select `fullres_image`, `cell_labels` and `table` with
  `elements` or repeated `--elements`. The defaults use the Cartana example
  filenames. Override them with `fullres_image_file`, `cell_labels_file` and
  `table_file`. Removed `dataset_id` and prefixed keys. Use `label_id_column`
  to select a source field. The table links to `cell_labels` by `label_id`.
  A selected mask can calibrate the shared grid. Mirrored rasters and
  unverified mask encodings fail. [ISS guide](docs/readers/iss.md)
- **Steinbock.** Select `fullres_image`, `cell_labels` and `table` with `elements`.
  A table includes its target masks. Supply `mask_directory` and `table_file`
  together for custom linked reads. Raster keys now use the product name with
  a stem suffix for multiple acquisitions. The reader keeps `obs["Image"]`,
  validates panel identities and acquisition declarations, and accepts tables
  without centroids. [Steinbock](docs/readers/steinbock.md)
- **seqFISH (breaking).** Replace the inclusion flags and `shape_geometry`
  with `elements` or repeated `--elements`. Every product can be read alone.
  Keys now use `<element>_<ROI>` and multiple acquisitions use separate
  `roi_<ROI>` frames. Select the `table_target` explicitly when linking
  shapes, or use `None` for an unlinked table. The reader checks count
  headers, transcript owners, scalar polygon properties and TIFF orientation.
  [seqFISH guide](docs/readers/seqfish.md)
- **MERSCOPE.** Replace inclusion flags with `elements` or repeated `--elements`.
  Select VPT with `vpt_directory`. Choose image planes with `mosaic_z_layers`
  and channels with `stains`. Use `slide_id` and `region_id` for metadata.
  Keys are now `table`, `cell_boundaries`, `cell_boundaries_z<N>`, `transcripts`
  and `mosaic_z<N>` across samples. [MERSCOPE guide](docs/readers/merscope.md)
- **CosMx.** Replace `include_*` options with `elements` or repeated `--elements`.
  Remove `dataset_id`. The metadata prefix selects the acquisition.
  Keys are `table`, `transcripts`, `fov_<n>_composite_image`
  and `fov_<n>_cell_labels`. A standalone table skips registration and has no
  `region` column. Positive transcript assignments must match metadata.
  Native raster rows are preserved. The transform carries the reflection and
  optional `pixel_size_um` calibration. [CosMx guide](docs/readers/cosmx.md)
- **MCMICRO.** Read one labsyspharm or nf-core sample with `dataset_id`.
  Use `elements` or repeated `--elements` for independent outputs, including
  Backsub results. The registered image is now `registered_image`. Instance
  labels use method and product keys, and `table` includes measured targets.
  Sample-only segmentation directories are no longer supported.
  [Import metadata](docs/readers/mcmicro.md#import-metadata) moves from
  `attrs["mcmicro"]` to `attrs["spatialdata_io"]`. Dataset and workflow
  details live in `dataset`. Image channels and mask records share `elements`,
  replacing `regions`. Grid roles replace scalar `source` and `parent` values,
  and core IDs use decimal strings. Marker names reject absolute paths and URLs.
  Corrected images reject extra planes and nf-core panels reject reversed
  channel or cycle order even when the original panel is omitted.
- **MACSima.** The default returns `fullres_image`. Select `nuclei_image`
  alone or alongside it with `elements`. Use `layout` and `regions` for
  independent regions and `cycles` for measurements. Each image now has
  ordered `channels` under `sdata.attrs["spatialdata_io"]["elements"]`.
  Both standalone channel tables and their selectors have been removed.
  Every read requires calibrated images and validates channel annotations
  for emitted planes. Metadata-only conversion is no longer available.
  [MACSima guide](docs/readers/macsima.md)
- **Stereo-seq.** A plain read requires original cells and returns `cell_table`
  linked to `cell_centroids`. Choose products with `elements` or repeated
  `--elements`. Bins require stored sizes and analyses require explicit paths.
  Use `dataset_id` for the chip serial. Output keys identify the population
  and target, and expression masks are independent of stain masks.
  [Stereo-seq](docs/readers/stereoseq.md)
- **Visium HD.** Choose products with `elements` or repeated `--elements`.
  Bin tables link to lazy labels by default. Choose `bin_geometry="squares"`
  for polygons. Select count populations with `bin_counts` and `cell_counts`.
  Supply the microscope original with `fullres_image_file` to get `fullres_image`.
  [Visium HD product selection](docs/readers/visium_hd.md#selecting-elements)
- **Xenium.** Select exact output names with `elements` or repeated `--elements`.
  Circles and polygons are independent selections. Use `analysis=True` or
  `--analysis` for secondary analysis. The reader now checks polygon owners and
  nucleus counts before filtering and resolves XOA 1.x nucleus labels by cell.
  Published metadata excludes arbitrary experiment fields and preserves unknown
  metrics as text. The default table includes Gene Expression and available Protein
  Expression, and links to `cell_labels` by `label_id`. Polygon and circle targets
  link by `cell_id`. `global` is now in micrometres. [#198](https://github.com/scverse/spatialdata-io/issues/198)
  Label outputs require vendor
  masks. For stripped deposits, omit labels and select an available shapes target or
  an unlinked table. Stage gzip transcript CSVs larger than 128 MiB decoded as plain CSV.
  `xenium_aligned_image()` requires `pixel_size`. `xenium_explorer_selection()`
  returns polygons indexed by selection with coordinates in micrometres.
  [Xenium](docs/readers/xenium.md)
- **Legacy AnnData.** Import both converters from `spatialdata_io.converters.legacy_anndata`.
  `to_legacy_anndata()` keeps table positions by default. Choose
  `position_source="centroids"` to derive positions from linked elements in one named
  coordinate frame, including when several regions share the frame. [#318](https://github.com/scverse/spatialdata-io/issues/318)
  Standalone `obsm["spatial"]` now holds the selected pixel or physical XY.
  `from_legacy_anndata()` requires `coordinate_system_units` for undeclared XY
  without images. It preserves exported location IDs and names images
  `<image>_image`. Rename direct image scales to `tissue_<image>_scalef`
  after checking for conflicts. Multiple libraries require explicit row association.
  [AnnData access and legacy conversion](docs/user-guide/spatialdata/legacy_anndata.md)
- The CLI mirrors reader options in kebab case, including repeatable pyramid
  factors. Run `python -m spatialdata_io <reader> --help` for the available
  options. [Command line](docs/reference/cli.md)
- The package requires AnnData 0.13.5+, pandas 3+, PyArrow 21+, SciPy 1.15+,
  Zarr 3.3+, tifffile 2026.5.2+ and imagecodecs 2026.5.10+. Xenium conversion
  and writing to SpatialData Zarr are tested on pandas 3. Development checks
  use Ruff and Pyrefly. [Contributing](docs/development/contributing.md), [#364](https://github.com/scverse/spatialdata-io/issues/364)

### Fixed

- Visium and Visium HD reject embedded NULs in Space Ranger HDF5 text
  attributes used for identity and provenance. Atera rejects NULs in
  selected manifest paths. Xenium rejects null experiment version fields
  and validates blank or mixed `feature_types` selections before opening a bundle.

- [Akoya QPTIFF](docs/readers/akoya_qptiff.md) and [CODEX](docs/readers/codex.md)
  reconcile both observed slide ID spellings and reject repeated QPI fields,
  duplicate named CIM cycle/channel pairs and malformed Fusion protocol arrays.
  CODEX recognizes stitched planes across supported TIFF suffixes and rejects
  tile references, malformed marker filenames and duplicate numeric measurement
  pairs in cell tables.

- [Pyxa](docs/readers/pyxa.md) checks GeoParquet `geometry_types` against
  the decoded outlines and rejects ambiguous mosaic transforms, repeated
  array paths across selected levels, blank feature names and NUL characters
  in image channel names. ZIP discovery recognizes single `.ome.zarr/`
  wrappers even when their names start with `__`.

- [Stereo-seq](docs/readers/stereoseq.md) reports conflicting H5AD index and
  annotation keys during import, including collisions introduced by name repair.

- [Generic](docs/readers/generic.md) rejects conflicting GeoJSON members
  and checks OME channel and sample counts even when `data_axes` reassigns
  the channel axis or RGB labels take precedence.

- [Curio Seeker](docs/readers/curio.md#supported-layouts) now rejects H5AD
  files missing `obs` or `var`. Without `var`, earlier versions could
  silently assign sequential feature IDs.

- [DBiT](docs/readers/dbit.md#supported-layouts) rejects incomplete or
  misplaced quotes in the axis map. Previously, a truncated field could
  be read as a valid barcode.

- [Steinbock](docs/readers/steinbock.md#image-and-mask-requirements)
  rejects flipped or rotated TIFF planes and detects impossible channel
  counts even when marker names are unavailable. Filtered images and
  reordered subsets of measured features remain supported.

- [seqFISH](docs/readers/seqfish.md#coordinates-and-transformations) checks
  TIFF orientation on the planes that supply the full-resolution image or
  mask. This catches flipped channels in linked OME-TIFF files and ignores
  unused pages of the same size.

- [MCMICRO](docs/readers/mcmicro.md) ignores unnumbered Coreograph
  outputs and recognizes Cellpose masks for sample names ending in
  `Outlines`. The reader pairs nf-core MCQuant measurements for dotted
  sample IDs and reports missing prelude columns with the marker file path.

- [Visium](docs/readers/visium.md), [Visium HD](docs/readers/visium_hd.md)
  and [Xenium](docs/readers/xenium.md) now reject extra HDF5 tags named
  `probe_ids`. Name repair keeps other tags distinct from matrix identifiers,
  HD probe names and flags, and the genome used for nucleus aggregation.
- The 10x HDF5 matrix decoder rejects embedded NULs in every string it reads,
  including Visium HD probe IDs and Xenium gene IDs that could previously
  fail during H5AD writing. Transcript-only reads check just feature names
  and barcodes. Trailing fixed-width padding and empty text tags remain valid.

- Curio and Stereo-seq now reject H5AD name changes that detach a categorical
  color palette or give it to another annotation. H5AD decoding errors include
  the reader and file path while preserving the original exception.

- [Visium](docs/readers/visium.md) now reads relative MEX paths through a
  symlinked parent such as `staged/mex` with `path_policy="relaxed"`.
- With the default strict policy, Visium now requires members of an absolute
  MEX directory to resolve inside that directory. The directory itself may
  still be outside the dataset. See [dataset paths](docs/user-guide/spatialdata/paths.md).

- TIFF reads now raise `TiffFileError` when a selected byte-aligned,
  uncompressed strip is too short to hold its rows. This prevents newer
  tifffile versions from filling missing pixels in those strips. Explicitly
  empty sparse strips retain their fill value.

- Xenium uses the calibration stored with cell and nucleus masks. This
  corrects pixel lookups near label edges while preserving transcript
  positions and cell assignments. Re-read the original export to update
  the transforms in existing stores.

- Atera records the source of physical cell centroids so `to_legacy_anndata`
  can export them even when the ROI has no images or pixel size. Re-read the
  original ROI to restore this metadata in previously saved stores.

- MERSCOPE keeps plane annotations out of cell footprints even when
  `elements="all"` finds no occupied indexed planes.

- MERSCOPE checks original boundary owners before filtering and validates
  heights only on selected planes. Metadata `fov` and `transcript_count`
  preserve exact unsigned integers, including decimal spellings such as `12.0`.
  The reader rejects missing or subunit anisotropy in a supplied column and
  nonfinite transcript stack positions.

- MERSCOPE now stores `Blank-0` with the negative controls. Reconvert tables
  containing `Blank-0` in `var_names` before repeating expression analyses.
  With `elements="all"`, an empty or calibration-only image directory no
  longer requires mosaics.

- Xenium restores per-cell `z_level` from native summaries and reconciles it
  with optional numeric cells-file values. It reads legacy gzip transcript
  CSVs up to 128 MiB decoded and unambiguous repackaged MEX archives.
  [Xenium inputs](docs/readers/xenium.md)

- Visium discovers a supplied full-resolution image with `elements="all"`
  even if there is no `spatial/` directory.

- MERSCOPE, Pyxa, Atera and Xenium reject the reserved Dask feature name
  `__UNKNOWN_CATEGORIES__` before it triggers an eager scan of transcript data.

- CosMx retains the [ordered transcript targets](docs/readers/cosmx.md#import-metadata)
  even when there are no events.

- TIFF inspection preserves the reader and file path in exception notes
  when a recognized TIFF header is truncated.

- Visium HD reads flat bins and extracted download directories, including
  previews and CytAssist images in a matching spatial download. Ambiguous
  layouts and conflicting download prefixes raise an error.
  [Extracted downloads](docs/readers/visium_hd.md#extracted-downloads)

- Visium HD validates filtered tissue membership, source barcode coordinates,
  nucleus owners and continuous registration across the slide. CytAssist
  registration preserves valid edge pixels under fractional scaling.
  Joint bin and nucleus reads decode native raw counts once.
  [Visium HD reader guide](docs/readers/visium_hd.md)

- seqFISH and Stereo-seq place calibrated raster pixel centres at their
  corresponding vendor coordinates. Re-import older stores to use the corrected
  registration in overlays and molecule-to-mask queries.
  [seqFISH](docs/readers/seqfish.md), [Stereo-seq](docs/readers/stereoseq.md)
- CosMx rejects ambiguous FOV raster ownership when acquisitions share a
  directory. Use `file_prefix` with `elements=("table", "transcripts")`
  to read one acquisition's flat files. CODEX retains queryable centroids when a
  supplied mask lacks registration to the cell table.
  [CosMx](docs/readers/cosmx.md), [CODEX](docs/readers/codex.md)
- Visium and Visium HD check both preview dimensions against the declared
  scales. Visium HD also checks the feature-slice microscope registration
  against the native bin positions and constructs bin-label pixels on demand.
  [Visium](docs/readers/visium.md), [Visium HD](docs/readers/visium_hd.md)
- Xenium keeps H&E and IF images in separate pixel frames when their registration
  is unknown. To import an image already on the morphology grid with
  `xenium_aligned_image()`, pass `already_registered=True`.
  [Xenium image registration](docs/readers/xenium.md)
- Akoya QPTIFF associates XPD protocols and channel annotations with the complete
  scan basename, including when adjacent scans have overlapping names.
  [Akoya QPTIFF scans](docs/readers/akoya_qptiff.md)
- Legacy AnnData centroid export accepts a destination frame registered on every
  linked target. Supply `coordinate_system_units` when the table has no
  declaration for that frame. [Centroid export](docs/user-guide/spatialdata/legacy_anndata.md), [#318](https://github.com/scverse/spatialdata-io/issues/318)
- Classic Visium preserves off-image spot centres in CytAssist runs, including
  negative microscope coordinates. [Visium](docs/readers/visium.md)
- Classic Visium accepts MEX directories with any combination of plain and
  gzipped matrix, barcode and feature files. Duplicate spellings of the same
  member raise an ambiguity error. [Visium](docs/readers/visium.md), [#408](https://github.com/scverse/spatialdata-io/issues/408)
- DBiT reads a grayscale tissue image as one channel and preserves its pixels.
  [#267](https://github.com/scverse/spatialdata-io/issues/267)
- Visium HD derives nucleus counts from the raw 2 µm matrix and the vendor
  nucleus assignment, retaining contributions from assigned bins outside the
  tissue mask for the selected cells. [Nucleus counts](docs/readers/visium_hd.md)
- Classic Visium keeps the Space Ranger scale-factor JSON in
  `table.uns["spatial"][dataset_id]["scalefactors"]`. Visium HD records the
  nominal microscopy pixel size in `sdata.attrs["spatialdata_io"]["dataset"]["source"]["microns_per_pixel"]`
  and exposes a calibrated transformation on each registered image.
  [#223](https://github.com/scverse/spatialdata-io/issues/223), [#286](https://github.com/scverse/spatialdata-io/issues/286)
- With `analysis=True`, Curio aligns Moran statistics to feature IDs in `var`.
  CODEX resolves the selected processor CSV or FCS relative to the dataset
  directory. [Curio](docs/readers/curio.md), [CODEX](docs/readers/codex.md)
- Visium HD provides a named `global` frame even for files without a sample
  prefix. Use `elements=("bins",)` for bins alone. CytAssist-only runs
  can omit the full-resolution microscopy image and its microscope transforms.
  [#422](https://github.com/scverse/spatialdata-io/issues/422), [#140](https://github.com/scverse/spatialdata-io/issues/140), [#270](https://github.com/scverse/spatialdata-io/issues/270)
- CosMx links cell IDs within each FOV and preserves case-variant annotations
  such as `cell_id` alongside the reserved `cell_ID`. A one-cell FOV can use
  the axis directions established by the other FOVs. [#291](https://github.com/scverse/spatialdata-io/issues/291), [#393](https://github.com/scverse/spatialdata-io/issues/393), [#213](https://github.com/scverse/spatialdata-io/issues/213)
- CosMx reads composite TIFF channels from the declared axes in supported FOV
  layouts, including channel-first stacks. [#403](https://github.com/scverse/spatialdata-io/issues/403)
- MERSCOPE projects valid cell boundaries across all Z slices, including cells
  absent from z0. It supports VPT Cellpose, Cellpose2 and Watershed micron-space boundaries.
  Valid empty slices represent zero occupancy. Cells with occupied slices retain
  their footprints and table linkage.
  [#256](https://github.com/scverse/spatialdata-io/issues/256), [#208](https://github.com/scverse/spatialdata-io/issues/208)
- [MACSima](docs/readers/macsima.md) now supports more physical pixel size
  units and reads channel annotations more reliably. It rejects fractional
  pixel positions and conflicting acquisition metadata, and warns about
  unfamiliar metadata versions. [#419](https://github.com/scverse/spatialdata-io/issues/419)
- Xenium can read cell polygons and counts from supported single-polygon-set
  segmentation imports when unavailable labels and nucleus boundaries are
  disabled. For multinucleate cells in polygon-set bundles, the reader checks
  nucleus ownership against native cell label IDs. [#308](https://github.com/scverse/spatialdata-io/issues/308), [#402](https://github.com/scverse/spatialdata-io/issues/402), [#188](https://github.com/scverse/spatialdata-io/issues/188)
- Xenium preserves the declared morphology channels and reads aligned 2D
  images with arbitrary channel counts. [#226](https://github.com/scverse/spatialdata-io/issues/226), [#311](https://github.com/scverse/spatialdata-io/issues/311)
- Xenium uses the format version and image declarations in `experiment.xenium`
  to locate morphology. This also handles versioned bundles whose analysis
  software string is `R&D`. [#361](https://github.com/scverse/spatialdata-io/issues/361), [#362](https://github.com/scverse/spatialdata-io/issues/362)
- CosMx, MERSCOPE and seqFISH transcripts have unique row labels across partitions,
  so joining columns by index preserves one row per transcript. [#397](https://github.com/scverse/spatialdata-io/issues/397)
- Xenium derives transcript feature categories from the count vocabulary.
  Row labels are unique across CSV partitions and Parquet row groups. The
  vendor identifier remains available in `transcript_id`.
  [#306](https://github.com/scverse/spatialdata-io/issues/306), [#397](https://github.com/scverse/spatialdata-io/issues/397)
- Visium, Visium HD and Xenium read 10x HDF5 counts directly. Visium and Xenium
  also read their Matrix Market inputs directly. The readers check integer precision
  before conversion to sparse floating-point arrays. For MEX input, Visium
  requires one complete modern triplet and ignores extra `genes.tsv` and
  `genes.tsv.gz` files.
  [Raw-count precision](docs/user-guide/spatialdata/tables.md#raw-count-precision)
- Curio, DBiT, ISS and Steinbock combine duplicate sparse entries in imported expression
  without integer overflow. If a sum exceeds the source integer dtype, the output
  widens to an exact floating type where supported and otherwise raises an error.
  [Expression and counts](docs/user-guide/spatialdata/tables.md#expression-and-counts)
- seqFISH preserves unsigned 64-bit transcript cell IDs across CSV partitions, with
  zero reserved for unassigned transcripts. Polygon-only reads can use DAPI calibration
  without building an image graph. The seqFISH reader matches polygon Feature IDs
  to table cell IDs even if GeoJSON features are reordered.
  [seqFISH](docs/readers/seqfish.md), [#249](https://github.com/scverse/spatialdata-io/issues/249)
- Xenium accepts a decompressed `transcripts.csv` beside the original archive and
  preserves selected HDF5 feature annotations including genome and additional tags.
  [Xenium](docs/readers/xenium.md)

### Removed

- Generic decoder and model keyword mappings, Visium's arbitrary count keyword
  arguments, the generic image `use_tiff_memmap` switch, and MERSCOPE's `backend`
  selector. Use the explicit raster options listed in the reader guides.
- Xenium's public cell-ID codec helpers. Use the decoded `cell_id` supplied with
  counts, cell annotations or boundaries. [Xenium](docs/readers/xenium.md)
- The `include_images` export option for `to_legacy_anndata()`. Keep registered
  images and transformations in the SpatialData store.
  [AnnData access and legacy conversion](docs/user-guide/spatialdata/legacy_anndata.md)
- Direct dependencies on `dask-image`, `joblib`, `scanpy`, `scikit-image`
  and `xmltodict`.

## v0.7.2

- Added pre-1.3 and CSV-only Xenium ingestion, contributed by @timtreis.
  This release can read gene counts from a 10x Matrix Market directory
  (`cell_feature_matrix/`) or its `cell_feature_matrix.tar.gz` archive when
  the HDF5 matrix is absent. [#427][xenium-427], [#287](https://github.com/scverse/spatialdata-io/issues/287)
- Adopted the scverse project template, contributed by @Zethson. The package began shipping
  `py.typed` and raised the minimum Python version to 3.12. [#411][template-411]

See the [v0.7.2 release notes][] for the full list of changes and credits. Release
notes for v0.7.1 and earlier are on the [Releases][] page.

[keep a changelog]: https://keepachangelog.com/
[semantic versioning]: https://semver.org/
[releases]: https://github.com/scverse/spatialdata-io/releases
[v0.7.2 release notes]: https://github.com/scverse/spatialdata-io/releases/tag/v0.7.2
[xenium-427]: https://github.com/scverse/spatialdata-io/pull/427
[template-411]: https://github.com/scverse/spatialdata-io/pull/411
