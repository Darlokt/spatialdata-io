# Shared reader utilities

Stable and experimental readers use `spatialdata_io.readers._utils` for
operations that have the same meaning across formats. Readers choose the
artifacts, interpret vendor declarations and decide which elements belong
together. For example, [paths](paths/README.md) checks whether a file is
inside a dataset. The reader decides whether that file identifies the sample.

## Find an implementation

For a reader workflow, start with
[choosing a shared utility](../../../../docs/development/implementation/contracts.md#choose-a-shared-utility).
The package notes below explain how the implementations preserve values,
limit I/O and manage resources. For individual arguments, return values
and exceptions, see the docstring in the defining module.

### Packages

| Package | Implementation notes |
| --- | --- |
| [paths](paths/README.md) | Path origins, symlink targets, optional entries and deterministic discovery |
| [metadata](metadata/README.md) | Bounded JSON reads and decoding scalar HDF5 text |
| [image](image/README.md) | TIFF selections, lazy pixel tasks, axis and channel interpretation |
| [geometry](geometry/README.md) | GeoJSON ring construction and topology checks |
| [csv](csv/README.md) | Sequential streams, header parsing and lazy partitions of complete records |
| [counts](counts/README.md) | 10x HDF5 and Matrix Market encodings, projections and count precision |
| [table](table/README.md) | CSR storage, duplicate sums, [H5AD name repair](table/README.md#h5ad-names-palettes-and-storage-keys), annotation conversion and target membership |

### Standalone modules

| Module | Responsibility |
| --- | --- |
| [elements.py](elements.py) | Validate element and feature selections, preserving defaults, exact names and scalar `"all"` |
| [errors.py](errors.py) | Define format errors, attach source notes and attribute warnings to the caller |
| [names.py](names.py) | Validate element names and repair individual headers and top-level `uns` keys |
| [centroids.py](centroids.py) | Shift zero-based regionprops XY indices to pixel centres and scale to micrometres |
| [points.py](points.py) | Categorize transcript features and construct points without scanning the events |
| [provenance.py](provenance.py) | Write the shared import record in `attrs["spatialdata_io"]` |

## Change a utility

Check [when to share code](../../../../docs/development/implementation/contracts.md#decide-when-to-share-code)
before extending a utility. Start with the corresponding
[unit tests](../../../../tests/unit/readers/_utils/) and check
[integration tests](../../../../tests/integration/readers/_utils/) for
interactions with storage formats and SpatialData models. Then
[verify the affected readers](../../../../docs/development/testing.md#verify-a-reader-change).

Keep package notes focused on decisions that span functions or modules.
Update the implementation guides when the way readers use a utility changes.

- [Discovery, errors and provenance](../../../../docs/development/implementation/contracts.md)
- [Rasters and geometry](../../../../docs/development/implementation/rasters.md)
- [Tables and transcript points](../../../../docs/development/implementation/tables.md)
