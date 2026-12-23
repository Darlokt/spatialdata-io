![spatialdata-io](https://raw.githubusercontent.com/scverse/spatialdata-io/main/docs/_static/img/spatialdata_io.svg)

# spatialdata-io

[![Tests][badge-tests]][link-tests]
[![Coverage][badge-coverage]][link-coverage]
[![Documentation][badge-docs]][link-docs]
[![DOI][badge-doi]][link-doi]
[![PyPI][badge-pypi]][link-pypi]
[![conda-forge](https://img.shields.io/conda/vn/conda-forge/spatialdata-io.svg)](https://anaconda.org/conda-forge/spatialdata-io)

[badge-tests]: https://github.com/scverse/spatialdata-io/actions/workflows/test.yaml/badge.svg
[link-tests]: https://github.com/scverse/spatialdata-io/actions/workflows/test.yaml
[badge-coverage]: https://codecov.io/gh/scverse/spatialdata-io/branch/main/graph/badge.svg
[link-coverage]: https://codecov.io/gh/scverse/spatialdata-io
[badge-docs]: https://img.shields.io/readthedocs/spatialdata-io
[badge-doi]: https://zenodo.org/badge/github/544045123.svg
[link-doi]: https://doi.org/10.5281/zenodo.8399658
[badge-pypi]: https://badge.fury.io/py/spatialdata-io.svg
[link-pypi]: https://pypi.org/project/spatialdata-io/

Read spatial omics datasets in Python or convert them from the command line.
spatialdata-io brings images, segmentation masks, transcripts, shapes and
expression tables together in a [SpatialData](https://spatialdata.scverse.org/)
object that you can save to Zarr.

## Installation

Use Python 3.12 or newer. Choose one installation method.

| Environment | Install |
| --- | --- |
| pip in an active environment | `python -m pip install spatialdata-io` |
| uv project | `uv add spatialdata-io` |
| Pixi workspace with conda-forge | `pixi add spatialdata-io` |
| Active conda environment | `conda install -c conda-forge spatialdata-io` |

In the active environment, run `python -m spatialdata_io --help` to list the
readers. In Python, run `import spatialdata_io as io` and `print(io.__version__)`
to check the installed version.

Use the [documentation for your release][link-docs]. The guides in this
repository follow the code in the same checkout and can include unreleased
options. See the [installation guide](docs/getting-started/installation.md) for a local
checkout or install the development version directly from upstream.

```bash
python -m pip install git+https://github.com/scverse/spatialdata-io.git@main
```

## Getting started

[Find your reader](docs/readers/index.md) by instrument and export layout.
For example, with a Xenium bundle in `outs/`, keep the input files available
until the write finishes and choose a new output directory.

```python
from spatialdata import read_zarr

from spatialdata_io import xenium

sdata = xenium("outs", elements=("table", "cell_labels"))
sdata.write("sample.zarr")
restored = read_zarr("sample.zarr")
print(restored)
```

The equivalent command writes the cell table and its linked segmentation mask.

```bash
python -m spatialdata_io xenium -i outs -o sample.zarr --elements table --elements cell_labels
```

Choose one of these methods. To discover all available products, use
`xenium("outs", elements="all")` or replace the two CLI selectors with
`--elements all`. Omit the selection for the reader's defaults.

For a complete example, [download a small Xenium experiment](docs/getting-started/first-conversion.md)
and verify its saved counts, or [create a TIFF locally](docs/getting-started/first-image.md).
See the [Python API][link-api], [command-line reference][link-cli] and
[troubleshooting guide](docs/user-guide/troubleshooting.md).

## Supported formats

- [10x Genomics Atera](docs/readers/atera.md)
- [10x Genomics Visium](docs/readers/visium.md)
- [10x Genomics Visium HD](docs/readers/visium_hd.md)
- [10x Genomics Xenium](docs/readers/xenium.md)
- [Akoya CODEX Processor cell tables, regional images and Nolan montages](docs/readers/codex.md)
- [Akoya QPTIFF scans, including PhenoCycler-Fusion, CIM and inForm components](docs/readers/akoya_qptiff.md)
- [Curio Seeker](docs/readers/curio.md)
- [DBiT-seq](docs/readers/dbit.md) (prepared spot tables and tissue images)
- [MCMICRO and nf-core/mcmicro outputs](docs/readers/mcmicro.md)
- [NanoString CosMx](docs/readers/cosmx.md)
- [Spatial Genomics GenePS (seqFISH)](docs/readers/seqfish.md)
- [Steinbock output](docs/readers/steinbock.md)
- [STOmics Stereo-seq](docs/readers/stereoseq.md)
- [Vizgen MERSCOPE (MERFISH)](docs/readers/merscope.md)
- [MACSima (MACS iQ View output)](docs/readers/macsima.md)

The guides list the supported layouts and versions, expected inputs, output
elements and coordinate units. See the [reader guide index](docs/readers/index.md).

The [generic reader](docs/readers/generic.md) handles individual TIFF, BTF, PNG,
JPEG and polygonal GeoJSON files. Use `generic_to_zarr()` to create a store
or append one element with `append=True`. The [in situ sequencing (ISS) reader](docs/readers/iss.md)
and [Stellaromics Pyxa reader](docs/readers/pyxa.md) are available from
`spatialdata_io.experimental`.

The [experimental Atera writers](docs/writers/atera/index.md) export a
cell-feature matrix to a native Atera Zarr ZIP or prepare transcript
coordinates and annotations for Proseg in Parquet.

Trademarks belong to their respective owners.

## Known limitations

- The Stereo-seq reader supports transcriptomic outputs from documented SAW
  7.0, 7.1, 8.0, 8.1 and 8.2 layouts, as well as compact numbered workflows and
  explicit flat exports. Protein, H5MU/OMNI and microorganism outputs fall
  outside its supported formats. See the [Stereo-seq guide](docs/readers/stereoseq.md).

## Contact

Ask usage questions on [scverse Discourse][scverse-discourse] and report bugs
in the [issue tracker][issue-tracker]. For a data-format issue, include the
producer version, directory layout and the output you expected.

## Readers from third-party libraries

- MALDI and other mass spectrometry imaging data via [METASPACE converter](https://github.com/metaspace2020/metaspace-converter)
- Mass spectrometry imaging with ion mobility and MS/MS (Bruker, Waters, PHI and imzML) via [Thyra](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra)
- PhenoCycler, MACSima and Hyperion (Imaging Mass Cytometry) via [Sopa](https://github.com/gustaveroussy/sopa)

## Disclaimer

The community maintains this library independently of the technology vendors,
without their official endorsement. The readers are provided without warranty
that they represent the source data correctly. Vendor formats can change between
releases, so check the reader guide for the versions and layouts it supports.
Report incorrect results or other bugs in the [issue tracker][issue-tracker].

## How to contribute

1. Open a GitHub issue or comment on an existing one to describe the format and
   proposed change. See the [issue tracker][issue-tracker].
2. [Set up a development checkout](docs/development/contributing.md#installing-dev-dependencies)
   and [run a reader test without downloading data](docs/development/add-reader.md#run-an-existing-reader-test).
3. Follow [Add a reader](docs/development/add-reader.md) to implement your format,
   verify a conversion and prepare the pull request.

To find a reader in development or pick up an earlier draft, browse the
[open pull requests][open-prs] and [closed, unmerged pull requests][unmerged-prs].

## Citation

Marconato, L., Palla, G., Yamauchi, K.A. et al. SpatialData: an open and universal data framework for spatial omics. Nat Methods (2024). https://doi.org/10.1038/s41592-024-02212-x

[scverse-discourse]: https://discourse.scverse.org/
[issue-tracker]: https://github.com/scverse/spatialdata-io/issues
[open-prs]: https://github.com/scverse/spatialdata-io/pulls?q=sort%3Aupdated-desc+is%3Apr+is%3Aopen
[unmerged-prs]: https://github.com/scverse/spatialdata-io/pulls?q=sort%3Aupdated-desc+is%3Apr+is%3Aunmerged+is%3Aclosed
[link-docs]: https://spatialdata.scverse.org/projects/io/en/stable/
[link-api]: https://spatialdata.scverse.org/projects/io/en/stable/reference/api.html
[link-cli]: https://spatialdata.scverse.org/projects/io/en/stable/reference/cli.html
[//]: # "numfocus-fiscal-sponsor-attribution"

spatialdata-io is part of the scverse® project ([website](https://scverse.org), [governance](https://scverse.org/about/roles)) and is fiscally sponsored by [NumFOCUS](https://numfocus.org/).
If you like scverse® and want to support our mission, please consider making a tax-deductible [donation](https://numfocus.org/donate-to-scverse) to help the project pay for developer time, professional services, travel, workshops, and a variety of other needs.

<div align="center">
<a href="https://numfocus.org/project/scverse">
  <img
    src="https://raw.githubusercontent.com/numfocus/templates/master/images/numfocus-logo.png"
    width="200"
  >
</a>
</div>
