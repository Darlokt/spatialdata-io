"""Sphinx configuration for the spatialdata-io documentation."""

from __future__ import annotations

from datetime import date
from importlib.metadata import metadata
from typing import TYPE_CHECKING

from scverse_doc.config import DEFAULTS

import spatialdata_io.converters.legacy_anndata
import spatialdata_io.experimental

if TYPE_CHECKING:
    from collections.abc import Iterator

    from sphinx.application import Sphinx

_ = spatialdata_io.converters.legacy_anndata
_ = spatialdata_io.experimental

info = metadata("spatialdata-io")
project = info["Name"]
author = info["Author"]
copyright = f"{date.today():%Y}, {author}."  # noqa: A001, DTZ011  # Sphinx requires this key and local calendar year.
version = release = info["Version"]
urls = dict(pu.split(", ") for pu in info.get_all("Project-URL") or [])
if "Source" not in urls:
    msg = "Missing required 'Source' entry in Project-URL metadata."
    raise KeyError(msg)
source_repository = urls["Source"]

extensions = [
    "scverse_doc",
    "sphinxcontrib.bibtex",
    # sphinx_click imports autodoc.mock before sphinx_autodoc_typehints shadows it with a module.
    "sphinx_click",
    "sphinx_autodoc_typehints",
    "IPython.sphinxext.ipython_console_highlighting",
]

# Older checkouts may still have ignored autosummary files in docs/generated.
exclude_patterns = [*DEFAULTS.exclude_patterns, "generated"]
bibtex_bibfiles = ["project/references.bib"]
typehints_defaults = "braces"
always_use_bars_union = True
myst_url_schemes = ("http", "https", "mailto")
# Keep console prompts and output visible while copying only the input code.
copybutton_exclude = ".linenos, .gp, .go"

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "anndata": ("https://anndata.scverse.org/en/stable/", None),
    "scanpy": ("https://scanpy.scverse.org/en/stable/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "spatialdata": ("https://spatialdata.scverse.org/en/stable/", None),
    "geopandas": ("https://geopandas.org/en/stable/", None),
    "xarray": ("https://docs.xarray.dev/en/stable/", None),
    "shapely": ("https://shapely.readthedocs.io/en/stable/", None),
}

templates_path = ["_templates"]
html_static_path = ["_static"]
html_css_files = ["css/custom.css"]
html_js_files = [("reader-filter.js", {"defer": "defer"})]
html_logo = "_static/img/spatialdata_io.svg"
html_favicon = "_static/img/spatialdata_icon.svg"
html_theme_options = {
    # Use the parent project's registry entry for the SpatialData subsite.
    "package": "spatialdata",
    "logo": {"alt_text": f"{project} home"},
    "show_toc_level": 3,  # Include the individual Click commands in the page navigation.
    "navigation_with_keys": False,
}

# Keep old bookmarks pointing directly to the current page, including on static hosts.
redirects = {
    name: f"readers/{name}"
    for name in (
        "codex",
        "cosmx",
        "dbit",
        "generic",
        "macsima",
        "mcmicro",
        "merscope",
        "seqfish",
        "stereoseq",
        "visium",
        "visium_hd",
        "xenium",
    )
}
redirects.update(
    api="reference/api",
    cli="reference/cli",
    changelog="project/changelog",
    references="project/bibliography",
    contributing="development/contributing",
    contributing_io="development/add-reader",
    calibration="user-guide/spatialdata/coordinates",
    dataset_paths="user-guide/spatialdata/paths",
    legacy_anndata="user-guide/spatialdata/legacy_anndata",
    raster_options="user-guide/spatialdata/rasters",
    reader_architecture="development/readers",
    table_contracts="user-guide/spatialdata/tables",
)
for name in ("installation", "conversion", "first-conversion", "first-image"):
    redirects[f"user/{name}"] = f"getting-started/{name}"
for name in ("automation", "troubleshooting"):
    redirects[f"user/{name}"] = f"user-guide/{name}"
for name in (
    "index",
    "selection",
    "paths",
    "large-datasets",
    "rasters",
    "tables",
    "coordinates",
    "legacy_anndata",
    "saving",
):
    redirects[f"user/{name}"] = f"user-guide/spatialdata/{name}"
for name in ("index", "contracts", "rasters", "tables"):
    redirects[f"development/{name}"] = f"development/implementation/{name}"


def _redirect_pages(app: Sphinx) -> Iterator[tuple[str, dict[str, str], str]]:
    """Include generated API pages once autosummary has populated the source tree."""
    for old, new in redirects.items():
        yield old, {"target_doc": new}, "redirect.html"
    for doc in app.env.found_docs:
        if doc.startswith("reference/api/"):
            yield doc.replace("reference/api/", "generated/", 1), {"target_doc": doc}, "redirect.html"


def setup(app: Sphinx) -> None:
    """Redirect moved pages and generated API entries."""
    app.connect("html-collect-pages", _redirect_pages)
