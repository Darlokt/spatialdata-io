"""Sphinx configuration for the spatialdata-io documentation."""

from __future__ import annotations

from datetime import date
from importlib.metadata import metadata

import spatialdata_io.converters.legacy_anndata
import spatialdata_io.experimental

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

bibtex_bibfiles = ["project/references.bib"]
typehints_defaults = "braces"
always_use_bars_union = True
myst_url_schemes = ("http", "https", "mailto")
# Keep shell quotes and double hyphens copyable in generated Click help.
smartquotes = False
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
html_js_files = [(name, {"defer": "defer"}) for name in ("reader-filter.js", "tables.js")]
html_logo = "_static/img/spatialdata_io.svg"
html_favicon = "_static/img/spatialdata_icon.svg"
html_theme_options = {
    # Use the parent project's registry entry for the SpatialData subsite.
    "package": "spatialdata",
    "logo": {"alt_text": f"{project} home"},
    "show_toc_level": 3,  # Include the individual Click commands in the page navigation.
    "navigation_with_keys": False,
}
