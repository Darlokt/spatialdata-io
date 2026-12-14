"""Top-level command group."""

from __future__ import annotations

import click


@click.group()
def cli() -> None:
    """Convert spatial-omics data to SpatialData or export Atera artifacts."""
