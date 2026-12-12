"""Run the CLI with shell diagnostics for known format and filesystem errors."""

from __future__ import annotations

import click

from spatialdata_io._cli import cli
from spatialdata_io._cli._common import error_details


def main() -> None:
    """Keep Click's exit codes and show unexpected failures with their traceback."""
    try:
        cli()
    except (OSError, ValueError) as error:
        # Keep readers out of help and syntax errors. Plain ValueError can also
        # indicate a programming error or a writer failure after a partial write.
        from spatialdata_io.readers._utils.errors import RasterFormatError, ReaderFormatError  # noqa: PLC0415

        if not isinstance(error, (OSError, ReaderFormatError, RasterFormatError)):
            raise
        click.echo(f"Error: {error_details(error)}", err=True)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
