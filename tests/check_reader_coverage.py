"""Report branch coverage for each reader, including its command, from the last pytest run."""

from __future__ import annotations

import argparse
import sys
from io import StringIO
from pathlib import Path

from coverage import Coverage

from tests._readers import EXPERIMENTAL, READERS

_MINIMUM = 90
_SOURCE = Path(__file__).resolve().parents[1] / "src" / "spatialdata_io"


def main() -> None:
    """Check all readers after a full run or one reader after a targeted run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reader", nargs="?", choices=READERS)
    args = parser.parse_args()
    coverage = Coverage()
    coverage.load()
    if not coverage.get_data().has_arcs():
        msg = "Run pytest with branch coverage before checking reader coverage."
        raise SystemExit(msg)

    failed = []
    for name in (args.reader,) if args.reader else READERS:
        package = _SOURCE / ("experimental" if name in EXPERIMENTAL else "readers") / name
        sources = [*package.rglob("*.py"), _SOURCE / "_cli" / "commands" / f"{name}.py"]
        if name == "generic":
            sources.append(_SOURCE / "converters" / "generic_to_zarr.py")
        elif name == "atera":
            sources.extend((_SOURCE / "writers" / "atera").glob("*.py"))
            sources.append(_SOURCE / "writers" / "_output.py")
            sources.append(_SOURCE / "_cli" / "commands" / "atera_exports.py")
        details = StringIO()
        percent = coverage.report([str(path) for path in sources], file=details)
        sys.stdout.write(f"{name:15} {percent:6.2f}%\n")
        if percent < _MINIMUM:
            sys.stdout.write(details.getvalue())
            failed.append(name)
    if failed:
        msg = f"Below {_MINIMUM}% branch-aware coverage for {', '.join(failed)}"
        raise SystemExit(msg)


if __name__ == "__main__":
    main()
