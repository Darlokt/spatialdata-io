"""Run Python and CLI examples from the repository's Markdown guides."""

from __future__ import annotations

import re
import shlex
from pathlib import Path
from typing import TYPE_CHECKING

from spatialdata_io._cli import cli

if TYPE_CHECKING:
    from click.testing import CliRunner


def guide_text(page: str, heading: str | None = None) -> str:
    """Read the whole guide or the examples immediately under a named heading."""
    guide = Path(__file__).parents[2] / "docs" / page
    text = guide.read_text(encoding="utf-8")
    if heading is not None:
        text = re.split(rf"^##+ {re.escape(heading)}\n", text, maxsplit=1, flags=re.MULTILINE)[1].split("\n##", 1)[0]
    return text


def run_guide(page: str, namespace: dict[str, object], *, heading: str | None = None) -> None:
    """Execute a tutorial in order or just the named reader example."""
    text = guide_text(page, heading)
    snippets = re.findall(r"^```python\n(.*?)^```$", text, flags=re.MULTILINE | re.DOTALL)
    assert snippets, f"No Python examples in {page} ({heading})"
    for snippet in snippets:
        exec(compile(snippet, f"docs/{page}", "exec"), namespace)  # noqa: S102 - Repository-owned executable examples.


def run_cli_example(runner: CliRunner, page: str, *, heading: str | None = None) -> str:
    """Run the first documented spatialdata_io command and return its output."""
    command = guide_text(page, heading).split("```bash\npython -m spatialdata_io ", 1)[1].split("```", 1)[0]
    result = runner.invoke(cli, shlex.split(command.replace("\\\n", " ")))
    assert result.exit_code == 0, result.output
    return result.output
