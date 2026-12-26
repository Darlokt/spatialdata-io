"""Run Python examples from the repository's Markdown guides."""

from __future__ import annotations

import re
from pathlib import Path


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
