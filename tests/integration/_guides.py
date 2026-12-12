"""Run Python examples from the repository's Markdown guides."""

from __future__ import annotations

import re
from pathlib import Path


def run_guide(page: str, namespace: dict[str, object], *, heading: str | None = None) -> None:
    """Execute a tutorial in order or just the named reader example."""
    guide = Path(__file__).parents[2] / "docs" / page
    text = guide.read_text(encoding="utf-8")
    if heading is not None:
        text = text.split(f"### {heading}\n", 1)[1].split("\n##", 1)[0]
    snippets = re.findall(r"^```python\n(.*?)^```$", text, flags=re.MULTILINE | re.DOTALL)
    assert snippets, f"No Python examples in {page} ({heading})"
    for snippet in snippets:
        exec(compile(snippet, str(guide), "exec"), namespace)  # noqa: S102 - Repository-owned executable examples.
