"""Execute public examples with only the inputs described in their docstrings."""

from __future__ import annotations

import ast
import doctest
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Callable

    from anndata import AnnData
    from spatialdata import SpatialData


class RunDocstring(Protocol):
    def __call__(self, function: Callable[..., object], **inputs: AnnData | SpatialData) -> None: ...


def check_docstring(test_name: str, function: Callable[..., object], **inputs: AnnData | SpatialData) -> None:
    name = function.__name__
    assert test_name == f"test_docstring_{name}", f"{test_name} is testing {name}"
    tests = doctest.DocTestFinder(recurse=False).find(function, globs=inputs)
    assert tests, f"No examples for {name}"
    (test,) = tests
    assert test.examples, f"No examples for {name}"
    for example in test.examples:
        assert not example.options.get(doctest.SKIP), f"Skipped statement in {name}: {example.source}"
    assert any(example.want for example in test.examples), f"No expected output for {name}"
    assert any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name
        for example in test.examples
        for node in ast.walk(ast.parse(example.source))
    ), f"No example calls {name}"

    failures: list[str] = []
    runner = doctest.DocTestRunner(optionflags=doctest.DONT_ACCEPT_TRUE_FOR_1 | doctest.FAIL_FAST)
    result = runner.run(test, out=failures.append, clear_globs=False)
    assert not result.failed, "".join(failures)
    assert test.globs.get(name) is function, f"The example must import {name} from the public API"
