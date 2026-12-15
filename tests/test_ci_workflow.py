"""Tests of the CI workflow: which systems run the test suite, and the READMEs saying the same."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
ALL_THREE = ["ubuntu-24.04", "windows-latest", "macos-latest"]


def _matrix_expression() -> str:
    line = next(line for line in WORKFLOW.read_text(encoding="utf-8").splitlines() if line.strip().startswith("os:"))
    return re.fullmatch(r"\s*os: \$\{\{ (.+) \}\}", line).group(1)


def _systems(event_name: str, private: bool, include_macos: bool | None = None) -> list[str]:
    """Evaluate the matrix expression of ci.yml for one event, in Python.

    The expression uses only ``==``, ``!=``, ``&&``, ``||``, ``!``, string and context literals,
    and ``fromJSON``; GitHub's ``a && b || c`` returns a value, as Python's ``and``/``or`` do.
    The translation holds only while ``!`` prefixes a single context (``!github...``): GitHub reads
    ``!a == b`` as ``(!a) == b`` and Python reads ``not a == b`` as ``not (a == b)``.
    """
    expr = _matrix_expression()
    expr = expr.replace("&&", " and ").replace("||", " or ")
    expr = re.sub(r"!(?!=)", " not ", expr)
    expr = expr.replace("fromJSON", "json.loads")
    expr = expr.replace("github.event_name", repr(event_name))
    expr = expr.replace("github.event.repository.private", repr(private))
    expr = expr.replace("inputs.include_macos", repr(include_macos))
    # The expression comes from this repository's own workflow, with no builtins but json.
    return eval(expr, {"__builtins__": {}, "json": json})


@pytest.mark.parametrize("event_name", ["pull_request", "push"])
def test_public_repository_runs_the_three_systems_on_every_pull_request_and_push(event_name):
    # Decision of 2026-11-26: once public, CI of a public repository uses no minutes, so every
    # pull request and every push to main also runs on macOS.
    assert _systems(event_name, private=False) == ALL_THREE


@pytest.mark.parametrize("event_name", ["pull_request", "push"])
def test_private_repository_leaves_macos_to_a_manual_dispatch(event_name):
    assert _systems(event_name, private=True) == ALL_THREE[:2]


@pytest.mark.parametrize(("include_macos", "expected"), [(True, ALL_THREE), (False, ALL_THREE[:2])])
def test_manual_dispatch_follows_its_input(include_macos, expected):
    for private in (True, False):
        assert _systems("workflow_dispatch", private=private, include_macos=include_macos) == expected


@pytest.mark.parametrize(
    ("readme", "sentence"),
    [
        ("README.md", "testes rodados pelo CI no Ubuntu, no Windows e no macOS"),
        ("README.en.md", "tests run by CI on Ubuntu, Windows and macOS"),
    ],
)
def test_readmes_name_the_three_systems(readme, sentence):
    assert sentence in (ROOT / readme).read_text(encoding="utf-8")
