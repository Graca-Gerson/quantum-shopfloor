"""Tests of the CI workflow: which systems run the test suite, and the READMEs saying the same."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
ALL_THREE = ["ubuntu-24.04", "windows-latest", "macos-latest"]


def _value(key: str) -> str:
    """Raw value of the first ``key:`` line of ci.yml (the matrix ``os``, the concurrency fields)."""
    lines = WORKFLOW.read_text(encoding="utf-8").splitlines()
    return next(line.split(":", 1)[1].strip() for line in lines if line.strip().startswith(f"{key}:"))


def _matrix_expression() -> str:
    return re.fullmatch(r"\$\{\{ (.+) \}\}", _value("os")).group(1)


def _evaluate(expr: str, **context) -> object:
    """Evaluate one GitHub Actions expression in Python, with the given context values.

    The expression uses only ``==``, ``!=``, ``&&``, ``||``, ``!``, string and context literals,
    and ``fromJSON``; GitHub's ``a && b || c`` returns a value, as Python's ``and``/``or`` do.
    The translation holds only while ``!`` prefixes a single context (``!github...``): GitHub reads
    ``!a == b`` as ``(!a) == b`` and Python reads ``not a == b`` as ``not (a == b)``.
    """
    expr = expr.replace("&&", " and ").replace("||", " or ")
    expr = re.sub(r"!(?!=)", " not ", expr)
    expr = expr.replace("fromJSON", "json.loads")
    # Longest names first, so that "github.event_name" is not cut by a shorter one.
    for name in sorted(context, key=len, reverse=True):
        expr = expr.replace(name, repr(context[name]))
    # The expression comes from this repository's own workflow, with no builtins but json.
    return eval(expr, {"__builtins__": {}, "json": json})


def _template(value: str, **context) -> str:
    """Fill every ``${{ ... }}`` of a workflow string."""
    return re.sub(r"\$\{\{ (.+?) \}\}", lambda m: str(_evaluate(m.group(1), **context)), value)


def _systems(event_name: str, private: bool, include_macos: bool | None = None) -> list[str]:
    """Systems of the test matrix for one event."""
    return _evaluate(
        _matrix_expression(),
        **{
            "github.event_name": event_name,
            "github.event.repository.private": private,
            "inputs.include_macos": include_macos,
        },
    )


def _concurrency(event_name: str, pr_number: int | None = None, run_id: int = 1) -> tuple[str, bool]:
    """Concurrency group and cancel-in-progress of ci.yml for one event."""
    context = {
        "github.workflow": "CI",
        "github.event_name": event_name,
        "github.event.pull_request.number": pr_number,
        "github.run_id": run_id,
    }
    # str(True) is "True" here; GitHub renders "true". The string never leaves the test.
    return _template(_value("group"), **context), _template(_value("cancel-in-progress"), **context) == "True"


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


def test_a_new_push_to_a_pull_request_cancels_its_previous_run():
    group, cancel = _concurrency("pull_request", pr_number=12)
    assert cancel
    assert group == _concurrency("pull_request", pr_number=12, run_id=2)[0]  # same pull request
    assert group != _concurrency("pull_request", pr_number=13)[0]  # another pull request


@pytest.mark.parametrize("event_name", ["push", "workflow_dispatch"])
def test_runs_on_main_and_manual_runs_are_never_cancelled(event_name):
    # A shared group keeps a single pending run and drops the older pending ones even without
    # cancel-in-progress, so outside pull requests every run gets a group of its own.
    group, cancel = _concurrency(event_name, run_id=1)
    assert not cancel
    assert group != _concurrency(event_name, run_id=2)[0]
