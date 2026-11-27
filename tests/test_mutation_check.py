"""Keeps the mutation check (quality gate G5) in step with the formulation source.

Running the mutations takes about a minute, so CI does not rerun them. These checks are cheap:
every mutation must still apply to the current source, and the saved report must cover every
mutation with all of them killed.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("mutation_check", ROOT / "scripts" / "mutation_check.py")
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolve annotations through sys.modules, so register the module first.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_at_least_ten_mutations_each_applying_exactly_once() -> None:
    script = _script()
    source = (ROOT / script.TARGET).read_text(encoding="utf-8")
    assert len(script.MUTATIONS) >= 10
    assert len({m.key for m in script.MUTATIONS}) == len(script.MUTATIONS)
    for m in script.MUTATIONS:
        assert source.count(m.old) == 1, f"{m.key} no longer applies to {script.TARGET}"


def test_saved_report_covers_every_mutation_and_all_were_killed() -> None:
    script = _script()
    report = json.loads((ROOT / "results" / "mutation_check.json").read_text(encoding="utf-8"))
    assert [r["key"] for r in report["mutations"]] == [m.key for m in script.MUTATIONS]
    assert report["summary"]["survived"] == 0
    assert all(r["killed"] and r["failing_tests"] for r in report["mutations"])
