"""The real-run results kept in the repository: only allowed fields, and consistent with each other."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tests import hardware_allowlist as allow

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


@pytest.fixture(scope="module")
def record() -> dict:
    return json.loads((RESULTS / "hardware_jobs.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def report() -> dict:
    return json.loads((RESULTS / "hardware_run.json").read_text(encoding="utf-8"))


def test_job_record_has_only_allowed_fields(record):
    assert allow.unexpected(record, allow.JOB_RECORD) == set()


def test_report_has_only_allowed_fields(report):
    assert allow.unexpected(report, allow.REPORT) == set()


@pytest.mark.parametrize(
    ("where", "path"),
    [("record", ["instance"]), ("record", ["backend_candidates", "ibm_kingston", "crn"]), ("report", ["account"])],
)
def test_a_field_outside_the_list_is_caught(record, report, where, path):
    planted = copy.deepcopy(record if where == "record" else report)
    node = planted
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = "planted"
    allowed = allow.JOB_RECORD if where == "record" else allow.REPORT
    assert allow.unexpected(planted, allowed) == {"/".join(path)}


def test_record_and_report_describe_the_same_run(record, report):
    assert record["mode"] == report["mode"] == "hardware"
    assert record["backend"] == report["backend"] == "ibm_kingston"
    assert record["jobs"] == {run["setting"]: run["job_id"] for run in report["runs"]}
    assert record["submitted_utc"] == report["submitted_utc"]
    assert record["backend_candidates"] == report["backend_candidates"]
    for run in report["runs"]:
        assert [b["index"] for b in run["books"]] == record["book_indices"]
        assert [b["circuit"] for b in run["books"]] == [
            {k: c[k] for k in ("depth", "initial_layout", "two_qubit_gates")} for c in record["circuits"]
        ]
        assert all(sum(b["counts"].values()) == record["shots"] for b in run["books"])


def test_quota_estimate_matches_the_usage_file(record):
    usage = json.loads((RESULTS / "hardware_usage.json").read_text(encoding="utf-8"))
    assert usage["estimated_quantum_seconds"] == record["estimated_quantum_seconds"]
