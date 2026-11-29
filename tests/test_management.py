"""Tests of the management documents: tasks.csv as the single source, and the generated blocks."""

from __future__ import annotations

import datetime as dt

import pytest

from src import management

# Expected counts of each kind of record (19 tasks, 5 deliverables, 6 risks).
EXPECTED_KINDS = {"task": 19, "deliverable": 5, "risk": 6}


@pytest.fixture(scope="module")
def records() -> list[management.Record]:
    return management.load_records()


def _by_code(records: list[management.Record]) -> dict[str, management.Record]:
    return {r.code: r for r in records}


# ---------------------------------------------------------------- tasks.csv as data


def test_csv_has_the_expected_number_of_each_kind(records):
    counts = {kind: sum(r.kind == kind for r in records) for kind in EXPECTED_KINDS}
    assert counts == EXPECTED_KINDS


def test_codes_are_unique(records):
    codes = [r.code for r in records]
    assert len(codes) == len(set(codes))


def test_task_codes_run_from_qs01_to_qs19(records):
    tasks = sorted(r.code for r in records if r.kind == "task")
    assert tasks == [f"QS-{i:02d}" for i in range(1, 20)]


def test_shipped_csv_passes_validation(records):
    management.validate(records)


def test_baseline_dates_equal_planned_dates(records):
    # Decision of 27/11: the Planner keeps the original dates as the baseline; nothing was re-planned.
    for r in records:
        assert (r.baseline_start, r.baseline_end) == (r.planned_start, r.planned_end), r.code


def test_r2_is_recorded_as_materialized_and_closed(records):
    r2 = _by_code(records)["R2"]
    assert r2.status == "closed"
    assert "materialized" in r2.title.lower()


def test_r5_is_the_ai_assistant_session_quota(records):
    assert "AI assistant session quota" in _by_code(records)["R5"].title


def test_gut_scores_exist_only_on_risks(records):
    for r in records:
        scores = (r.gravity, r.urgency, r.tendency)
        if r.kind == "risk":
            assert all(isinstance(s, int) and 1 <= s <= 5 for s in scores), r.code
        else:
            assert scores == (None, None, None), r.code


def test_recording_kit_stays_before_the_real_hardware_run(records):
    # Order of 29/11: PR 5 -> QS-13 (01/12) -> S2 (QS-14, 02-03/12) -> QS-15/16 (04-06/12).
    by = _by_code(records)
    assert (by["QS-13"].planned_start, by["QS-13"].planned_end) == (dt.date(2026, 12, 1), dt.date(2026, 12, 1))
    assert (by["QS-14"].planned_start, by["QS-14"].planned_end) == (dt.date(2026, 12, 2), dt.date(2026, 12, 3))
    assert by["QS-12"].planned_end <= by["QS-13"].planned_start < by["QS-14"].planned_start
    assert by["QS-14"].planned_end < by["QS-15"].planned_start
    assert by["QS-16"].planned_end == dt.date(2026, 12, 6)


def test_management_tasks_close_with_this_pull_request(records):
    # The CSV records the state after the merge of PR 4 (the PR body closes QS-17..19).
    by = _by_code(records)
    assert [by[c].status for c in ("QS-17", "QS-18", "QS-19", "E5")] == ["done"] * 4


# ---------------------------------------------------------------- validation rejects bad rows


def _replace(record: management.Record, **changes) -> management.Record:
    import dataclasses

    return dataclasses.replace(record, **changes)


@pytest.mark.parametrize(
    ("code", "changes", "message"),
    [
        ("QS-01", {"status": "concluida"}, "status"),
        ("QS-01", {"priority": "urgent"}, "priority"),
        ("QS-01", {"workstream": "quantico"}, "workstream"),
        ("QS-01", {"planned_end": dt.date(2026, 11, 1)}, "before"),
        ("R1", {"gravity": 6}, "gravity"),
        ("R1", {"probability": None}, "probability"),
        ("QS-02", {"gravity": 3}, "gravity"),
        ("E1", {"status": "open"}, "status"),
    ],
)
def test_validation_rejects_a_bad_value(records, code, changes, message):
    bad = [_replace(r, **changes) if r.code == code else r for r in records]
    with pytest.raises(ValueError, match=message):
        management.validate(bad)


def test_validation_rejects_duplicate_codes(records):
    with pytest.raises(ValueError, match="duplicate"):
        management.validate([*records, records[0]])
