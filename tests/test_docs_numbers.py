"""G2 beyond claims.md and the READMEs: the numbers of docs/ that can drift are tied to their source.

- experiment_plan.md: the pre-registered thresholds equal the constants the verdicts use, and
  the results quoted in its change log equal the result files (through src.claims).
- Management prose: the current order of the schedule and the R6 note follow tasks.csv.
- quality_gates.md and traceability.md: every number comes from a fact.
- Every relative link of the READMEs and of docs/ points to a file that exists.

Dates of past decisions in the change log and in the management prose are records of when
something was decided, not results; they are left as written.
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import pytest

from src import claims, forecast, management, qaoa

ROOT = Path(__file__).resolve().parents[1]
PLAN = (ROOT / "docs" / "experiment_plan.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def facts() -> dict[str, str]:
    return claims.facts()


# --- experiment_plan.md ----------------------------------------------------------------------


def _pct(fraction: float) -> str:
    return claims.pct(fraction, 0)


def test_pre_registered_thresholds_equal_the_constants_of_the_verdicts():
    ideal_target = qaoa.IDEAL_SUCCESS_MULTIPLE * qaoa.UNIFORM_P_OPTIMUM
    expected = [
        f"MAE ≤ {_pct(forecast.SUCCESS_MAE_RATIO)}",
        f"between {_pct(forecast.SUCCESS_MAE_RATIO)} and {_pct(forecast.FAILURE_MAE_RATIO)}",
        f"MAE above {_pct(forecast.FAILURE_MAE_RATIO)}",
        f"at least {forecast.SUCCESS_BA_GAIN:.2f} above",
        f"≥ {qaoa.IDEAL_SUCCESS_MULTIPLE:g} × uniform (≥ {claims.pct(ideal_target)})",
        f"at least {qaoa.IDEAL_MIN_OPTIMUM_HITS} of {qaoa.N_IDEAL_BOOKS} books",
        f"≥ {qaoa.NOISY_SUCCESS_MULTIPLE:g} × uniform",
        f"at least {_pct(qaoa.NOISY_MIN_FRACTION_OF_IDEAL)} of the ideal",
        f"{claims.num(qaoa.SHOTS, 0)} shots",
        f"{claims.pct(qaoa.UNIFORM_P_OPTIMUM, 2)} for random",
    ]
    for text in expected:
        assert text in PLAN, text


def test_results_quoted_in_the_change_log_equal_the_result_files(facts):
    expected = [
        f"{facts['first_run_median_p_optimum']} against {claims.pct(qaoa.UNIFORM_P_OPTIMUM, 2)} uniform",
        f"{facts['first_run_optimum_hits']} books",
        f"{facts['ideal_median_p_optimum']} against {facts['uniform_p_optimum']} uniform",
        f"{facts['ideal_optimum_hits']} books",
        f"{facts['qaoa_mean_blocks']} blocks for QAOA against {facts['uniform_mean_blocks']}",
        f"more than {facts['qaoa_max_decision_blocks'].replace(' of ', ' of the ')} blocks",
    ]
    for text in expected:
        assert text in PLAN, text


# --- Management prose ------------------------------------------------------------------------


def _by_code() -> dict[str, management.Record]:
    return {r.code: r for r in management.load_records()}


def test_current_order_in_the_schedule_follows_tasks_csv():
    text = (ROOT / "docs" / "management" / "schedule.md").read_text(encoding="utf-8")
    # The order of the last steps lives in the latest re-plan paragraph; the day of the plan
    # (as_of) may be a later close, which has a paragraph of its own (next test).
    replans = {
        dt.date.fromisoformat(p.split()[2].rstrip(".")): p for p in text.split("\n\n") if p.startswith("Re-plan of ")
    }
    # One paragraph per re-plan of the last steps (see tests/test_management.py), none after the plan.
    assert set(replans) == {dt.date(2026, 12, 2), dt.date(2026, 12, 4)}
    assert max(replans) <= management.plan_as_of()
    paragraph = replans[max(replans)]
    records = _by_code()
    for code in ("QS-11", "QS-12", "QS-14", "QS-15", "QS-16"):
        r = records[code]
        span = r.planned_start.isoformat() if r.planned_start == r.planned_end else None
        dates = [span] if span else [f"{r.planned_start.isoformat()} to {r.planned_end.isoformat()}"]
        assert any(d in paragraph for d in dates), code


def test_close_paragraph_of_the_schedule_follows_tasks_csv():
    # With nothing left open, the day of the plan is the close of the project; its paragraph names
    # the last task (QS-20) with the dates of tasks.csv.
    text = (ROOT / "docs" / "management" / "schedule.md").read_text(encoding="utf-8")
    as_of = management.plan_as_of().isoformat()
    paragraph = next(p for p in text.split("\n\n") if p.startswith(f"Close of {as_of}."))
    qs20 = _by_code()["QS-20"]
    assert "QS-20" in paragraph and qs20.planned_end.isoformat() in paragraph
    assert qs20.planned_end.isoformat() == as_of


def test_r6_note_gives_the_score_of_tasks_csv():
    r6 = _by_code()["R6"]
    text = (ROOT / "docs" / "management" / "gut_matrix.md").read_text(encoding="utf-8")
    assert f"the scores stay at {r6.gravity * r6.urgency * r6.tendency}." in text


# --- Quality documents and links -------------------------------------------------------------


@pytest.mark.parametrize("name", ["quality_gates.md", "traceability.md"])
def test_quality_documents_take_every_number_from_a_fact(facts, name):
    text = (ROOT / "docs" / name).read_text(encoding="utf-8")
    assert claims.numbers_not_from_facts(text, facts) == []


DOCUMENTS = [ROOT / "README.md", ROOT / "README.en.md", *sorted((ROOT / "docs").rglob("*.md"))]


@pytest.mark.parametrize("path", DOCUMENTS, ids=lambda p: str(p.relative_to(ROOT)))
def test_every_relative_link_points_to_a_file_that_exists(path):
    text = path.read_text(encoding="utf-8")
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        if re.match(r"[a-z]+:", target) or target.startswith("#"):
            continue
        assert (path.parent / target.split("#")[0]).exists(), target


def test_every_traceability_row_names_existing_files_and_tests():
    text = (ROOT / "docs" / "traceability.md").read_text(encoding="utf-8")
    rows = [line for line in text.splitlines() if line.startswith("| ") and not line.startswith("| Decision")]
    assert len(rows) >= 20
    for row in rows:
        decision, where, evidence = row.strip("| ").split(" | ")
        tests = re.findall(r"`(tests/[\w/]+\.py)::(\w+)`", evidence)
        assert tests or ".github/workflows/ci.yml" in evidence, decision
        for path, name in tests:
            assert re.search(rf"^def {name}\(", (ROOT / path).read_text(encoding="utf-8"), re.M), name
        for path in re.findall(r"`([\w./-]+)`", where + " " + evidence):
            if "/" in path or "." in path:  # a file or a folder, not a rule code such as `D`
                assert (ROOT / path).exists(), path
