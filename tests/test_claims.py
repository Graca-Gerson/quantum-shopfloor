"""docs/claims.md: every number in it comes from results/ or from a constant, through src.claims.

The hardware numbers are recomputed here from the raw counts, independently of the values the
script saved, so a drift between the counts, the saved metrics and the document is caught.
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src import claims, demo, order_book, qaoa, qubo

ROOT = Path(__file__).resolve().parents[1]
CLAIMS = ROOT / "docs" / "claims.md"


def _json(name: str) -> dict:
    return json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def facts() -> dict[str, str]:
    return claims.facts()


@pytest.fixture(scope="module")
def showcase_problem():
    book = order_book.sample_books(order_book.build_context(), n_books=demo.load_plan()["book_index"] + 1)[-1]
    return book, qaoa.prepare(qubo.from_book(book))


# --- Formatting ------------------------------------------------------------------------------


def test_formats_follow_the_language():
    assert claims.pct(0.0052490234375, 3) == "0.525 %"
    assert claims.pct(0.0052490234375, 3, lang="pt") == "0,525 %"
    assert claims.num(4096, 0) == "4,096" and claims.num(4096, 0, lang="pt") == "4.096"
    assert claims.num(5.4849, 2, lang="pt") == "5,48"


# --- Hardware, from the raw counts -----------------------------------------------------------


def test_hardware_medians_match_the_counts(showcase_problem):
    run = _json("hardware_run")
    summary = claims.hardware_summary()
    books = order_book.sample_books(order_book.build_context(), n_books=qaoa.N_IDEAL_BOOKS)
    for entry in run["runs"]:
        p_opt, p_feas, hits = [], [], 0
        for b in entry["books"]:
            problem = qaoa.prepare(qubo.from_book(books[b["index"]]))
            marg = qaoa.decision_marginals(problem, qaoa.counts_to_probabilities(b["counts"], problem.n_qubits))
            p_opt.append(marg[problem.optimum_index])
            p_feas.append(marg[problem.feasible].sum())
            hits += b["decision_is_optimum"]
        got = summary["runs"][entry["setting"]]
        assert got["median_p_optimum"] == pytest.approx(statistics.median(p_opt), abs=1e-12)
        assert got["median_p_feasible"] == pytest.approx(statistics.median(p_feas), abs=1e-12)
        assert got["optimum_hits"] == hits == 0
        assert got["verdict"] == entry["verdict"] == "failure"
        assert got["median_p_optimum"] <= qaoa.UNIFORM_P_OPTIMUM  # the failure row of the rule
    assert summary["n_books"] == 6 and summary["shots"] == qaoa.SHOTS


def test_hardware_references_use_the_same_books():
    summary = claims.hardware_summary()
    ideal = {b["index"]: b for b in _json("qaoa_ideal")["books"]}
    noisy = _json("qaoa_noisy")
    indices = [b["index"] for b in _json("hardware_run")["runs"][0]["books"]]
    assert sorted(indices) == sorted(b["index"] for b in noisy["books"])
    ref = summary["reference"]
    assert ref["ideal_median_p_optimum"] == statistics.median(ideal[i]["by_p"]["1"]["p_optimum"] for i in indices)
    assert ref["uniform_median_p_feasible"] == statistics.median(ideal[i]["uniform"]["p_feasible"] for i in indices)
    assert ref["noisy_median_p_optimum"] == noisy["median_p_optimum"]
    assert summary["two_qubit_gates"] == [194]
    assert summary["depth_range"] == (300, 306)


def test_showcase_on_hardware_is_a_near_tie_and_feasible_samples_lose_to_random(showcase_problem):
    book, problem = showcase_problem
    show = claims.hardware_showcase()
    random_loss = demo.random_plan(book)["expected_loss"]
    assert show["random_loss"] == pytest.approx(random_loss)
    for setting, entry in show["runs"].items():
        counts = entry["decision_counts"]
        assert counts[0] > counts[1]  # the decision is the most frequent feasible allocation...
        assert counts[0] - counts[1] < 2 * np.sqrt(counts[0])  # ...by less than two standard errors
        assert entry["decision_loss"] < random_loss  # looks good,
        assert entry["feasible_sample_loss"] > random_loss  # but sampling QAOA loses to random, setting
        assert entry["p_optimum"] < qaoa.UNIFORM_P_OPTIMUM, setting


def test_ideal_feasible_samples_lose_to_random_in_every_book():
    rows = claims.ideal_feasible_sample_losses()
    assert len(rows) == qaoa.N_IDEAL_BOOKS
    assert all(r["qaoa"] > r["random"] for r in rows)
    showcase = next(r for r in rows if r["index"] == demo.load_plan()["book_index"])
    assert round(showcase["qaoa"], 2) == 5.65 and round(showcase["random"], 2) == 5.48


def test_feasible_sample_loss_is_the_weighted_mean_over_feasible_allocations(showcase_problem):
    book, problem = showcase_problem
    marg = np.zeros(2**problem.model.n_decision)
    optimum, other = problem.optimum_index, 0  # 0 = no overtime, always feasible
    marg[[optimum, other]] = [0.25, 0.75]
    marg[int(np.flatnonzero(~problem.feasible)[0])] = 5.0  # an infeasible allocation is ignored
    expected = 0.25 * demo.expected_loss(book, problem.optimum) + 0.75 * demo.expected_loss(book, [0] * 7)
    assert claims.feasible_sample_loss(book, problem, marg) == pytest.approx(expected)


# --- The document ----------------------------------------------------------------------------


def test_every_number_in_claims_comes_from_a_fact(facts):
    text = CLAIMS.read_text(encoding="utf-8")
    assert claims.numbers_not_from_facts(text, facts) == []


@pytest.mark.parametrize("seed", ["0", "1", "2", "5", "6"])
def test_the_check_does_not_depend_on_the_hash_seed(seed):
    # Two facts of the same length overlap in "20 of 20 books"; set order changes with the seed.
    code = (
        "from src import claims; "
        "print(claims.numbers_not_from_facts('in 20 of 20 books', {'a': '20 of 20', 'b': '20 books'}))"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env={**os.environ, "PYTHONHASHSEED": seed},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.stdout.strip() == "[]", done.stderr


def test_a_fact_is_never_removed_from_inside_a_larger_number():
    assert claims.numbers_not_from_facts("P(feasible) 0.882 and 0.88.", {"a": "0.88"}) == ["0.882"]
    assert claims.numbers_not_from_facts("in 120 books and 3.0.781 %", {"a": "20 books", "b": "0.781 %"}) == [
        "120",
        "3.0.781",
    ]


def test_the_check_catches_a_typed_number(facts):
    assert claims.numbers_not_from_facts("median P(optimum) 0.526 % against 0.781 %", facts) == ["0.526"]
    assert claims.numbers_not_from_facts("ran on 2026-12-05", facts) != []


REQUIRED = [
    # Pre-registered results.
    "hw_none_median_p_optimum",
    "hw_dd_median_p_optimum",
    "uniform_p_optimum",
    "hw_none_median_p_feasible",
    "hw_uniform_median_p_feasible",
    "ideal_median_p_optimum",
    "ideal_optimum_hits",
    "noisy_median_p_optimum",
    "hw_ideal_median_p_optimum",
    "hw_two_qubit_gates",
    "hw_depth_range",
    "mae_chosen",
    "mae_registered",
    "ba_registered",
    "greedy_hit_rate",
    "greedy_mean_gap",
    "edd_miss_rate",
    # Exploratory, after the verdicts.
    "hw_showcase_decision_loss",
    "showcase_random_loss",
    "hw_none_showcase_counts",
    "hw_none_feasible_sample_loss",
    "hw_dd_feasible_sample_loss",
    "ideal_feasible_sample_books",
    "ideal_showcase_feasible_sample_loss",
    "ideal_showcase_p_optimum",
    "hw_job_none",
    "hw_job_dd",
]


@pytest.mark.parametrize("name", REQUIRED)
def test_claims_states_the_required_number(facts, name):
    assert facts[name] in CLAIMS.read_text(encoding="utf-8"), name


@pytest.mark.parametrize(
    "phrase",
    [
        "no quantum advantage",
        "learns the rule, not the quality",
        "never flags a delay",
        "Built with the help of AI assistants; problem framing, decisions and review by the author.",
        "Exploratory",
        "Measured result",
        "Hypothesis",
        "Opinion",
    ],
)
def test_claims_keeps_the_mandatory_statements(phrase):
    assert phrase in CLAIMS.read_text(encoding="utf-8")


def test_forecast_facts_follow_the_model_the_pipeline_chose(monkeypatch):
    metrics = _json("forecast_metrics")
    chosen = metrics["chosen_model"]
    assert claims.facts()["mae_chosen"] == f"{claims.num(metrics['test_metrics'][chosen]['mae_days'])} days"
    # If the pipeline had chosen the other model, the facts would follow it, not a list position.
    swapped = {
        **metrics,
        "chosen_model": next(m for m in metrics["test_metrics"] if m not in (chosen, "registered_lead_time")),
    }
    real_read = claims._read
    monkeypatch.setattr(claims, "_read", lambda name: swapped if name == "forecast_metrics" else real_read(name))
    other = swapped["chosen_model"]
    assert claims.facts()["ba_chosen"] == claims.num(metrics["test_metrics"][other]["balanced_accuracy_late"])


def test_quota_use_is_also_given_in_seconds(facts):
    usage = _json("hardware_usage")
    assert facts["hw_used_s"] == f"{usage['used_ru'] * usage['seconds_per_ru']:.0f} s"


def test_uniform_draw_among_the_plans_that_fit_is_a_stricter_baseline(facts):
    n_fitting = demo.load_plan()["plans"]["random"]["n_fitting"]
    assert facts["showcase_feasible_uniform"] == claims.pct(1 / n_fitting, 2)
    assert 1 / n_fitting > qaoa.UNIFORM_P_OPTIMUM
