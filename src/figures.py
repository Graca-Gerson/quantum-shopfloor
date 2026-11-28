"""What each figure shows, extracted from the result files (scripts/make_figures.py draws it).

Keeping the extraction here, apart from the drawing, lets the tests tie every plotted number to
its source file. Nothing is typed by hand: the only value computed rather than read is the
number of two-qubit couplings of the showcase Hamiltonian, counted from the formulation.

The figures are:

1. forecast: the AI against the registered lead time (MAE and balanced accuracy);
2. qaoa_vs_random: QAOA at p = 1 against random guessing (P(optimum), P(feasible)), 20 books;
3. hit_rate: how often each method finds the optimum (rules on 200 books, QAOA on 20);
4. circuit_cost: two-qubit gates before routing and on the fake Heron backend;
5. angle_defect: the first ideal run and the corrected, official one.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from src import forecast, order_book, qaoa, qubo

ROOT = Path(__file__).resolve().parents[1]
FIRST_RUN_PATH = "results/qaoa_ideal_first_run.json"  # exact copy of the first ideal run (commit 6979d34)
RULE_KEYS = ("greedy_value_per_block", "highest_risk", "earliest_due_date")


def _read(name: str) -> dict:
    return json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf-8"))


def forecast_data() -> dict:
    """Test-set errors of the chosen model, the linear model and the registered lead time.

    Returns
    -------
    dict
        ``chosen_model``, ``model_mae``, ``linear_mae``, ``registered_mae`` (days) and
        ``model_ba``, ``linear_ba``, ``registered_ba`` (balanced accuracy of "late"), and
        ``test_share`` (the last share of orders in time, held out for the test).
    """
    metrics = _read("forecast_metrics")
    test = metrics["test_metrics"]
    return {
        "chosen_model": metrics["chosen_model"],
        "model_mae": test["gradient_boosting"]["mae_days"],
        "linear_mae": test["linear_regression"]["mae_days"],
        "registered_mae": test["registered_lead_time"]["mae_days"],
        "model_ba": test["gradient_boosting"]["balanced_accuracy_late"],
        "linear_ba": test["linear_regression"]["balanced_accuracy_late"],
        "registered_ba": test["registered_lead_time"]["balanced_accuracy_late"],
        "test_share": 1.0 - forecast.TRAIN_SHARE - forecast.VALIDATION_SHARE,
    }


def qaoa_vs_random_data() -> dict:
    """Per-book P(optimum) and P(feasible) of the official ideal run at p = 1, and the uniform baseline.

    Returns
    -------
    dict
        Lists over the 20 books (``p_optimum``, ``p_feasible``, ``uniform_p_feasible``), the
        medians reported in the results, ``uniform_p_optimum``, ``n_books``, ``chosen_p`` and
        ``n_orders`` (decisions per book, so chance is one in 2^n_orders). How QAOA fits the
        overtime, from ``results/demo_plan.json`` (derived and tested in :mod:`src.demo`):
        ``median_mean_blocks`` (blocks a sample asks for, median over the books),
        ``uniform_median_mean_blocks`` (the same for random guessing), ``max_decision_blocks``
        (most blocks any book's decision uses) and ``capacity_blocks``.
    """
    ideal, plan = _read("qaoa_ideal"), _read("demo_plan")
    p1 = [b["by_p"]["1"] for b in ideal["books"]]
    summary = ideal["summary_by_p"]["1"]
    return {
        "p_optimum": [m["p_optimum"] for m in p1],
        "p_feasible": [m["p_feasible"] for m in p1],
        "uniform_p_feasible": [b["uniform"]["p_feasible"] for b in ideal["books"]],
        "uniform_p_optimum": ideal["uniform_p_optimum"],
        "median_p_optimum": summary["median_p_optimum"],
        "median_p_feasible": summary["median_p_feasible"],
        "median_uniform_p_feasible": ideal["median_uniform_p_feasible"],
        "n_books": ideal["n_books"],
        "chosen_p": ideal["chosen_p"],
        "n_orders": order_book.N_ORDERS_IN_BOOK,
        "median_mean_blocks": plan["summary"]["qaoa_median_mean_blocks"],
        "uniform_median_mean_blocks": plan["summary"]["uniform_median_mean_blocks"],
        "max_decision_blocks": plan["summary"]["qaoa_max_decision_blocks"],
        "capacity_blocks": plan["capacity_blocks"],
    }


def hit_rate_data() -> list[dict]:
    """How often each method's plan equals the optimum, and how much value it loses on average.

    Returns
    -------
    list of dict
        ``key``, ``hit_rate``, ``mean_gap_pct`` and ``n_books`` for the three rules (whole batch)
        and for the QAOA decision at the chosen depth (the sub-batch it was run on; its entry also
        carries ``p``).
    """
    batch, ideal = _read("order_book_batch"), _read("qaoa_ideal")
    out = [
        {
            "key": key,
            "hit_rate": 1.0 - batch["rules"][key]["miss_rate"],
            "mean_gap_pct": batch["rules"][key]["mean_gap_pct"],
            "n_books": batch["n_books"],
        }
        for key in RULE_KEYS
    ]
    p1 = [b["by_p"]["1"] for b in ideal["books"]]
    out.append(
        {
            "key": "qaoa_ideal_p1",
            "hit_rate": sum(m["decision_is_optimum"] for m in p1) / len(p1),
            "mean_gap_pct": statistics.mean(100.0 * (1.0 - m["decision_ratio"]) for m in p1),
            "n_books": len(p1),
            "p": ideal["chosen_p"],
        }
    )
    return out


def circuit_data() -> dict:
    """Two-qubit cost of the QAOA circuit: before routing and on the fake Heron backend.

    Returns
    -------
    dict
        ``couplings`` (ZZ terms of the showcase Hamiltonian), ``logical_two_qubit_gates_p1``
        (two CZ per RZZ, all-to-all, p = 1), the transpiled ``two_qubit_gates_p1`` and
        ``depth_p1``, the CVaR circuit's ``cvar_p``, ``cvar_two_qubit_gates`` and ``cvar_depth``,
        and ``fake_backend``.

    Notes
    -----
    The capacity penalty ``(sum_i w_i x_i - C)^2`` multiplies every pair of variables, so the
    Hamiltonian couples all 11 qubits pairwise (55 couplings). A heavy-hex chip only couples
    neighbours, and the router adds SWAPs: that is the gap between the two numbers.
    """
    noisy, cvar = _read("qaoa_noisy"), _read("qaoa_cvar_noisy")
    showcase = next(b for b in noisy["books"] if b["showcase"])
    showcase_cvar = next(b for b in cvar["books"] if b["showcase"])
    index = _read("order_book_batch")["showcase"]["index"]
    book = order_book.sample_books(order_book.build_context(), n_books=index + 1)[index]
    problem = qaoa.prepare(qubo.from_book(book))
    couplings = sum(1 for label in problem.cost_operator.paulis.to_labels() if label.count("Z") == 2)
    return {
        "couplings": couplings,
        "logical_two_qubit_gates_p1": 2 * couplings,
        "two_qubit_gates_p1": showcase["circuit"]["two_qubit_gates"],
        "depth_p1": showcase["circuit"]["depth"],
        "cvar_p": cvar["p"],
        "cvar_two_qubit_gates": showcase_cvar["circuit"]["two_qubit_gates"],
        "cvar_depth": showcase_cvar["circuit"]["depth"],
        "fake_backend": noisy["fake_backend"],
        "n_qubits": problem.n_qubits,
        "p": noisy["p"],
        "optimization_level": noisy["optimization_level"],
    }


def _run_summary(run: dict) -> dict:
    energies = [[b["by_p"][str(p)]["expected_energy"] for p in qaoa.P_VALUES] for b in run["books"]]
    # Depth p + 1 contains depth p (a zero layer), so the best energy can only fall with p; a rise
    # means the angle search failed. Counting the books where it rises is the test that found it.
    non_monotone = sum(1 for e in energies if any(b > a + 1e-9 for a, b in zip(e, e[1:], strict=False)))
    return {
        "energies": energies,
        "non_monotone": non_monotone,
        "median_p_optimum": run["summary_by_p"]["1"]["median_p_optimum"],
        "optimum_hits": run["summary_by_p"]["1"]["optimum_hits"],
        "verdict": run["verdict"],
        "uniform_p_optimum": run["uniform_p_optimum"],
    }


def defect_data() -> dict:
    """Summarise the first ideal run and the corrected one; the corrected one is official.

    Returns
    -------
    dict
        ``before`` and ``after``, each with per-book best energies for p = 1, 2, 3, the number
        of books whose energy rises with p, the median P(optimum) at p = 1, the optimum hits and
        the verdict and the chance baseline; ``official`` names the run the project reports
        (``"after"``), and ``p_values`` the depths compared.
    """
    first = json.loads((ROOT / FIRST_RUN_PATH).read_text(encoding="utf-8"))
    return {
        "before": _run_summary(first),
        "after": _run_summary(_read("qaoa_ideal")),
        "official": "after",
        "p_values": list(qaoa.P_VALUES),
    }
