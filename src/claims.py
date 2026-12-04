"""Numbers behind docs/claims.md and the READMEs, recomputed from results/ and from constants.

Every number the public texts state is produced here, by name, already formatted. The tests
remove these strings from a document and fail if any number is left: a number typed by hand
cannot survive, and a changed result changes the text the test expects.

Tolerance: the only difference allowed between a result file and a text is the rounding stated
by each fact (the digits passed to :func:`pct` or :func:`num`).

Exploratory measures (``hardware_showcase``, ``ideal_feasible_sample_losses``) were computed
after the pre-registered verdicts and do not change them.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from functools import cache
from pathlib import Path

import numpy as np

from src import data, demo, forecast, order_book, qaoa, qubo

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SEPARATORS = {"en": (".", ","), "pt": (",", ".")}  # (decimal, thousands)


def _read(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


# --- Formatting ------------------------------------------------------------------------------


def num(value: float, digits: int = 2, lang: str = "en") -> str:
    """Format a number with the decimal and thousands separators of the language.

    Parameters
    ----------
    value : float
        The number.
    digits : int, optional
        Digits after the decimal separator.
    lang : {"en", "pt"}, optional
        ``"en"``: ``4,096`` and ``5.48``; ``"pt"``: ``4.096`` and ``5,48``.

    Returns
    -------
    str
        The formatted number.
    """
    decimal, thousands = SEPARATORS[lang]
    text = f"{value:,.{digits}f}"
    return text.replace(",", "\0").replace(".", decimal).replace("\0", thousands)


def pct(fraction: float, digits: int = 1, lang: str = "en") -> str:
    """Format a fraction as a percentage with a space before the sign (``0.525 %``).

    Parameters
    ----------
    fraction : float
        Value between 0 and 1.
    digits : int, optional
        Digits after the decimal separator.
    lang : {"en", "pt"}, optional
        Language of the separators.

    Returns
    -------
    str
        The percentage.
    """
    return f"{num(100 * fraction, digits, lang)} %"


# --- Hardware run ----------------------------------------------------------------------------


@cache
def _books(n_books: int) -> tuple[order_book.Book, ...]:
    return tuple(order_book.sample_books(order_book.build_context(), n_books=n_books))


def hardware_summary() -> dict:
    """Summarize the real run of results/hardware_run.json next to the other layers.

    Returns
    -------
    dict
        ``backend``, ``date``, ``shots``, ``n_books``; ``runs`` (by mitigation setting: job ID,
        verdict, medians of P(optimum), P(feasible) and fraction of the ideal, optimum hits);
        ``reference`` (medians over the same books: uniform P(feasible), ideal P(optimum) and
        P(feasible), noisy-simulator P(optimum) and P(feasible)); ``two_qubit_gates`` (the
        distinct counts of the transpiled circuits) and ``depth_range`` (min, max).

    Raises
    ------
    ValueError
        If the hardware books are not the noisy-layer books: the comparison would be unpaired.
    """
    hw = _read("hardware_run")
    ideal = {b["index"]: b for b in _read("qaoa_ideal")["books"]}
    noisy = _read("qaoa_noisy")
    depth = str(hw["p"])
    indices = [b["index"] for b in hw["runs"][0]["books"]]
    if sorted(indices) != sorted(b["index"] for b in noisy["books"]):
        raise ValueError("hardware and noisy-layer books differ")

    runs = {}
    for run in hw["runs"]:
        books = run["books"]
        runs[run["setting"]] = {
            "job_id": run["job_id"],
            "verdict": run["verdict"],
            "median_p_optimum": statistics.median(b["p_optimum"] for b in books),
            "median_p_feasible": statistics.median(b["p_feasible"] for b in books),
            "median_fraction_of_ideal": statistics.median(b["fraction_of_ideal"] for b in books),
            "optimum_hits": sum(bool(b["decision_is_optimum"]) for b in books),
        }
    circuits = [b["circuit"] for run in hw["runs"] for b in run["books"]]
    return {
        "backend": hw["backend"],
        "date": hw["submitted_utc"][:10],
        "shots": hw["shots"],
        "n_books": len(indices),
        "runs": runs,
        "reference": {
            "uniform_median_p_feasible": statistics.median(ideal[i]["uniform"]["p_feasible"] for i in indices),
            "ideal_median_p_optimum": statistics.median(ideal[i]["by_p"][depth]["p_optimum"] for i in indices),
            "ideal_median_p_feasible": statistics.median(ideal[i]["by_p"][depth]["p_feasible"] for i in indices),
            "noisy_median_p_optimum": noisy["median_p_optimum"],
            "noisy_median_p_feasible": statistics.median(b["p_feasible"] for b in noisy["books"]),
        },
        "two_qubit_gates": sorted({c["two_qubit_gates"] for c in circuits}),
        "depth_range": (min(c["depth"] for c in circuits), max(c["depth"] for c in circuits)),
    }


def feasible_sample_loss(book: order_book.Book, problem: qaoa.Problem, marginal: np.ndarray) -> float:
    """Compute the expected delay cost of a plan drawn from a distribution, among the plans that fit.

    Parameters
    ----------
    book : src.order_book.Book
        The book.
    problem : src.qaoa.Problem
        The same book prepared for QAOA (gives the feasibility mask).
    marginal : numpy.ndarray
        Weight of each of the ``2**n_decision`` allocations (probabilities or counts); bit ``i``
        of the index is order ``i``.

    Returns
    -------
    float
        ``sum_d w_d * loss(d) / sum_d w_d`` over the feasible allocations ``d``, with
        ``loss`` = :func:`src.demo.expected_loss`. It models a planner who samples the QAOA
        output and discards what exceeds the overtime; :func:`src.demo.random_plan` is the same
        with equal weights.
    """
    n = problem.model.n_decision
    feasible = np.flatnonzero(problem.feasible)
    weights = np.asarray(marginal, dtype=float)[feasible]
    losses = [demo.expected_loss(book, [(int(d) >> i) & 1 for i in range(n)]) for d in feasible]
    return math.fsum(w * x for w, x in zip(weights, losses, strict=True)) / math.fsum(weights)


def hardware_showcase() -> dict:
    """Exploratory reading of the showcase book on hardware, from the raw counts.

    Returns
    -------
    dict
        ``index``, ``random_loss`` (mean over the allocations that fit) and, by mitigation
        setting, ``decision`` (most frequent feasible allocation), ``decision_loss``,
        ``decision_counts`` (counts of the first and second most frequent feasible
        allocations: how clear the decision is), ``feasible_sample_loss`` and ``p_optimum``.
    """
    hw = _read("hardware_run")
    index = demo.load_plan()["book_index"]
    book = _books(index + 1)[index]
    problem = qaoa.prepare(qubo.from_book(book))
    n = problem.model.n_decision
    runs = {}
    for run in hw["runs"]:
        entry = next(b for b in run["books"] if b["index"] == index)
        shots = sum(entry["counts"].values())
        counts = qaoa.decision_marginals(problem, qaoa.counts_to_probabilities(entry["counts"], problem.n_qubits))
        counts = np.rint(counts * shots).astype(int)
        ranked = sorted(np.flatnonzero(problem.feasible), key=lambda d: -counts[d])
        decision = [(int(ranked[0]) >> i) & 1 for i in range(n)]
        if decision != entry["decision"]:
            raise ValueError("decision recomputed from the counts differs from the saved one")
        runs[run["setting"]] = {
            "decision": decision,
            "decision_loss": demo.expected_loss(book, decision),
            "decision_counts": (int(counts[ranked[0]]), int(counts[ranked[1]])),
            "feasible_sample_loss": feasible_sample_loss(book, problem, counts),
            "p_optimum": counts[problem.optimum_index] / shots,
        }
    return {"index": index, "random_loss": demo.random_plan(book)["expected_loss"], "runs": runs}


@cache
def ideal_feasible_sample_losses() -> tuple[dict, ...]:
    """Exploratory: sample the ideal QAOA (p = 1), keep what fits, against a random fitting plan.

    Returns
    -------
    tuple of dict
        One per ideal book: ``index``, ``qaoa`` (:func:`feasible_sample_loss` with the exact
        distribution recovered from the stored angles) and ``random``.
    """
    rows = []
    for item in demo.ideal_p1_distributions():
        problem, book = item["problem"], item["book"]
        marginal = qaoa.decision_marginals(problem, item["probabilities"])
        rows.append(
            {
                "index": item["index"],
                "qaoa": feasible_sample_loss(book, problem, marginal),
                "random": demo.random_plan(book)["expected_loss"],
            }
        )
    return tuple(rows)


# --- Checking a text against the facts ------------------------------------------------------

_NUMBER = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)*(?!\w)")


def numbers_not_from_facts(text: str, facts: dict[str, str]) -> list[str]:
    """List the numbers of a text that are not part of any fact.

    Parameters
    ----------
    text : str
        The document (Markdown).
    facts : dict of str to str
        Output of :func:`facts`.

    Returns
    -------
    list of str
        The numbers left once every fact is taken out; empty when each number of the text
        comes from a fact.

    Notes
    -----
    The facts are taken out in one left-to-right scan, longest first at each position, and
    never from inside a larger number. Two facts can overlap ("20 of 20" and "20 books" in
    "20 of 20 books"); removing them one after the other in set order made the result depend
    on Python's hash seed, so it changed from one process to the next.
    """
    values = sorted(set(facts.values()), key=lambda v: (-len(v), v))
    pattern = re.compile(r"(?<![\w.,])(?:" + "|".join(map(re.escape, values)) + r")(?!\w|[.,]\d)")
    return _NUMBER.findall(pattern.sub(" ", text))


# --- Every fact, formatted -------------------------------------------------------------------


def facts(lang: str = "en") -> dict[str, str]:
    """Return every number the public texts may state, by name, formatted for the language.

    Parameters
    ----------
    lang : {"en", "pt"}, optional
        Language of the separators and of the few words that carry a number
        (``"0 of 20 books"`` / ``"0 de 20 carteiras"``).

    Returns
    -------
    dict of str to str
        Fact name to text. Small integers always carry their unit or context ("11 qubits",
        "p = 1"), so removing a fact from a text never erases an unrelated digit.
    """
    pt = lang == "pt"
    of = " de " if pt else " of "
    books_word = " carteiras" if pt else " books"

    def p(x: float, d: int = 3) -> str:
        return pct(x, d, lang)

    def n(x: float, d: int = 2) -> str:
        return num(x, d, lang)

    forecast_result = _read("forecast_metrics")
    metrics = forecast_result["test_metrics"]
    chosen = forecast_result["chosen_model"]  # chosen on validation, as the pipeline recorded it
    linear = next(m for m in forecast.MODEL_NAMES if m != chosen)
    rules = _read("order_book_batch")["rules"]
    ideal = _read("qaoa_ideal")
    ideal_p1 = ideal["summary_by_p"][str(ideal["chosen_p"])]
    first = _read("qaoa_ideal_first_run")["summary_by_p"]["1"]
    noisy = _read("qaoa_noisy")
    cvar_ideal = _read("qaoa_cvar_ideal")
    cvar_noisy = _read("qaoa_cvar_noisy")
    cvar_circuit = cvar_noisy["books"][0]["circuit"]
    cvar_ideal_p = cvar_ideal["summary_by_p"][str(cvar_ideal["chosen_p"])]
    plan = demo.load_plan()
    summary = plan["summary"]
    usage = _read("hardware_usage")
    mutation = _read("mutation_check")["summary"]
    hw = hardware_summary()
    show = hardware_showcase()
    extra = ideal_feasible_sample_losses()
    extra_show = next(r for r in extra if r["index"] == plan["book_index"])
    none, dd = hw["runs"]["none"], hw["runs"]["dd_twirling"]
    ref = hw["reference"]
    lo, hi = hw["depth_range"]

    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    python = re.search(r'python-version: "([\d.]+)"', ci).group(1)

    return {
        # Environment and names that carry a number.
        "python": f"Python {python}",
        "event": "Qiskit Fall Fest 2026",
        "n_data": f"{num(data.N_ORDERS, 0, lang)} {'ordens' if pt else 'orders'}",
        "block_hours": f"{order_book.BLOCK_HOURS} h",
        "load_knee": pct(data.LOAD_KNEE_PCT / 100, 0, lang),
        # Problem size (constants).
        "n_orders": f"{order_book.N_ORDERS_IN_BOOK} {'ordens' if pt else 'orders'}",
        "n_qubits": f"{qubo.N_QUBITS} qubits",
        # Next experiment (not run): an unbalanced penalty needs no slack bits, one qubit per order.
        "next_qubits": f"{order_book.N_ORDERS_IN_BOOK} qubits",
        "n_slack": f"{qubo.N_SLACK_BITS} {'bits de folga' if pt else 'slack bits'}",
        "capacity": f"{order_book.CAPACITY_BLOCKS} {'blocos' if pt else 'blocks'}",
        "capacity_hours": f"{order_book.CAPACITY_BLOCKS * order_book.BLOCK_HOURS} h",
        "n_batch": f"{order_book.N_BOOKS}{books_word}",
        "n_ideal": f"{qaoa.N_IDEAL_BOOKS}{books_word}",
        "n_hw": f"{hw['n_books']}{books_word}",
        "p_chosen": f"p = {ideal['chosen_p']}",
        "shots": f"{num(hw['shots'], 0, lang)} shots",
        # Forecast (test split).
        "mae_chosen": f"{n(metrics[chosen]['mae_days'])} {'dia' if pt else 'days'}",
        "mae_linear": f"{n(metrics[linear]['mae_days'])} {'dia' if pt else 'days'}",
        "mae_registered": f"{n(metrics[forecast.REFERENCE]['mae_days'])} {'dia' if pt else 'days'}",
        "mae_success_ratio": pct(forecast.SUCCESS_MAE_RATIO, 0, lang),
        "ba_chosen": n(metrics[chosen]["balanced_accuracy_late"]),
        "ba_registered": n(metrics[forecast.REFERENCE]["balanced_accuracy_late"]),
        # Planning rules on the batch.
        "greedy_hit_rate": pct(1 - rules["greedy_value_per_block"]["miss_rate"], 1, lang),
        "greedy_mean_gap": pct(rules["greedy_value_per_block"]["mean_gap_pct"] / 100, 1, lang),
        "edd_miss_rate": pct(rules["earliest_due_date"]["miss_rate"], 1, lang),
        "edd_mean_gap": pct(rules["earliest_due_date"]["mean_gap_pct"] / 100, 1, lang),
        # Ideal QAOA (pre-registered).
        "uniform_p_optimum": p(qaoa.UNIFORM_P_OPTIMUM),
        "ideal_median_p_optimum": p(ideal_p1["median_p_optimum"]),
        "ideal_median_p_feasible": n(ideal_p1["median_p_feasible"]),
        "ideal_uniform_p_feasible": n(ideal["median_uniform_p_feasible"]),
        "ideal_optimum_hits": f"{ideal_p1['optimum_hits']}{of}{qaoa.N_IDEAL_BOOKS}",
        "first_run_median_p_optimum": p(first["median_p_optimum"], 2),
        "first_run_optimum_hits": f"{first['optimum_hits']}{of}{qaoa.N_IDEAL_BOOKS}",
        "qaoa_mean_blocks": n(summary["qaoa_median_mean_blocks"]),
        "uniform_mean_blocks": n(summary["uniform_median_mean_blocks"]),
        "qaoa_max_decision_blocks": f"{summary['qaoa_max_decision_blocks']}{of}{order_book.CAPACITY_BLOCKS}",
        # Noisy simulator (pre-registered).
        "noisy_median_p_optimum": p(noisy["median_p_optimum"]),
        "noisy_two_qubit_gates": f"{summary['two_qubit_gates_p1']} CZ",
        "noisy_depth": f"{'profundidade' if pt else 'depth'} {summary['depth_p1']}",
        "noisy_optimum_hits": f"{sum(bool(b['decision_is_optimum']) for b in noisy['books'])}{of}{len(noisy['books'])}",
        # CVaR, secondary analysis.
        "cvar_p": f"p = {cvar_ideal['chosen_p']}",
        "cvar_ideal_median_p_optimum": p(cvar_ideal_p["median_p_optimum"], 2),
        "cvar_noisy_median_p_optimum": p(cvar_noisy["median_p_optimum"]),
        "cvar_two_qubit_gates": f"{cvar_circuit['two_qubit_gates']} CZ",
        "cvar_alpha": f"α = {n(qaoa.CVAR_ALPHA, 1)}",
        # Real hardware (pre-registered).
        "hw_backend": hw["backend"],
        "hw_date": hw["date"],
        "hw_job_none": none["job_id"],
        "hw_job_dd": dd["job_id"],
        "hw_none_median_p_optimum": p(none["median_p_optimum"]),
        "hw_dd_median_p_optimum": p(dd["median_p_optimum"]),
        "hw_none_median_p_feasible": n(none["median_p_feasible"], 3),
        "hw_dd_median_p_feasible": n(dd["median_p_feasible"], 3),
        "hw_none_fraction_of_ideal": n(none["median_fraction_of_ideal"]),
        "hw_dd_fraction_of_ideal": n(dd["median_fraction_of_ideal"]),
        "hw_optimum_hits": f"{none['optimum_hits']}{of}{hw['n_books']}",
        "hw_uniform_median_p_feasible": n(ref["uniform_median_p_feasible"], 3),
        "hw_ideal_median_p_optimum": p(ref["ideal_median_p_optimum"]),
        "hw_ideal_median_p_feasible": n(ref["ideal_median_p_feasible"], 3),
        "hw_noisy_median_p_feasible": n(ref["noisy_median_p_feasible"], 3),
        "hw_two_qubit_gates": " / ".join(f"{g} CZ" for g in hw["two_qubit_gates"]),
        "hw_depth_range": f"{lo}{' a ' if pt else ' to '}{hi}",
        "hw_used_ru": f"{n(usage['used_ru'])} RU",
        "hw_used_s": f"{num(usage['used_ru'] * usage['seconds_per_ru'], 0, lang)} s",
        "hw_estimate_s": f"{n(usage['estimated_quantum_seconds'], 1)} s",
        # Exploratory, after the verdicts.
        "showcase_random_loss": n(show["random_loss"]),
        # A stricter chance baseline: a uniform draw among the plans that fit, on the showcase.
        "showcase_feasible_uniform": p(1 / plan["plans"]["random"]["n_fitting"], 2),
        "hw_showcase_decision_loss": n(show["runs"]["none"]["decision_loss"]),
        "hw_none_showcase_counts": f"{show['runs']['none']['decision_counts'][0]}"
        f"{' contra ' if pt else ' against '}{show['runs']['none']['decision_counts'][1]}",
        "hw_dd_showcase_counts": f"{show['runs']['dd_twirling']['decision_counts'][0]}"
        f"{' contra ' if pt else ' against '}{show['runs']['dd_twirling']['decision_counts'][1]}",
        "hw_none_showcase_p_optimum": p(show["runs"]["none"]["p_optimum"]),
        "hw_dd_showcase_p_optimum": p(show["runs"]["dd_twirling"]["p_optimum"]),
        "hw_none_feasible_sample_loss": n(show["runs"]["none"]["feasible_sample_loss"]),
        "hw_dd_feasible_sample_loss": n(show["runs"]["dd_twirling"]["feasible_sample_loss"]),
        "ideal_feasible_sample_books": f"{sum(r['qaoa'] > r['random'] for r in extra)}{of}{len(extra)}",
        "ideal_showcase_feasible_sample_loss": n(extra_show["qaoa"]),
        "ideal_showcase_p_optimum": p(plan["plans"]["qaoa_ideal_p1"]["p_optimum"]),
        "ideal_showcase_decision_loss": n(plan["plans"]["qaoa_ideal_p1"]["expected_loss"]),
        "greedy_showcase_loss": n(plan["plans"]["greedy_value_per_block"]["expected_loss"]),
        "edd_showcase_loss": n(plan["plans"]["earliest_due_date"]["expected_loss"]),
        "no_overtime_loss": n(plan["loss_without_overtime"]),
        # Checks.
        "mutations": f"{mutation['killed']}{of}{mutation['n_mutations']}",
    }
