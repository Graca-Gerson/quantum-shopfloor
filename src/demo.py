"""Numbers of the "Plano do dia" demo, derived once from the saved results.

The demo (app/streamlit_app.py) only displays; everything it shows is computed here and saved
to ``results/demo_plan.json``, so a number on screen can always be traced to a result file:

- the book is the pre-registered showcase (``results/order_book_batch.json``), rebuilt from the
  fixed seed to recover its seven orders and their predicted delay risks;
- the earliest-due-date rule, the greedy value-per-block rule and the optimum come from the
  same batch results;
- the QAOA plan is the pre-registered ideal-layer decision at the chosen depth p = 1 (the most
  probable allocation that fits the overtime), from ``results/qaoa_ideal.json``;
- how QAOA fits the overtime (the probability of that allocation, the blocks it asks for) comes
  from simulating the stored angles again, a run a test checks against the recorded metrics;
- the random plan averages over every allocation that fits the overtime;
- the batch and method summaries are copied from the result files, not recomputed.

Run ``python -m src.demo`` to regenerate the file; a test fails if it drifts from the code.
"""

from __future__ import annotations

import itertools
import json
import math
import statistics
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from src import data, order_book, qaoa, qubo

ROOT = Path(__file__).resolve().parents[1]
PLAN_PATH = "results/demo_plan.json"
RESULTS = ROOT / "results"
PLAN_NAMES = ("earliest_due_date", "greedy_value_per_block", "qaoa_ideal_p1", "random", "optimum")


def _read(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


# --- Expected loss ---------------------------------------------------------------------------


def expected_loss(book: order_book.Book, selection) -> float:
    """Compute the expected delay cost of the book when the selected orders get their blocks.

    Parameters
    ----------
    book : src.order_book.Book
        The book.
    selection : sequence of int
        One bit per order, in book row order (1 = the order gets its blocks).

    Returns
    -------
    float
        ``sum_i cost_i * (risk_with_i if selected else risk_without_i)``, in the cost units of
        ``order_book.DELAY_COST_BY_TIER``. It equals the loss without overtime minus the value
        of the selected orders, because each order's value is ``cost * (risk_without - risk_with)``.
    """
    orders = book.orders
    chosen = np.asarray(selection, dtype=bool)
    cost = orders["customer_tier"].map(order_book.DELAY_COST_BY_TIER).to_numpy(dtype=float)
    risk = np.where(chosen, orders["risk_with"].to_numpy(), orders["risk_without"].to_numpy())
    # math.fsum is exactly rounded: the same last bit on every system (a BLAS sum is not).
    return math.fsum(float(x) for x in cost * risk)


def random_plan(book: order_book.Book) -> dict:
    """Value a random allocation, drawn among the allocations that fit the overtime.

    Parameters
    ----------
    book : src.order_book.Book
        The book.

    Returns
    -------
    dict
        ``expected_loss`` (mean over the allocations that fit) and ``n_fitting``; and, for the
        pre-registered chance baseline (a uniform draw over all ``n_allocations`` = 2^7
        allocations), ``uniform_p_optimum`` (``qaoa.UNIFORM_P_OPTIMUM``) and
        ``uniform_p_feasible`` (share of the allocations that fit).

    Notes
    -----
    Two models, kept apart by name. The expected loss models a planner who draws among the plans
    that fit, because a plan that exceeds the overtime cannot be carried out (that planner finds
    the optimum with probability 1 / n_fitting). The ``uniform_*`` fields are the baseline the
    pre-registered verdicts use: a draw over every allocation, feasible or not, which finds the
    optimum with probability 1 / 2^7.
    """
    blocks = book.orders["blocks"].to_numpy()
    n = len(book.orders)
    fitting = [s for s in itertools.product((0, 1), repeat=n) if int(blocks @ np.array(s)) <= book.capacity_blocks]
    return {
        "expected_loss": math.fsum(expected_loss(book, s) for s in fitting) / len(fitting),
        "n_fitting": len(fitting),
        "n_allocations": 2**n,
        "uniform_p_feasible": len(fitting) / 2**n,
        "uniform_p_optimum": qaoa.UNIFORM_P_OPTIMUM,
    }


def ideal_p1_distributions() -> Iterator[dict]:
    """Simulate again the official ideal run at the chosen depth, book by book, from its stored angles.

    Yields
    ------
    dict
        ``index`` (book index in the batch), ``book``, ``problem`` (:func:`src.qaoa.prepare`),
        ``probabilities`` (exact, indexed by basis state) and ``stored`` (the recorded metrics of
        that book at the chosen depth, from ``results/qaoa_ideal.json``).

    Notes
    -----
    The result file keeps the metrics the plan pre-registered, not the whole distribution. The
    angles are stored, and the ideal simulator is exact and seed-free, so the distribution is
    recovered without running anything new; a test checks it gives back the recorded P(optimum),
    P(feasible) and decision of every book.
    """
    ideal = _read("qaoa_ideal")
    depth = str(ideal["chosen_p"])
    books = order_book.sample_books(order_book.build_context(), n_books=max(b["index"] for b in ideal["books"]) + 1)
    for entry in ideal["books"]:
        book = books[entry["index"]]
        problem = qaoa.prepare(qubo.from_book(book))
        stored = entry["by_p"][depth]
        yield {
            "index": entry["index"],
            "book": book,
            "problem": problem,
            "probabilities": qaoa.simulate(problem, np.asarray(stored["params"], dtype=float)),
            "stored": stored,
        }


def _decision_index(selection) -> int:
    return sum(int(bit) << i for i, bit in enumerate(selection))  # bit i = order i, as in src.qubo


def _plan(book: order_book.Book, selection, **extra) -> dict:
    selection = [int(x) for x in selection]
    blocks = book.orders["blocks"].to_numpy()
    # Exactly rounded, unlike a BLAS dot product whose summation order differs between systems.
    value = math.fsum(float(v) for v, bit in zip(book.orders["value"], selection, strict=True) if bit)
    return {
        "selection": selection,
        "blocks_used": int(blocks @ np.array(selection)),
        "value": value,
        "expected_loss": expected_loss(book, selection),
        **extra,
    }


# --- The plan of the day ---------------------------------------------------------------------


def _day_to_date(day: int) -> str:
    return (pd.Timestamp(data.START_DATE) + pd.Timedelta(days=int(day))).strftime("%Y-%m-%d")


def build_plan() -> dict:
    """Derive every number of the demo from the result files and the seeded showcase book.

    Returns
    -------
    dict
        ``book_index``, ``plan_date``, ``capacity_blocks``, ``block_hours``, ``orders`` (seven
        rows), ``loss_without_overtime``, ``plans`` (one entry per name in ``PLAN_NAMES``) and
        ``summary`` (batch, QAOA, circuit and forecast figures quoted by the demo).
    """
    batch = _read("order_book_batch")
    ideal, noisy, cvar_noisy = _read("qaoa_ideal"), _read("qaoa_noisy"), _read("qaoa_cvar_noisy")
    forecast = _read("forecast_metrics")["test_metrics"]
    index = batch["showcase"]["index"]
    book = order_book.sample_books(order_book.build_context(), n_books=index + 1)[index]
    orders = book.orders

    # How QAOA reaches its P(feasible): the blocks each measured allocation asks for, against
    # random guessing (half of each book's blocks), and the blocks of each decision.
    runs = list(ideal_p1_distributions())
    asked = [qaoa.mean_blocks(r["problem"], r["probabilities"]) for r in runs]
    chance = [float(r["book"].orders["blocks"].sum()) / 2 for r in runs]
    decision_blocks = [int(r["book"].orders["blocks"].to_numpy() @ np.array(r["stored"]["decision"])) for r in runs]

    # Look the book up by its index, not by its position in the list.
    run = next(r for r in runs if r["index"] == index)
    p1 = run["stored"]
    marginal = qaoa.decision_marginals(run["problem"], run["probabilities"])
    plans = {
        "earliest_due_date": _plan(book, order_book.earliest_due_date(book).selection),
        "greedy_value_per_block": _plan(book, order_book.greedy_value_per_block(book).selection),
        "qaoa_ideal_p1": _plan(
            book,
            p1["decision"],
            p_optimum=p1["p_optimum"],
            p_feasible=p1["p_feasible"],
            p_decision=float(marginal[_decision_index(p1["decision"])]),
        ),
        "random": random_plan(book),
        "optimum": _plan(book, order_book.optimum(book).selection),
    }
    showcase_noisy = next(b for b in noisy["books"] if b["showcase"])
    showcase_cvar = next(b for b in cvar_noisy["books"] if b["showcase"])
    rules = batch["rules"]
    return {
        "book_index": index,
        "plan_date": _day_to_date(book.plan_day),
        "capacity_blocks": int(book.capacity_blocks),
        "block_hours": order_book.BLOCK_HOURS,
        "orders": [
            {
                "order_id": row.order_id,
                "family": row.family,
                "customer_tier": row.customer_tier,
                "blocks": int(row.blocks),
                "days_to_due": int(row.due_day - book.plan_day),
                "risk_without": float(row.risk_without),
                "risk_with": float(row.risk_with),
                "delay_cost": order_book.DELAY_COST_BY_TIER[row.customer_tier],
                "value": float(row.value),
            }
            for row in orders.itertuples(index=False)
        ],
        "loss_without_overtime": expected_loss(book, [0] * len(orders)),
        "plans": plans,
        "summary": {
            "n_books": batch["n_books"],
            "greedy_hit_rate": 1.0 - rules["greedy_value_per_block"]["miss_rate"],
            "greedy_mean_gap_pct": rules["greedy_value_per_block"]["mean_gap_pct"],
            "edd_miss_rate": rules["earliest_due_date"]["miss_rate"],
            "qaoa_median_p_optimum": ideal["summary_by_p"][str(ideal["chosen_p"])]["median_p_optimum"],
            "qaoa_median_p_feasible": ideal["summary_by_p"][str(ideal["chosen_p"])]["median_p_feasible"],
            "uniform_p_optimum": ideal["uniform_p_optimum"],
            "uniform_median_p_feasible": ideal["median_uniform_p_feasible"],
            "fake_backend": noisy["fake_backend"],
            "two_qubit_gates_p1": showcase_noisy["circuit"]["two_qubit_gates"],
            "depth_p1": showcase_noisy["circuit"]["depth"],
            "cvar_two_qubit_gates": showcase_cvar["circuit"]["two_qubit_gates"],
            "cvar_p": cvar_noisy["p"],
            "n_qaoa_books": ideal["n_books"],
            "chosen_p": ideal["chosen_p"],
            "qaoa_median_mean_blocks": statistics.median(asked),
            "uniform_median_mean_blocks": statistics.median(chance),
            "qaoa_max_decision_blocks": max(decision_blocks),
            "forecast_mae_days": forecast["gradient_boosting"]["mae_days"],
            "registered_mae_days": forecast["registered_lead_time"]["mae_days"],
        },
    }


def save_plan(path: str = PLAN_PATH) -> dict:
    """Build the plan and write it as JSON (sorted keys, LF), so regenerating gives the same file.

    Parameters
    ----------
    path : str, optional
        Destination, relative to the repository root (default ``results/demo_plan.json``).

    Returns
    -------
    dict
        The saved plan.
    """
    plan = build_plan()
    (ROOT / path).write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return plan


def load_plan(path: str = PLAN_PATH) -> dict:
    """Read the saved plan.

    Parameters
    ----------
    path : str, optional
        File relative to the repository root (default ``results/demo_plan.json``).

    Returns
    -------
    dict
        The plan, as written by :func:`save_plan`.
    """
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


# --- Formatting for a Brazilian reader -------------------------------------------------------


def fmt_num(value: float, digits: int = 2) -> str:
    """Format a number with a decimal comma (``7,54``).

    Parameters
    ----------
    value : float
        The number.
    digits : int, optional
        Decimal places (default 2).

    Returns
    -------
    str
        The formatted number.
    """
    return f"{value:.{digits}f}".replace(".", ",")


def fmt_pct(fraction: float, digits: int = 1) -> str:
    """Format a fraction as a percentage with a decimal comma (``0.885`` -> ``88,5%``).

    Parameters
    ----------
    fraction : float
        Value between 0 and 1.
    digits : int, optional
        Decimal places of the percentage (default 1).

    Returns
    -------
    str
        The formatted percentage.
    """
    return fmt_num(100.0 * fraction, digits) + "%"


def fmt_date(iso: str) -> str:
    """Write an ISO date (``2026-09-22``) as day/month/year (``22/09/2026``).

    Parameters
    ----------
    iso : str
        Date as ``YYYY-MM-DD``.

    Returns
    -------
    str
        The date as ``DD/MM/YYYY``.
    """
    year, month, day = iso.split("-")
    return f"{day}/{month}/{year}"


# --- What the screen shows (the app only lays these out) -------------------------------------

LABELS_PATH = ROOT / "app" / "labels_pt.toml"
CARD_ORDER = ("earliest_due_date", "greedy_value_per_block", "qaoa_ideal_p1", "random")


def load_labels(path: Path = LABELS_PATH) -> dict:
    """Read the Portuguese screen texts (the single labels file of the demo).

    Parameters
    ----------
    path : pathlib.Path, optional
        TOML file (default ``app/labels_pt.toml``).

    Returns
    -------
    dict
        Texts by key; sections are nested dictionaries.
    """
    import tomllib

    return tomllib.loads(Path(path).read_text(encoding="utf-8"))


def iter_labels(labels: dict, prefix: str = "") -> Iterator[tuple[str, str]]:
    """Yield every text of the labels, with its dotted key.

    Parameters
    ----------
    labels : dict
        Output of :func:`load_labels`.
    prefix : str, optional
        Key prefix (used in the recursion).

    Yields
    ------
    tuple of (str, str)
        Dotted key and text, for every string, including the items of lists.
    """
    for key, value in labels.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            yield from iter_labels(value, f"{name}.")
        elif isinstance(value, list):
            for i, item in enumerate(value):
                yield f"{name}[{i}]", item
        else:
            yield name, value


def display_values(plan: dict) -> dict[str, str]:
    """Format every number the labels quote, for a Brazilian reader.

    Parameters
    ----------
    plan : dict
        Output of :func:`build_plan` (or :func:`load_plan`).

    Returns
    -------
    dict of str to str
        Placeholder name to formatted text. Probabilities of the optimum keep three decimals
        (0,783% against 0,781% only differ there); shares of feasible plans keep two.
    """
    s, plans = plan["summary"], plan["plans"]
    return {
        "plan_date": fmt_date(plan["plan_date"]),
        "n_orders": str(len(plan["orders"])),
        "blocks_requested": str(sum(o["blocks"] for o in plan["orders"])),
        "capacity_blocks": str(plan["capacity_blocks"]),
        "capacity_hours": str(plan["capacity_blocks"] * plan["block_hours"]),
        "forecast_mae_days": fmt_num(s["forecast_mae_days"], 2),
        "registered_mae_days": fmt_num(s["registered_mae_days"], 2),
        "loss_without_overtime": fmt_num(plan["loss_without_overtime"], 2),
        "optimum_loss": fmt_num(plans["optimum"]["expected_loss"], 2),
        "qaoa_p_optimum": fmt_pct(plans["qaoa_ideal_p1"]["p_optimum"], 3),
        "uniform_p_optimum": fmt_pct(s["uniform_p_optimum"], 3),
        "n_books": str(s["n_books"]),
        "qaoa_median_p_feasible": fmt_num(s["qaoa_median_p_feasible"], 2),
        "uniform_median_p_feasible": fmt_num(s["uniform_median_p_feasible"], 2),
        "qaoa_median_p_optimum": fmt_pct(s["qaoa_median_p_optimum"], 3),
        "two_qubit_gates_p1": str(s["two_qubit_gates_p1"]),
        "n_qaoa_books": str(s["n_qaoa_books"]),
        "chosen_p": str(s["chosen_p"]),
        "cvar_p": str(s["cvar_p"]),
        "n_allocations": str(plans["random"]["n_allocations"]),
        "depth_p1": str(s["depth_p1"]),
        "cvar_two_qubit_gates": str(s["cvar_two_qubit_gates"]),
        "fake_backend": s["fake_backend"],
        "greedy_hit_rate": fmt_pct(s["greedy_hit_rate"], 1),
        "edd_miss_rate": fmt_pct(s["edd_miss_rate"], 1),
        "edd_hit_rate": fmt_pct(1.0 - s["edd_miss_rate"], 1),
        "qaoa_blocks_used": str(plans["qaoa_ideal_p1"]["blocks_used"]),
        "qaoa_idle_blocks": str(plan["capacity_blocks"] - plans["qaoa_ideal_p1"]["blocks_used"]),
        "qaoa_p_decision": fmt_pct(plans["qaoa_ideal_p1"]["p_decision"], 1),
        "qaoa_median_mean_blocks": fmt_num(s["qaoa_median_mean_blocks"], 2),
        "uniform_median_mean_blocks": fmt_num(s["uniform_median_mean_blocks"], 2),
        "qaoa_max_decision_blocks": str(s["qaoa_max_decision_blocks"]),
    }


def order_rows(plan: dict, labels: dict) -> list[dict]:
    """List the seven orders as the first scene shows them.

    Parameters
    ----------
    plan : dict
        The plan.
    labels : dict
        The screen texts (for the family names).

    Returns
    -------
    list of dict
        ``order_id``, ``family`` (translated), ``customer_tier``, ``blocks``, ``days_to_due``,
        ``due`` and ``blocks_text`` (singular or plural), ``meta`` (the detail line), the two risks formatted
        (``risk_without``, ``risk_with``) and as fractions (``risk_without_value``,
        ``risk_with_value``) for the bars.
    """
    texts = labels["row"]
    rows = []
    for o in plan["orders"]:
        row = {
            "order_id": o["order_id"],
            "family": labels["families"][o["family"]],
            "customer_tier": o["customer_tier"],
            "blocks": o["blocks"],
            "days_to_due": o["days_to_due"],
            "due": texts["due_day"]
            if o["days_to_due"] == 1
            else texts["due_days"].format(days_to_due=o["days_to_due"]),
            "risk_without": fmt_pct(o["risk_without"], 0),
            "risk_with": fmt_pct(o["risk_with"], 0),
            "risk_without_value": o["risk_without"],
            "risk_with_value": o["risk_with"],
        }
        row["blocks_text"] = texts["block_one"] if o["blocks"] == 1 else texts["blocks_many"].format(**row)
        row["meta"] = texts["meta"].format(**row)
        rows.append(row)
    return rows


def plan_cards(plan: dict) -> list[dict]:
    """List the four plans of the second scene, in the order they are compared.

    Parameters
    ----------
    plan : dict
        The plan.

    Returns
    -------
    list of dict
        ``key``, ``orders`` (IDs that get overtime; empty for the random plan, which is an
        average and has no single allocation), ``blocks_used`` (None for the random plan),
        ``loss`` (formatted), ``loss_value`` (for the bar) and ``matches_optimum`` (its expected
        loss equals the brute-force optimum's).
    """
    best = plan["plans"]["optimum"]["expected_loss"]
    cards = []
    for key in CARD_ORDER:
        source = plan["plans"][key]
        selection = source.get("selection")
        cards.append(
            {
                "key": key,
                "orders": [o["order_id"] for o, bit in zip(plan["orders"], selection, strict=True) if bit]
                if selection is not None
                else [],
                "blocks_used": source.get("blocks_used"),
                "loss": fmt_num(source["expected_loss"], 2),
                "loss_value": source["expected_loss"],
                "matches_optimum": abs(source["expected_loss"] - best) < 1e-9,
            }
        )
    return cards


if __name__ == "__main__":
    saved = save_plan()
    print(f"wrote {PLAN_PATH}: book {saved['book_index']}, plan date {saved['plan_date']}")
