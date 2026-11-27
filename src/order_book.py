"""Today's order book: 7 open orders, limited overtime, and the classical baselines.

A book is built from the test period only. The plan date is the release day of the last
order in the book, and every order must still be open (not finished) and not yet past its
due date on that day. Being "still open" is something a production planner can see on the
plan date, so using it to build the book is not leakage. The decision inputs (predicted
lead time, risks, value, blocks) come only from release-time data and the forecast model.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import data, forecast

SEED = data.SEED
N_ORDERS_IN_BOOK = 7
N_BOOKS = 200
BLOCK_HOURS = 2
CAPACITY_BLOCKS = 8  # 16 hours of overtime available today
OPERATIONS_PER_BLOCK = 4  # one 2-hour block per 4 routing operations, rounded up
MAX_BLOCKS = 4
DAYS_SAVED_PER_BLOCK = 0.5  # lead-time reduction for each block an order receives
DELAY_COST_BY_TIER = {"A": 10.0, "B": 5.0, "C": 2.0}  # cost units per late order
MAX_SAMPLING_ATTEMPTS_PER_BOOK = 1000  # safety stop: the sampler fails loudly instead of looping forever

BOOK_COLUMNS = [
    "order_id",
    "family",
    "customer_tier",
    "n_operations",
    "release_day",
    "due_day",
    "predicted_lead_time_days",
    "blocks",
    "risk_without",
    "risk_with",
    "value",
]


@dataclass(frozen=True)
class Context:
    split: forecast.Split
    model: object
    residuals: np.ndarray


@dataclass(frozen=True)
class Book:
    orders: pd.DataFrame
    plan_day: int
    capacity_blocks: int = CAPACITY_BLOCKS


@dataclass(frozen=True)
class Allocation:
    selection: tuple[int, ...]
    value: float
    blocks_used: int


def build_context() -> Context:
    split = forecast.temporal_split(data.generate_orders())
    result = forecast.run(split)
    return Context(split=split, model=result.models[result.chosen_model], residuals=result.residuals)


def required_blocks(n_operations: pd.Series) -> pd.Series:
    return np.clip(np.ceil(n_operations / OPERATIONS_PER_BLOCK), 1, MAX_BLOCKS).astype(int)


def book_from_ids(context: Context, order_ids: list[str]) -> Book:
    test = context.split.test.set_index("order_id").loc[order_ids].reset_index()
    plan_day = int(test["release_day"].max())
    predicted = forecast.predict(context.model, test)
    blocks = required_blocks(test["n_operations"])
    elapsed = (plan_day - test["release_day"]).to_numpy(dtype=float)
    due = test["due_days"].to_numpy(dtype=float)
    risk_without = forecast.delay_risk(predicted, due, context.residuals, elapsed_days=elapsed)
    risk_with = forecast.delay_risk(
        predicted, due, context.residuals, elapsed_days=elapsed, reduction_days=DAYS_SAVED_PER_BLOCK * blocks.to_numpy()
    )
    frame = test.assign(
        due_day=test["release_day"] + test["due_days"],
        predicted_lead_time_days=predicted,
        blocks=blocks.to_numpy(),
        risk_without=risk_without,
        risk_with=risk_with,
        value=(risk_without - risk_with) * test["customer_tier"].map(DELAY_COST_BY_TIER).to_numpy(),
    )
    return Book(orders=frame[BOOK_COLUMNS], plan_day=plan_day)


def sample_books(context: Context, n_books: int = N_BOOKS, rng: np.random.Generator | None = None) -> list[Book]:
    """Random books: pick an anchor order (its release day is the plan date) and 6 more open orders."""
    rng = np.random.default_rng(SEED) if rng is None else rng
    test = context.split.test.reset_index(drop=True)
    release = test["release_day"].to_numpy()
    real = test["real_lead_time_days"].to_numpy()
    due_day = release + test["due_days"].to_numpy()
    books: list[Book] = []
    attempts = 0
    while len(books) < n_books:
        attempts += 1
        if attempts > MAX_SAMPLING_ATTEMPTS_PER_BOOK * n_books:
            raise RuntimeError(f"not enough open orders to build {n_books} books of {N_ORDERS_IN_BOOK}")
        anchor = int(rng.integers(len(test)))
        plan_day = release[anchor]
        open_now = (release <= plan_day) & (real > plan_day - release) & (due_day > plan_day)
        others = np.flatnonzero(open_now & (np.arange(len(test)) != anchor))
        if not open_now[anchor] or len(others) < N_ORDERS_IN_BOOK - 1:
            continue
        chosen = np.sort(np.append(rng.choice(others, size=N_ORDERS_IN_BOOK - 1, replace=False), anchor))
        books.append(book_from_ids(context, list(test.loc[chosen, "order_id"])))
    return books


def _allocation(book: Book, selection) -> Allocation:
    x = np.asarray(selection, dtype=int)
    return Allocation(
        selection=tuple(int(v) for v in x),
        value=float(np.dot(book.orders["value"].to_numpy(), x)),
        blocks_used=int(np.dot(book.orders["blocks"].to_numpy(), x)),
    )


def optimum(book: Book) -> Allocation:
    """Exact optimum by brute force over all 2^n allocations (ties: first in lexicographic order)."""
    best = None
    for x in itertools.product((0, 1), repeat=len(book.orders)):
        candidate = _allocation(book, x)
        if candidate.blocks_used <= book.capacity_blocks and (best is None or candidate.value > best.value + 1e-12):
            best = candidate
    return best


def _fill(book: Book, order: np.ndarray) -> Allocation:
    blocks = book.orders["blocks"].to_numpy()
    x = np.zeros(len(blocks), dtype=int)
    used = 0
    for i in order:
        if used + blocks[i] <= book.capacity_blocks:
            x[i], used = 1, used + blocks[i]
    return _allocation(book, x)


def earliest_due_date(book: Book) -> Allocation:
    return _fill(book, np.argsort(book.orders["due_day"].to_numpy(), kind="stable"))


def highest_risk(book: Book) -> Allocation:
    return _fill(book, np.argsort(-book.orders["risk_without"].to_numpy(), kind="stable"))


def greedy_value_per_block(book: Book) -> Allocation:
    ratio = book.orders["value"].to_numpy() / book.orders["blocks"].to_numpy()
    return _fill(book, np.argsort(-ratio, kind="stable"))


RULES = {
    "earliest_due_date": earliest_due_date,
    "highest_risk": highest_risk,
    "greedy_value_per_block": greedy_value_per_block,
}


def batch_statistics(books: list[Book]) -> dict:
    stats = {"n_books": len(books), "rules": {}}
    optima = [optimum(b).value for b in books]
    for name, rule in RULES.items():
        values = [rule(b).value for b in books]
        gaps = [100.0 * (o - v) / o if o > 0 else 0.0 for o, v in zip(optima, values)]
        stats["rules"][name] = {
            "miss_rate": float(np.mean([v < o - 1e-12 for o, v in zip(optima, values)])),
            "mean_gap_pct": float(np.mean(gaps)),
            "max_gap_pct": float(np.max(gaps)),
        }
    return stats


def showcase_index(books: list[Book]) -> int:
    """First book (seed order) where the earliest-due-date rule misses the optimum; 0 if none."""
    for i, book in enumerate(books):
        if earliest_due_date(book).value < optimum(book).value - 1e-12:
            return i
    return 0


# --- Saved results ---------------------------------------------------------------------------

RESULTS_PATH = "results/order_book_batch.json"


def results_dict(books: list[Book]) -> dict:
    stats = batch_statistics(books)
    index = showcase_index(books)
    show = books[index]
    best = optimum(show)
    return {
        **stats,
        "capacity_blocks": CAPACITY_BLOCKS,
        "showcase": {
            "index": index,
            "criterion": "first book in seed order where earliest_due_date misses the optimum",
            "plan_day": show.plan_day,
            "order_ids": list(show.orders["order_id"]),
            "optimum_selection": list(best.selection),
            "optimum_value": best.value,
            "rule_values": {name: rule(show).value for name, rule in RULES.items()},
            "rule_selections": {name: list(rule(show).selection) for name, rule in RULES.items()},
        },
    }


def save_results(books: list[Book], path: str = RESULTS_PATH) -> dict:
    import json

    payload = results_dict(books)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return payload


def load_results(path: str | None = None) -> dict:
    import json
    from pathlib import Path

    target = Path(path) if path else Path(__file__).resolve().parents[1] / RESULTS_PATH
    return json.loads(target.read_text(encoding="utf-8"))


if __name__ == "__main__":
    summary = save_results(sample_books(build_context()))
    print(f"showcase book: {summary['showcase']['index']} | rules: {sorted(summary['rules'])}")
