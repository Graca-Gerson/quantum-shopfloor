"""Tests for the daily order book and the planning-rule baselines (src/order_book.py)."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from src import forecast, order_book


@pytest.fixture(scope="module")
def context() -> order_book.Context:
    return order_book.build_context()


@pytest.fixture(scope="module")
def batch(context: order_book.Context) -> list[order_book.Book]:
    return order_book.sample_books(context, n_books=order_book.N_BOOKS)


def _toy_book(values, blocks, due, risk, capacity=8) -> order_book.Book:
    n = len(values)
    frame = pd.DataFrame(
        {
            "order_id": [f"T{i}" for i in range(n)],
            "value": values,
            "blocks": blocks,
            "due_day": due,
            "risk_without": risk,
        }
    )
    return order_book.Book(orders=frame, plan_day=0, capacity_blocks=capacity)


# --- Book construction -------------------------------------------------------------------


def test_book_has_seven_distinct_orders_from_the_test_period(context, batch) -> None:
    test_ids = set(context.split.test["order_id"])
    for book in batch:
        assert len(book.orders) == order_book.N_ORDERS_IN_BOOK == 7
        assert book.orders["order_id"].is_unique
        assert set(book.orders["order_id"]) <= test_ids


def test_every_order_is_open_and_not_yet_due_on_the_plan_date(context, batch) -> None:
    real = context.split.test.set_index("order_id")["real_lead_time_days"]
    for book in batch:
        o = book.orders
        assert book.plan_day == o["release_day"].max()  # plan date = last release in the book
        assert (o["release_day"] <= book.plan_day).all()
        elapsed = book.plan_day - o["release_day"]
        assert (real.loc[o["order_id"]].to_numpy() > elapsed.to_numpy()).all()  # still open
        assert (o["due_day"] > book.plan_day).all()  # still savable


def test_blocks_and_capacity_follow_the_parameters(batch) -> None:
    assert order_book.CAPACITY_BLOCKS * order_book.BLOCK_HOURS == 16
    for book in batch:
        assert book.capacity_blocks == 8
        assert book.orders["blocks"].between(1, order_book.MAX_BLOCKS).all()
        expected = np.clip(
            np.ceil(book.orders["n_operations"] / order_book.OPERATIONS_PER_BLOCK), 1, order_book.MAX_BLOCKS
        )
        assert (book.orders["blocks"] == expected).all()


def test_value_is_risk_reduction_times_tier_cost(batch) -> None:
    for book in batch:
        o = book.orders
        cost = o["customer_tier"].map(order_book.DELAY_COST_BY_TIER)
        assert np.allclose(o["value"], (o["risk_without"] - o["risk_with"]) * cost)
        assert (o["risk_with"] <= o["risk_without"] + 1e-12).all()
        assert (o["value"] >= -1e-12).all()


def test_decision_inputs_do_not_depend_on_real_lead_times(context) -> None:
    rng = np.random.default_rng(order_book.SEED)
    book = order_book.sample_books(context, n_books=1, rng=rng)[0]
    tampered_test = context.split.test.copy()
    # Push every real lead time far up: the same orders stay open, the realized values change.
    tampered_test["real_lead_time_days"] = tampered_test["real_lead_time_days"] + 100.0
    tampered = order_book.Context(
        split=forecast.Split(**{**context.split.__dict__, "test": tampered_test}),
        model=context.model,
        residuals=context.residuals,
    )
    again = order_book.book_from_ids(tampered, list(book.orders["order_id"]))
    cols = ["predicted_lead_time_days", "risk_without", "risk_with", "value", "blocks"]
    pd.testing.assert_frame_equal(book.orders[cols].reset_index(drop=True), again.orders[cols].reset_index(drop=True))


def test_batch_is_reproducible(context, batch) -> None:
    again = order_book.sample_books(context, n_books=order_book.N_BOOKS)
    assert [list(b.orders["order_id"]) for b in batch] == [list(b.orders["order_id"]) for b in again]


# --- Exact optimum and rules ---------------------------------------------------------------


def test_brute_force_finds_the_true_optimum_on_a_toy_book() -> None:
    book = _toy_book(values=[6, 5, 4, 3], blocks=[5, 4, 4, 1], due=[1, 2, 3, 4], risk=[0.9, 0.5, 0.4, 0.1])
    best = order_book.optimum(book)
    assert best.selection == (0, 1, 1, 0) and best.value == 9 and best.blocks_used == 8


def test_optimum_beats_every_feasible_allocation(batch) -> None:
    for book in batch[:20]:
        best = order_book.optimum(book)
        v, b = book.orders["value"].to_numpy(), book.orders["blocks"].to_numpy()
        for x in itertools.product((0, 1), repeat=7):
            if np.dot(b, x) <= book.capacity_blocks:
                assert np.dot(v, x) <= best.value + 1e-12


def test_rules_fill_in_their_own_order_and_skip_what_does_not_fit() -> None:
    book = _toy_book(values=[6, 5, 4, 3], blocks=[5, 4, 4, 1], due=[1, 2, 3, 4], risk=[0.9, 0.5, 0.4, 0.1])
    # Earliest due date: T0 (5 blocks), T1 does not fit, T2 does not fit, T3 fits -> 6 blocks.
    assert order_book.earliest_due_date(book).selection == (1, 0, 0, 1)
    assert order_book.highest_risk(book).selection == (1, 0, 0, 1)
    # Value per block: T3 3.0, T1 1.25, T0 1.2, T2 1.0 -> T3, T1, then T0 no, T2 no.
    assert order_book.greedy_value_per_block(book).selection == (0, 1, 0, 1)


def test_rules_are_always_feasible(batch) -> None:
    for book in batch:
        for rule in order_book.RULES.values():
            assert rule(book).blocks_used <= book.capacity_blocks


# --- Batch statistics and showcase ---------------------------------------------------------


def test_batch_statistics_cover_every_rule(batch) -> None:
    stats = order_book.batch_statistics(batch)
    assert stats["n_books"] == 200
    for name in order_book.RULES:
        s = stats["rules"][name]
        assert 0 <= s["miss_rate"] <= 1
        assert 0 <= s["mean_gap_pct"] <= 100


def test_batch_statistics_on_toy_books() -> None:
    hit = _toy_book(values=[3, 1], blocks=[4, 4], due=[1, 2], risk=[0.9, 0.1])  # every rule picks both
    miss = _toy_book(values=[6, 5, 4, 3], blocks=[5, 4, 4, 1], due=[1, 2, 3, 4], risk=[0.9, 0.5, 0.4, 0.1])
    stats = order_book.batch_statistics([hit, miss])
    # In the second book the optimum is T1+T2 = 9; due-date order picks T0+T3 = 9 (a tie, not a miss);
    # value per block picks T3+T1 = 8, a gap of 1/9.
    assert stats["rules"]["earliest_due_date"]["miss_rate"] == pytest.approx(0.0)
    greedy = stats["rules"]["greedy_value_per_block"]
    assert greedy["miss_rate"] == pytest.approx(0.5)
    assert greedy["mean_gap_pct"] == pytest.approx(100 * (1 / 9) / 2)
    assert greedy["max_gap_pct"] == pytest.approx(100 / 9)


def test_sampler_gives_up_instead_of_looping_forever(context) -> None:
    empty = forecast.Split(**{**context.split.__dict__, "test": context.split.test.iloc[:3]})
    with pytest.raises(RuntimeError, match="open orders"):
        order_book.sample_books(
            order_book.Context(split=empty, model=context.model, residuals=context.residuals), n_books=1
        )


def test_showcase_is_the_first_book_where_the_due_date_rule_misses(batch) -> None:
    index = order_book.showcase_index(batch)
    misses = [order_book.earliest_due_date(b).value < order_book.optimum(b).value - 1e-12 for b in batch]
    assert index == misses.index(True)


# --- Saved results ---------------------------------------------------------------------------

# Book values depend on the boosting model's predictions; 1 % relative tolerance covers the
# floating-point differences across operating systems (see tests/test_forecast.py).
REL_TOL, ABS_TOL = 0.01, 0.005


def test_saved_batch_results_match_the_pipeline(batch) -> None:
    saved = order_book.load_results()
    fresh = order_book.results_dict(batch)
    assert saved["n_books"] == fresh["n_books"] == 200
    assert saved["showcase"]["index"] == fresh["showcase"]["index"]
    assert saved["showcase"]["order_ids"] == fresh["showcase"]["order_ids"]
    assert saved["showcase"]["optimum_selection"] == fresh["showcase"]["optimum_selection"]
    for name, s in fresh["rules"].items():
        for key, value in s.items():
            assert saved["rules"][name][key] == pytest.approx(value, rel=REL_TOL, abs=ABS_TOL), (name, key)


def test_a_shorter_batch_is_a_prefix_of_the_full_batch(context, batch) -> None:
    """The QAOA sub-batch, the notebooks and the hardware script rely on this to pair saved angles."""
    first = order_book.sample_books(context, n_books=20)
    for short, full in zip(first, batch[:20], strict=True):
        assert short.plan_day == full.plan_day
        pd.testing.assert_frame_equal(short.orders, full.orders)
