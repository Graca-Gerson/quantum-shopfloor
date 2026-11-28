"""Tests for src/demo.py: the numbers of the "Plano do dia" demo, derived from saved results.

The demo shows the pre-registered showcase book. Every number it displays comes from
results/demo_plan.json, which src/demo.py derives from the other result files and the seeded
data; these tests tie each number back to its source.
"""

from __future__ import annotations

import itertools
import json
import re
import statistics
from pathlib import Path

import numpy as np
import pytest

from src import demo, order_book, qaoa

ROOT = Path(__file__).resolve().parents[1]


def _result(name: str) -> dict:
    return json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def batch() -> list[order_book.Book]:
    return order_book.sample_books(order_book.build_context(), n_books=qaoa.N_IDEAL_BOOKS)


@pytest.fixture(scope="module")
def showcase(batch) -> order_book.Book:
    return batch[_result("order_book_batch")["showcase"]["index"]]


@pytest.fixture(scope="module")
def plan() -> dict:
    return demo.load_plan()


# --- Expected loss ---------------------------------------------------------------------------


def test_expected_loss_without_overtime_is_every_risk_times_its_delay_cost(showcase) -> None:
    orders = showcase.orders
    cost = orders["customer_tier"].map(order_book.DELAY_COST_BY_TIER).to_numpy()
    assert demo.expected_loss(showcase, (0,) * 7) == pytest.approx(float(np.sum(cost * orders["risk_without"])))
    assert demo.expected_loss(showcase, (1,) * 7) == pytest.approx(float(np.sum(cost * orders["risk_with"])))


def test_loss_falls_by_exactly_the_value_of_the_chosen_orders(showcase) -> None:
    baseline = demo.expected_loss(showcase, (0,) * 7)
    for selection in itertools.product((0, 1), repeat=7):
        value = float(showcase.orders["value"].to_numpy() @ np.array(selection))
        assert demo.expected_loss(showcase, selection) == pytest.approx(baseline - value)


def test_random_plan_is_the_average_over_the_plans_that_fit_the_overtime(showcase) -> None:
    blocks = showcase.orders["blocks"].to_numpy()
    fitting = [s for s in itertools.product((0, 1), repeat=7) if blocks @ np.array(s) <= showcase.capacity_blocks]
    stats = demo.random_plan(showcase)
    assert stats["n_fitting"] == len(fitting)
    assert stats["expected_loss"] == pytest.approx(np.mean([demo.expected_loss(showcase, s) for s in fitting]))
    # The pre-registered chance baseline draws among all 2^7 allocations; its fields say so.
    assert stats["uniform_p_optimum"] == qaoa.UNIFORM_P_OPTIMUM
    assert stats["uniform_p_feasible"] == pytest.approx(len(fitting) / 2**7)
    assert stats["n_allocations"] == 2**7
    assert "p_optimum" not in stats and "p_feasible" not in stats  # no unqualified name for two models


# --- The plan artifact agrees with every result it comes from --------------------------------


def test_plan_is_the_pre_registered_showcase_book(plan) -> None:
    showcase = _result("order_book_batch")["showcase"]
    assert plan["book_index"] == showcase["index"]
    assert [o["order_id"] for o in plan["orders"]] == showcase["order_ids"]
    assert plan["capacity_blocks"] == order_book.CAPACITY_BLOCKS and plan["block_hours"] == order_book.BLOCK_HOURS


def test_rule_plans_match_the_batch_results(plan) -> None:
    showcase = _result("order_book_batch")["showcase"]
    assert plan["plans"]["optimum"]["selection"] == showcase["optimum_selection"]
    assert plan["plans"]["optimum"]["value"] == pytest.approx(showcase["optimum_value"])
    for rule in ("earliest_due_date", "greedy_value_per_block"):
        assert plan["plans"][rule]["selection"] == showcase["rule_selections"][rule]
        assert plan["plans"][rule]["value"] == pytest.approx(showcase["rule_values"][rule])


def test_qaoa_plan_is_the_pre_registered_ideal_p1_decision(plan) -> None:
    ideal = _result("qaoa_ideal")
    assert ideal["chosen_p"] == 1 and ideal["analysis"] == "primary (pre-registered)"
    p1 = ideal["books"][plan["book_index"]]["by_p"]["1"]
    qaoa_plan = plan["plans"]["qaoa_ideal_p1"]
    assert qaoa_plan["selection"] == p1["decision"]
    assert qaoa_plan["value"] == pytest.approx(p1["decision_value"])
    assert qaoa_plan["p_optimum"] == pytest.approx(p1["p_optimum"])
    assert qaoa_plan["p_feasible"] == pytest.approx(p1["p_feasible"])


def test_resimulated_distributions_reproduce_the_official_ideal_metrics() -> None:
    # The block counts below come from simulating the stored p = 1 angles again; the simulation
    # must give back what the official run recorded, or the counts would describe another run.
    entries = list(demo.ideal_p1_distributions())
    assert [e["index"] for e in entries] == [b["index"] for b in _result("qaoa_ideal")["books"]]
    for e in entries:
        m = qaoa.metrics(e["problem"], e["probabilities"])
        assert m["decision"] == e["stored"]["decision"], e["index"]
        assert m["p_optimum"] == pytest.approx(e["stored"]["p_optimum"], rel=1e-9), e["index"]
        assert m["p_feasible"] == pytest.approx(e["stored"]["p_feasible"], rel=1e-9), e["index"]


def test_qaoa_plan_carries_the_probability_of_its_own_allocation(plan) -> None:
    e = next(e for e in demo.ideal_p1_distributions() if e["index"] == plan["book_index"])
    marginal = qaoa.decision_marginals(e["problem"], e["probabilities"])
    qaoa_plan = plan["plans"]["qaoa_ideal_p1"]
    decision = sum(bit << i for i, bit in enumerate(qaoa_plan["selection"]))  # bit i = order i
    assert qaoa_plan["p_decision"] == pytest.approx(float(marginal[decision]))
    assert qaoa_plan["p_decision"] == pytest.approx(float(marginal[e["problem"].feasible].max()))  # the mode


def test_qaoa_fits_the_overtime_by_asking_for_fewer_blocks(plan, batch) -> None:
    s, entries = plan["summary"], list(demo.ideal_p1_distributions())
    asked = [qaoa.mean_blocks(e["problem"], e["probabilities"]) for e in entries]
    chance = [e["book"].orders["blocks"].sum() / 2 for e in entries]  # each order is in half the allocations
    assert s["qaoa_median_mean_blocks"] == pytest.approx(statistics.median(asked))
    assert s["uniform_median_mean_blocks"] == pytest.approx(statistics.median(chance))
    assert all(q < u for q, u in zip(asked, chance, strict=True))  # in every book, not only at the median
    # The blocks of each decision, read from the stored decisions alone (no simulation involved).
    used = [
        int(np.array(b["by_p"]["1"]["decision"]) @ batch[b["index"]].orders["blocks"].to_numpy())
        for b in _result("qaoa_ideal")["books"]
    ]
    assert s["qaoa_max_decision_blocks"] == max(used) < plan["capacity_blocks"]


def test_random_plan_matches_the_uniform_baseline_of_the_ideal_results(plan) -> None:
    uniform = _result("qaoa_ideal")["books"][plan["book_index"]]["uniform"]
    assert plan["plans"]["random"]["uniform_p_optimum"] == pytest.approx(uniform["p_optimum"])
    assert plan["plans"]["random"]["uniform_p_feasible"] == pytest.approx(uniform["p_feasible"])


def test_losses_are_consistent_across_plans(plan) -> None:
    plans = plan["plans"]
    for name in ("optimum", "earliest_due_date", "greedy_value_per_block", "qaoa_ideal_p1"):
        p = plans[name]
        assert p["expected_loss"] == pytest.approx(plan["loss_without_overtime"] - p["value"]), name
        assert p["blocks_used"] <= plan["capacity_blocks"], name
        assert p["expected_loss"] >= plans["optimum"]["expected_loss"] - 1e-12, name
    assert plans["random"]["expected_loss"] >= plans["optimum"]["expected_loss"]
    assert plans["random"]["expected_loss"] <= plan["loss_without_overtime"]


def test_batch_and_method_summaries_come_from_the_result_files(plan) -> None:
    rules = _result("order_book_batch")["rules"]
    ideal, noisy, cvar_noisy = _result("qaoa_ideal"), _result("qaoa_noisy"), _result("qaoa_cvar_noisy")
    forecast = _result("forecast_metrics")["test_metrics"]
    summary = plan["summary"]
    assert summary["n_books"] == _result("order_book_batch")["n_books"] == 200
    assert summary["greedy_hit_rate"] == pytest.approx(1 - rules["greedy_value_per_block"]["miss_rate"])
    assert summary["edd_miss_rate"] == pytest.approx(rules["earliest_due_date"]["miss_rate"])
    assert summary["qaoa_median_p_optimum"] == pytest.approx(ideal["summary_by_p"]["1"]["median_p_optimum"])
    assert summary["qaoa_median_p_feasible"] == pytest.approx(ideal["summary_by_p"]["1"]["median_p_feasible"])
    assert summary["uniform_p_optimum"] == pytest.approx(ideal["uniform_p_optimum"])
    assert summary["uniform_median_p_feasible"] == pytest.approx(ideal["median_uniform_p_feasible"])
    showcase_noisy = next(b for b in noisy["books"] if b["showcase"])
    assert summary["two_qubit_gates_p1"] == showcase_noisy["circuit"]["two_qubit_gates"]
    assert summary["depth_p1"] == showcase_noisy["circuit"]["depth"]
    assert summary["fake_backend"] == noisy["fake_backend"]
    assert (
        summary["cvar_two_qubit_gates"]
        == next(b for b in cvar_noisy["books"] if b["showcase"])["circuit"]["two_qubit_gates"]
    )
    assert summary["forecast_mae_days"] == pytest.approx(forecast["gradient_boosting"]["mae_days"])
    assert summary["registered_mae_days"] == pytest.approx(forecast["registered_lead_time"]["mae_days"])


def _same(a, b, path: str = "plan") -> None:
    """Exact for structure, integers and text; floats to 1e-12 relative (last-bit differences across systems)."""
    if isinstance(a, dict):
        assert set(a) == set(b), path
        for key in a:
            _same(a[key], b[key], f"{path}.{key}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _same(x, y, f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert a == pytest.approx(b, rel=1e-12, abs=1e-15), path
    else:
        assert a == b, path


def test_saved_plan_is_reproducible_from_the_code() -> None:
    # Drift guard: the file the app reads equals what the code derives today.
    _same(demo.build_plan(), demo.load_plan())


def test_plan_values_are_exactly_rounded_sums(plan) -> None:
    # A BLAS dot product sums in a platform-dependent order (Windows and macOS differed in the
    # last bit); math.fsum is exactly rounded, so every system gets the same value.
    import math

    values = [o["value"] for o in plan["orders"]]
    for name in ("earliest_due_date", "greedy_value_per_block", "qaoa_ideal_p1", "optimum"):
        p = plan["plans"][name]
        assert p["value"] == math.fsum(v for v, bit in zip(values, p["selection"], strict=True) if bit), name


def test_plan_file_has_no_local_paths_or_timestamps(plan) -> None:
    text = (ROOT / demo.PLAN_PATH).read_text(encoding="utf-8")
    assert "/Users/" not in text and "\\\\" not in text
    assert "generated" not in text  # deterministic content only, so the drift test is exact


# --- Formatting for a Brazilian reader -------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "digits", "expected"),
    [(0.0052463, 2, "0,52%"), (0.0078287, 3, "0,783%"), (0.885, 1, "88,5%"), (0.88, 0, "88%"), (1.0, 0, "100%")],
)
def test_percent_uses_a_decimal_comma(value, digits, expected) -> None:
    assert demo.fmt_pct(value, digits) == expected


@pytest.mark.parametrize(("value", "digits", "expected"), [(7.5432, 2, "7,54"), (1.0135, 2, "1,01"), (194, 0, "194")])
def test_number_uses_a_decimal_comma(value, digits, expected) -> None:
    assert demo.fmt_num(value, digits) == expected


def test_plan_date_is_written_day_month_year(plan) -> None:
    assert demo.fmt_date(plan["plan_date"]) == "{2}/{1}/{0}".format(*plan["plan_date"].split("-"))


# --- Screen texts: one Portuguese labels file, filled only with values from the plan --------

THESIS = "A IA prevê. O quântico ainda não decide, e eu medi por quê."


@pytest.fixture(scope="module")
def labels() -> dict:
    return demo.load_labels()


def test_the_thesis_is_on_screen_word_for_word(labels) -> None:
    assert labels["thesis"] == THESIS


def test_every_placeholder_in_the_labels_is_filled_from_the_plan(labels, plan) -> None:
    values = demo.display_values(plan)
    assert all(isinstance(v, str) for v in values.values())
    screen = {k: v for k, v in labels.items() if k not in ("row", "card")}
    for _, text in demo.iter_labels(screen):
        text.format(**values)  # a placeholder without a value raises KeyError here
    for row in demo.order_rows(plan, labels):
        for _, text in demo.iter_labels(labels["row"]):
            text.format(**row)
    for card in demo.plan_cards(plan):
        for _, text in demo.iter_labels(labels["card"]):
            text.format(**{**values, **card})


def test_display_values_quote_the_measured_numbers(plan) -> None:
    v = demo.display_values(plan)
    s = plan["summary"]
    assert v["qaoa_median_p_optimum"] == demo.fmt_pct(s["qaoa_median_p_optimum"], 3) == "0,783%"
    assert v["uniform_p_optimum"] == demo.fmt_pct(s["uniform_p_optimum"], 3) == "0,781%"
    assert v["qaoa_median_p_feasible"] == "0,88" and v["uniform_median_p_feasible"] == "0,59"
    assert v["greedy_hit_rate"] == "88,5%" and v["edd_miss_rate"] == "85,5%"
    assert v["two_qubit_gates_p1"] == "194" and v["depth_p1"] == "300" and v["cvar_two_qubit_gates"] == "666"
    assert v["forecast_mae_days"] == "1,01" and v["registered_mae_days"] == "1,63"
    assert v["plan_date"] == demo.fmt_date(plan["plan_date"])
    ideal, cvar = _result("qaoa_ideal"), _result("qaoa_cvar_noisy")
    assert v["n_qaoa_books"] == str(ideal["n_books"]) == "20"
    assert v["chosen_p"] == str(ideal["chosen_p"]) == "1"
    assert v["cvar_p"] == str(cvar["p"]) == "3"
    assert v["n_allocations"] == str(2 ** len(plan["orders"])) == "128"
    assert v["capacity_hours"] == str(plan["capacity_blocks"] * plan["block_hours"])


def test_display_values_say_how_qaoa_fits_the_overtime(plan) -> None:
    v, s = demo.display_values(plan), plan["summary"]
    qaoa_plan = plan["plans"]["qaoa_ideal_p1"]
    assert v["qaoa_blocks_used"] == str(qaoa_plan["blocks_used"]) == "3"
    assert v["qaoa_idle_blocks"] == str(plan["capacity_blocks"] - qaoa_plan["blocks_used"]) == "5"
    assert v["qaoa_p_decision"] == demo.fmt_pct(qaoa_plan["p_decision"], 1) == "1,6%"
    # Two decimals everywhere (screen, figure, docs): the chance median is exactly 7.75, half the blocks.
    assert v["qaoa_median_mean_blocks"] == demo.fmt_num(s["qaoa_median_mean_blocks"], 2) == "5,71"
    assert v["uniform_median_mean_blocks"] == demo.fmt_num(s["uniform_median_mean_blocks"], 2) == "7,75"
    assert v["qaoa_max_decision_blocks"] == str(s["qaoa_max_decision_blocks"]) == "4"


def test_texts_say_how_qaoa_fits_the_overtime(labels) -> None:
    # Without these, 0,88 against 0,59 reads as skill: it is mostly asking for fewer blocks.
    note = labels["scene2"]["qaoa_note"]
    assert "{qaoa_idle_blocks}" in note and "{qaoa_p_decision}" in note
    body = labels["scene3"]["lesson1_body"]
    for key in ("{qaoa_median_mean_blocks}", "{uniform_median_mean_blocks}", "{qaoa_max_decision_blocks}"):
        assert key in body, key


def test_cards_list_the_plans_with_their_orders_and_losses(plan, labels) -> None:
    cards = demo.plan_cards(plan)
    assert [c["key"] for c in cards] == ["earliest_due_date", "greedy_value_per_block", "qaoa_ideal_p1", "random"]
    for card in cards:
        assert card["key"] in labels["plans"]
        source = plan["plans"][card["key"]]
        assert card["loss"] == demo.fmt_num(source["expected_loss"], 2)
        if "selection" in source:
            chosen = [o["order_id"] for o, bit in zip(plan["orders"], source["selection"], strict=True) if bit]
            assert card["orders"] == chosen
            assert card["blocks_used"] == source["blocks_used"]
        else:
            assert card["orders"] == [] and card["blocks_used"] is None  # random: no single plan to list


def test_order_rows_translate_families_and_keep_the_risk_numbers(plan, labels) -> None:
    rows = demo.order_rows(plan, labels)
    assert [r["order_id"] for r in rows] == [o["order_id"] for o in plan["orders"]]
    for row, order in zip(rows, plan["orders"], strict=True):
        assert row["family"] == labels["families"][order["family"]]
        assert row["risk_without"] == demo.fmt_pct(order["risk_without"], 0)
        assert row["risk_with"] == demo.fmt_pct(order["risk_with"], 0)


def test_texts_are_honest_about_what_was_measured(labels) -> None:
    text = " ".join(t for _, t in demo.iter_labels(labels)).lower()
    assert "fictícia" in text and "sintéticos" in text
    assert "sem vantagem quântica" in text
    for claim in ("supera", "vence o clássico", "acelera", "revoluciona", "vantagem quântica demonstrada"):
        assert claim not in text, claim


def test_a_card_is_marked_best_only_when_it_reaches_the_optimum(plan) -> None:
    best = plan["plans"]["optimum"]["expected_loss"]
    for card in demo.plan_cards(plan):
        assert card["matches_optimum"] == (abs(plan["plans"][card["key"]]["expected_loss"] - best) < 1e-9)
    assert [c["key"] for c in demo.plan_cards(plan) if c["matches_optimum"]] == ["greedy_value_per_block"]


def test_order_detail_line_is_assembled_from_the_row_labels(plan, labels) -> None:
    for row, order in zip(demo.order_rows(plan, labels), plan["orders"], strict=True):
        days = order["days_to_due"]
        expected_due = labels["row"]["due_day"] if days == 1 else labels["row"]["due_days"].format(days_to_due=days)
        assert row["due"] == expected_due
        assert row["meta"] == labels["row"]["meta"].format(**row)
        assert labels["families"][order["family"]] in row["meta"] and expected_due in row["meta"]
    assert any(o["days_to_due"] == 1 for o in plan["orders"])  # the singular is really exercised


def test_block_counts_use_singular_and_plural(plan, labels) -> None:
    rows = demo.order_rows(plan, labels)
    assert any(r["blocks"] == 1 for r in rows)  # the showcase has a one-block order
    for row in rows:
        expected = labels["row"]["block_one"] if row["blocks"] == 1 else labels["row"]["blocks_many"].format(**row)
        assert row["blocks_text"] == expected and expected in row["meta"]
    assert "1 blocos" not in " ".join(r["meta"] for r in rows)


# Texts whose digits are words, not results: scene numbers and the singular forms.
DIGITS_ALLOWED = {"scene_names[0]", "scene_names[1]", "scene_names[2]", "row.due_day", "row.block_one"}


def test_labels_type_no_number_outside_placeholders(labels) -> None:
    # A typed "20" or "p = 1" would go stale silently if the sub-batch or the depth changed.
    offenders = []
    for key, text in demo.iter_labels(labels):
        bare = re.sub(r"\{[a-z_0-9]+\}", "", text)
        if key not in DIGITS_ALLOWED and re.search(r"\d", bare):
            offenders.append(key)
    assert offenders == []


def test_texts_name_which_random_baseline_they_quote(labels) -> None:
    assert "{n_allocations}" in labels["scene2"]["qaoa_note"]  # chance over every allocation, not only those that fit
    assert "{cvar_p}" in labels["scene3"]["lesson2_body"]  # 666 CZ belong to a deeper circuit
    assert "{n_qaoa_books}" in labels["scene3"]["lesson1_body"]  # medians over the sub-batch
