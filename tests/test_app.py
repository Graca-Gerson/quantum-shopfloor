"""The Streamlit demo renders every scene, and shows only texts and numbers from the plan.

Uses Streamlit's own headless test runner (no browser, no server, no network).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src import demo

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "streamlit_app.py"


def _render(scene: str | None = None) -> tuple[AppTest, str]:
    at = AppTest.from_file(str(APP), default_timeout=60)
    if scene is not None:
        at.query_params["cena"] = scene
    at.run()
    assert not at.exception, at.exception
    html = "\n".join(m.value for m in at.markdown)
    return at, html


@pytest.fixture(scope="module")
def plan() -> dict:
    return demo.load_plan()


@pytest.fixture(scope="module")
def values(plan) -> dict:
    return demo.display_values(plan)


@pytest.mark.parametrize("scene", [None, "1", "2", "3"])
def test_every_scene_shows_the_thesis_and_the_fictional_note(scene) -> None:
    labels = demo.load_labels()
    _, html = _render(scene)
    assert labels["thesis"] in html
    assert labels["fictional_note"] in html


def test_scene_1_lists_the_seven_orders_with_their_predicted_risks(plan, values) -> None:
    _, html = _render("1")
    for row in demo.order_rows(plan, demo.load_labels()):
        assert row["order_id"] in html and row["risk_without"] in html and row["risk_with"] in html
    assert values["forecast_mae_days"] in html and values["registered_mae_days"] in html
    assert values["plan_date"] in html


def test_scene_2_compares_the_four_plans_with_their_losses(plan, values) -> None:
    labels = demo.load_labels()
    _, html = _render("2")
    for card in demo.plan_cards(plan):
        assert labels["plans"][card["key"]].format(**values) in html and card["loss"] in html
    assert values["optimum_loss"] in html and values["loss_without_overtime"] in html
    assert values["qaoa_p_optimum"] in html and values["uniform_p_optimum"] in html


def test_scene_3_quotes_the_three_measured_lessons(values) -> None:
    _, html = _render("3")
    for key in (
        "qaoa_median_p_feasible",
        "uniform_median_p_feasible",
        "qaoa_median_p_optimum",
        "uniform_p_optimum",
        "two_qubit_gates_p1",
        "depth_p1",
        "greedy_hit_rate",
        "edd_miss_rate",
    ):
        assert values[key] in html, key


def test_an_unknown_scene_falls_back_to_the_first() -> None:
    _, first = _render("1")
    _, unknown = _render("9")
    assert unknown == first


def test_the_app_has_no_screen_text_or_result_number_of_its_own() -> None:
    # The UI only lays out: Portuguese texts live in app/labels_pt.toml, numbers in the plan.
    source = APP.read_text(encoding="utf-8")
    strings = re.findall(r'"([^"\n]*)"', source)
    accented = [s for s in strings if re.search(r"[áàâãéêíóôõúç]", s, re.I)]
    assert accented == []
    for number in ("0,88", "0,59", "0,783", "194", "88,5", "85,5", "1,01", "1,63", "7,55", "2,61"):
        assert number not in source, number


def test_the_demo_sends_no_usage_statistics() -> None:
    import tomllib

    config = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert config["browser"]["gatherUsageStats"] is False
    assert config["theme"]["primaryColor"].lower() not in {"#ff4b4b", "#dc3c3d"}  # no alert red on the picker
