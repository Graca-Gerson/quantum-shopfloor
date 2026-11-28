"""The "Plano do dia" demo: a vertical (1080 x 1920) page in three scenes, for the video.

This file only lays things out. Every number comes from results/demo_plan.json through
src/demo.py, and every text from app/labels_pt.toml; a test fails if either is typed here.

Run from the repository root::

    streamlit run app/streamlit_app.py            # then open ?cena=1, ?cena=2 or ?cena=3
"""

from __future__ import annotations

import html
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # "streamlit run app/streamlit_app.py" puts only app/ on the path
    sys.path.insert(0, str(ROOT))

from src import demo  # noqa: E402

# Colours follow the entity across the demo and the figures (validated categorical slots on the
# dark surface); references such as the random plan are grey, so the compared methods stand out.
SERIES = {
    "qaoa_ideal_p1": "#338ced",
    "greedy_value_per_block": "#e76624",
    "earliest_due_date": "#00a888",
    "random": "#9c9c9c",
}
# Both risks are AI predictions, so both wear the AI's colour (as in the forecast figure): the full
# step for the risk without overtime, a light step of the same hue for the risk with it.
RISK_WITHOUT, RISK_WITH = "#e24d8b", "#f5b3cf"

CSS = """
<style>
:root { --surface: #191919; --plane: #0b0b0b; --ink: #efefef; --ink-2: #9c9c9c; --hair: #303030;
        --axis: #474747; --good: #53c556; }
.stApp { background: var(--plane); }
header[data-testid="stHeader"], footer, #MainMenu, [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"] { display: none !important; }
.block-container { max-width: 1080px !important; padding: 36px 56px 24px !important; }
.qs, .qs * { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; color: var(--ink); }
.qs-top { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 8px; }
.qs-factory { font-size: 30px; font-weight: 600; letter-spacing: 0.02em; }
.qs-thesis { font-size: 50px; line-height: 1.16; font-weight: 700; margin: 10px 0 26px; }
.qs-h { font-size: 40px; font-weight: 650; margin: 0 0 10px; }
.qs .qs-p { font-size: 30px !important; line-height: 1.35 !important; color: var(--ink); margin: 0 0 16px; }
.qs .qs-small { font-size: 26px !important; line-height: 1.35 !important; color: var(--ink-2); margin: 12px 0 0; }
.qs-card { background: var(--surface); border-radius: 18px; padding: 18px 26px; margin: 0 0 12px; }
.qs-row { display: grid; grid-template-columns: 1fr auto; gap: 4px 18px; align-items: baseline; }
.qs-id { font-size: 32px; font-weight: 650; }
.qs-meta { font-size: 25px; color: var(--ink-2); }
.qs-risk { font-size: 32px; font-weight: 600; text-align: right; white-space: nowrap; }
.qs-track { position: relative; height: 12px; background: var(--hair); border-radius: 6px; margin: 12px 0 2px; }
.qs-bar { position: absolute; left: 0; top: 0; height: 12px; border-radius: 0 6px 6px 0; }
.qs-legend { display: flex; gap: 28px; font-size: 26px; color: var(--ink-2); margin: 0 0 14px; }
.qs-key { display: inline-block; width: 26px; height: 12px; border-radius: 6px; margin-right: 10px; }
.qs-plan-name { font-size: 34px; font-weight: 650; display: flex; align-items: center; gap: 14px; }
.qs-dot { width: 18px; height: 18px; border-radius: 50%; flex: none; }
.qs-loss { font-size: 56px; font-weight: 700; line-height: 1; text-align: right; }
.qs-loss-label { font-size: 22px; color: var(--ink-2); text-align: right; }
.qs-chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
.qs-chip { font-size: 24px; padding: 4px 12px; border-radius: 10px; background: var(--hair); }
.qs-best { font-size: 24px; color: var(--good); font-weight: 600; margin-left: 6px; }
.qs-ref { display: flex; justify-content: space-between; font-size: 27px; color: var(--ink-2); margin: 4px 0 18px; }
.qs-lesson-n { font-size: 26px; color: var(--ink-2); font-weight: 600; }
.qs-lesson-t { font-size: 36px; font-weight: 700; margin: 4px 0 10px; }
.qs-foot { font-size: 24px; color: var(--ink-2); border-top: 1px solid var(--hair);
           padding-top: 16px; margin-top: 26px; }
div[data-testid="stButtonGroup"] button p { font-size: 24px !important; }
</style>
"""


def _e(text: str) -> str:
    return html.escape(text, quote=True)


def _scene_index(raw: str | None, n_scenes: int) -> int:
    """Scene from the ``cena`` query parameter (1-based); anything else shows the first."""
    if raw is not None and raw.isdigit() and 1 <= int(raw) <= n_scenes:
        return int(raw) - 1
    return 0


def _header(labels: dict) -> str:
    # The scene name is already on the picker above, so the header carries only the factory.
    return (
        f'<div class="qs-top"><span class="qs-factory">{_e(labels["factory"])}</span></div>'
        f'<div class="qs-thesis">{_e(labels["thesis"])}</div>'
    )


def _scene_orders(plan: dict, labels: dict, values: dict) -> str:
    s1 = labels["scene1"]
    parts = [
        f'<div class="qs-h">{_e(s1["title"].format(**values))}</div>',
        f'<p class="qs-p">{_e(s1["setup"].format(**values))}</p>',
        f'<div class="qs-legend"><span>{_e(s1["risk_header"])}:</span>'
        f'<span><i class="qs-key" style="background:{RISK_WITHOUT}"></i>{_e(s1["risk_without"])}</span>'
        f'<span><i class="qs-key" style="background:{RISK_WITH}"></i>{_e(s1["risk_with"])}</span></div>',
    ]
    for row in demo.order_rows(plan, labels):
        # Two bars on one 0-100 % track: the risk without overtime and, on top, the risk with it.
        parts.append(
            '<div class="qs-card"><div class="qs-row">'
            f'<span class="qs-id">{_e(row["order_id"])}</span>'
            f'<span class="qs-risk">{_e(row["risk_without"])} → {_e(row["risk_with"])}</span>'
            f'<span class="qs-meta">{_e(row["meta"])}</span><span></span></div>'
            '<div class="qs-track">'
            f'<div class="qs-bar" style="width:{100 * row["risk_without_value"]:.2f}%;background:{RISK_WITHOUT}"></div>'
            f'<div class="qs-bar" style="width:{100 * row["risk_with_value"]:.2f}%;background:{RISK_WITH}"></div>'
            "</div></div>"
        )
    parts.append(f'<p class="qs-small">{_e(s1["ai_note"].format(**values))}</p>')
    parts.append(f'<p class="qs-p" style="margin-top:22px;font-weight:600">{_e(s1["question"].format(**values))}</p>')
    return "".join(parts)


def _scene_plans(plan: dict, labels: dict, values: dict) -> str:
    s2 = labels["scene2"]
    scale = plan["loss_without_overtime"]  # every loss bar is drawn against "no overtime at all"
    parts = [
        f'<div class="qs-h">{_e(s2["title"].format(**values))}</div>',
        f'<div class="qs-ref"><span>{_e(s2["no_overtime"].format(**values))}</span>'
        f"<span>{_e(s2['optimum'].format(**values))}</span></div>",
    ]
    for card in demo.plan_cards(plan):
        key, color = card["key"], SERIES[card["key"]]
        blocks = (
            labels["card"]["blocks"].format(**{**values, **card})
            if card["blocks_used"] is not None
            else s2["random_blocks"]
        )
        best = f'<span class="qs-best"> · ✓ {_e(s2["best_badge"])}</span>' if card["matches_optimum"] else ""
        chips = "".join(f'<span class="qs-chip">{_e(order_id)}</span>' for order_id in card["orders"])
        extra = f'<p class="qs-small">{_e(s2["qaoa_note"].format(**values))}</p>' if key == "qaoa_ideal_p1" else ""
        parts.append(
            '<div class="qs-card"><div class="qs-row">'
            f'<span class="qs-plan-name"><i class="qs-dot" style="background:{color}"></i>'
            f"{_e(labels['plans'][key].format(**values))}</span>"
            f'<span class="qs-loss">{_e(card["loss"])}</span>'
            f'<span class="qs-meta">{_e(labels["plan_notes"][key])} · {_e(blocks)}{best}</span>'
            f'<span class="qs-loss-label">{_e(s2["loss_label"])}</span></div>'
            f'<div class="qs-track"><div class="qs-bar" style="width:{100 * card["loss_value"] / scale:.2f}%;'
            f'background:{color}"></div></div>'
            f'<div class="qs-chips">{chips}</div>{extra}</div>'
        )
    parts.append(f'<p class="qs-small">{_e(s2["loss_note"])} {_e(s2["showcase_note"])}</p>')
    return "".join(parts)


def _scene_lessons(labels: dict, values: dict) -> str:
    s3 = labels["scene3"]
    parts = [
        f'<div class="qs-h">{_e(s3["title"])}</div>',
        f'<p class="qs-small" style="margin:0 0 18px">{_e(s3["scope"].format(**values))}</p>',
    ]
    for n in (1, 2, 3):
        parts.append(
            f'<div class="qs-card"><div class="qs-lesson-n">{n}</div>'
            f'<div class="qs-lesson-t">{_e(s3[f"lesson{n}_title"])}</div>'
            f'<p class="qs-p" style="margin:0">{_e(s3[f"lesson{n}_body"].format(**values))}</p></div>'
        )
    parts.append(f'<p class="qs-p" style="margin-top:22px">{_e(s3["closing"])}</p>')
    return "".join(parts)


def main() -> None:
    """Render the scene chosen by the ``cena`` query parameter (default: the first)."""
    labels, plan = demo.load_labels(), demo.load_plan()
    values = demo.display_values(plan)
    st.set_page_config(page_title=labels["page_title"], layout="centered", initial_sidebar_state="collapsed")
    st.markdown(CSS, unsafe_allow_html=True)

    names = labels["scene_names"]
    scene = _scene_index(st.query_params.get("cena"), len(names))
    picked = st.segmented_control(
        labels["scene_picker"],
        options=list(range(len(names))),
        format_func=lambda i: names[i],
        default=scene,
        label_visibility="collapsed",
    )
    if picked is not None and picked != scene:
        scene = picked
        st.query_params["cena"] = str(scene + 1)

    body = [_scene_orders(plan, labels, values), _scene_plans(plan, labels, values), _scene_lessons(labels, values)]
    st.markdown(
        f'<div class="qs">{_header(labels)}{body[scene]}'
        f'<div class="qs-foot">{_e(labels["fictional_note"])}</div></div>',
        unsafe_allow_html=True,
    )


main()
