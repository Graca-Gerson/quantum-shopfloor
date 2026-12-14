"""Draw the management figures (16:9, 1920 x 1080): macro process, Ishikawa, GUT matrix and RACI.

Every word and number comes from ``docs/management/tasks.csv`` and ``docs/management/diagrams.toml``
through :mod:`src.management`; nothing is typed here. The surface, inks and categorical colours
are the ones of ``scripts/make_figures.py``, already checked for colour-vision deficiencies, and
the output is reproducible byte for byte (same rules as the project figures).

Run from the repository root::

    python scripts/make_management_figures.py      # writes into docs/management/figures/
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only; no window, same output on every system

import matplotlib.lines  # noqa: E402
import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # allow "python scripts/make_management_figures.py" from the repository root
    sys.path.insert(0, str(ROOT))

from scripts.make_figures import AXIS, COLOR, DPI, GRID, INK, INK_2, SURFACE, _fit, _save  # noqa: E402
from src import management  # noqa: E402

SIZE = (1920, 1080)
FIGURES = ("macro_process", "ishikawa", "gut_matrix", "raci")
DARK_INK = "#0b0b0b"  # letters on filled cells: dark ink on the bright fills keeps the contrast high

# RACI: one colour per letter, from the validated categorical set. The letter is always printed on
# the cell, so the colour is never the only cue (colour-vision deficiencies, grey-scale printing).
RACI_FILL = {
    "R": COLOR["qaoa"],
    "A": COLOR["greedy_value_per_block"],
    "A/R": COLOR["greedy_value_per_block"],
    "C": COLOR["earliest_due_date"],
    "I": COLOR["highest_risk"],
}
# Ishikawa: filled, half and hollow circles say whether the project models each cause.
MODELED_MARK = {"yes": "●", "partly": "◐", "no": "○"}


def gut_colour(status: str) -> str:
    """Bar colour of a risk in the GUT chart.

    Parameters
    ----------
    status : str
        Risk status from ``tasks.csv``.

    Returns
    -------
    str
        The reference grey for a closed risk (history, no longer acted on); blue otherwise.
    """
    return COLOR["reference"] if status == "closed" else COLOR["qaoa"]


# The colour says whether a risk is still tracked; the label names any status other than open.
GUT_SUBTITLE = (
    "Score = gravity x urgency x tendency, 1 to 5 each (maximum 125). "
    "Blue: open or mitigated. Grey: closed, listed last."
)


def gut_label(row: dict) -> str:
    """Text above a GUT bar: rank, code and title, plus the status when it is not open.

    Parameters
    ----------
    row : dict
        One row of :func:`src.management.gut_rows` (``rank``, ``code``, ``title``, ``status``).

    Returns
    -------
    str
        For example ``"3. R3 · Title — mitigated"``; an open risk has no suffix.
    """
    suffix = "" if row["status"] == "open" else f" — {row['status']}"
    return f"{row['rank']}. {row['code']} · {row['title']}{suffix}"


def _figure(title: str, subtitle: str, note: str) -> Figure:
    """Blank 16:9 figure with the title band and the note band of the project figures."""
    width, height = SIZE
    fig = plt.figure(figsize=(width / DPI, height / DPI), dpi=DPI, facecolor=SURFACE)
    margin = 0.05
    title_text = _fit(fig, title, 22, 1 - 2 * margin, bold=True)
    fig.text(margin, 0.955, title_text, color=INK, fontsize=22, fontweight="bold", va="top")
    fig.text(margin, 0.885, _fit(fig, subtitle, 13, 1 - 2 * margin), color=INK_2, fontsize=13, va="top")
    note_text = _fit(fig, note, 11, 1 - 2 * margin)
    if "\n" in title_text + note_text:
        # The subtitle and the plot bands sit at fixed heights between a one-line title and a one-line note.
        raise ValueError(f"title or note does not fit on one line: {title!r} / {note!r}")
    fig.text(margin, 0.025, note_text, color=INK_2, fontsize=11, va="bottom")
    return fig


def _box(fig: Figure, x: float, y: float, w: float, h: float, edge: str, text: str, fontsize: float) -> None:
    """Draw a rounded box in figure coordinates with ``text`` wrapped to its width and centred."""
    fig.patches.append(
        matplotlib.patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.004,rounding_size=0.008",
            transform=fig.transFigure,
            facecolor=SURFACE,
            edgecolor=edge,
            linewidth=1.6,
        )
    )
    fig.text(
        x + w / 2,
        y + h / 2,
        _fit(fig, text, fontsize, w - 0.012),
        color=INK,
        fontsize=fontsize,
        ha="center",
        va="center",
        linespacing=1.25,
    )


def _arrow(fig: Figure, x0: float, x1: float, y: float) -> None:
    fig.patches.append(
        matplotlib.patches.FancyArrowPatch(
            (x0, y), (x1, y), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=12, color=AXIS, linewidth=1.4
        )
    )


def macro_process() -> Figure:
    """Project process on top; the business process AS IS and TO BE below, with what changes."""
    mp = management.load_diagrams()["macro_process"]
    fig = _figure(
        "Macro process: the project and the daily plan",
        "Top: the project, step by step. Bottom: the fictional factory's daily overtime decision, today (AS IS) "
        "and with the forecast and the value per block (TO BE).",
        "AS IS: the daily decision today. TO BE: with the forecast and the value per block; QAOA stays an experiment.",
    )
    # Bands from top to bottom: (label, steps, text key, detail key, box edge, box bottom, box height).
    rows = [
        ("Project process", mp["project"], "step", None, INK_2, 0.59, 0.15),
        ("Business AS IS", mp["as_is"], "step", "problem", COLOR["reference"], 0.41, 0.09),
        ("Business TO BE", mp["to_be"], "step", "change", INK, 0.185, 0.10),
    ]
    left, right = 0.05, 0.95
    for label, steps, key, detail, edge, box_y, h in rows:
        fig.text(left, box_y + h + 0.018, label, color=INK, fontsize=13.5, fontweight="bold", va="bottom")
        n = len(steps)
        gap = 0.018
        w = (right - left - gap * (n - 1)) / n
        for i, s in enumerate(steps):
            x = left + i * (w + gap)
            _box(fig, x, box_y, w, h, edge, f"{i + 1}. {s[key]}", 10.5 if n > 5 else 11.5)
            if i < n - 1:
                _arrow(fig, x + w + 0.002, x + w + gap - 0.002, box_y + h / 2)
            if detail is not None:
                text = _fit(fig, s[detail], 10, w - 0.004)
                fig.text(x + 0.002, box_y - 0.012, text, color=INK_2, fontsize=10, va="top", linespacing=1.25)
    return fig


def ishikawa() -> Figure:
    """Fishbone of the 6M with each cause marked as modeled, partly modeled or left out."""
    d = management.load_diagrams()["ishikawa"]
    marks = "   ".join(
        f"{MODELED_MARK[k]} {label}"
        for k, label in (("yes", "modeled"), ("partly", "partly modeled"), ("no", "left out"))
    )
    fig = _figure(
        "Ishikawa (6M): why orders end up late in the daily plan",
        f"Causes by category, and whether this project models them:   {marks}",
        "Fictional Example Factory. The generator simulates the modeled causes; "
        "the others are out of scope on purpose.",
    )
    spine_y, spine_x0, spine_x1 = 0.47, 0.04, 0.80
    fig.add_artist(matplotlib.lines.Line2D([spine_x0, spine_x1], [spine_y, spine_y], color=INK_2, linewidth=2.2))
    _box(fig, spine_x1 + 0.005, spine_y - 0.07, 0.145, 0.14, COLOR["greedy_value_per_block"], d["effect"], 13)
    categories = d["category"]
    xs = (0.06, 0.31, 0.56)  # left edge of each column of causes
    for i, category in enumerate(categories):
        top = i < 3
        x = xs[i % 3]
        bone_end = x + 0.235  # the bone starts right of the widest cause line, never through it
        y_far = 0.80 if top else 0.14
        fig.add_artist(
            matplotlib.lines.Line2D([bone_end - 0.06, bone_end], [y_far, spine_y], color=AXIS, linewidth=1.8)
        )
        label_y = y_far + (0.012 if top else -0.012)
        fig.text(x, label_y, category["name"], color=INK, fontsize=14, fontweight="bold", va="bottom" if top else "top")
        lines = [f"{MODELED_MARK[c['modeled']]} {_fit(fig, c['text'], 10.5, 0.15)}" for c in category["causes"]]
        text = "\n".join(line.replace("\n", "\n    ") for line in lines)
        fig.text(
            x,
            y_far - 0.035 if top else y_far + 0.035,
            text,
            color=INK,
            fontsize=10.5,
            va="top" if top else "bottom",
            linespacing=1.3,
        )
    return fig


def gut_note() -> str:
    """Note under the GUT figure: the day the scores were set and the day of the statuses."""
    scored = management.scores_as_of().isoformat()
    as_of = management.plan_as_of().isoformat()
    return (
        f"Scores as assessed on {scored}; statuses as of {as_of}. Author's judgement, "
        "recorded in docs/management/tasks.csv."
    )


def gut_matrix() -> Figure:
    """Risks ranked by GUT score, one bar each, with the three notes written at the tip."""
    rows = management.gut_rows(management.load_records())
    top = management.GUT_MAX**3
    fig = _figure(
        "GUT matrix: which project risk to act on first",
        GUT_SUBTITLE,
        gut_note(),
    )
    ax = fig.add_axes((0.05, 0.13, 0.88, 0.66))
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=11, length=0)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    y = list(range(len(rows)))[::-1]
    ax.barh(y, [r["score"] for r in rows], color=[gut_colour(r["status"]) for r in rows], height=0.34)
    for yi, r in zip(y, rows, strict=True):
        ax.text(0, yi + 0.24, gut_label(r), color=INK, fontsize=12, va="bottom")
        ax.text(
            r["score"] + 1.2,
            yi,
            f"{r['score']} = {r['gravity']} x {r['urgency']} x {r['tendency']}",
            color=INK,
            fontsize=12,
            fontweight="bold",
            va="center",
        )
    ax.set_yticks([])
    ax.set_xlim(0, top)
    ax.set_ylim(-0.5, len(rows) - 0.15)
    return fig


def raci() -> Figure:
    """RACI grid: activities in rows, roles in columns, a coloured cell with its letter per role."""
    d = management.load_diagrams()["raci"]
    roles, activities = d["roles"], d["activity"]
    fig = _figure(
        "RACI: who does what in this one-person project",
        "R responsible · A accountable · C consulted · I informed · A/R accountable and doing the work. "
        "Roles, not people: the author holds the product-owner and developer roles.",
        "Every pull request passes an independent review before the merge. Empty cell: no part.",
    )
    left, top, bottom = 0.05, 0.80, 0.10
    name_w = 0.36
    col_w = (0.95 - left - name_w) / len(roles)
    row_h = (top - bottom) / (len(activities) + 1)
    for j, role in enumerate(roles):
        x = left + name_w + j * col_w
        fig.text(
            x + col_w / 2,
            top - row_h / 2,
            _fit(fig, role, 11, col_w - 0.01),
            color=INK,
            fontsize=11,
            fontweight="bold",
            ha="center",
            va="center",
            linespacing=1.2,
        )
    for i, activity in enumerate(activities):
        y = top - (i + 2) * row_h
        fig.text(left, y + row_h / 2, activity["name"], color=INK, fontsize=11.5, va="center")
        fig.add_artist(matplotlib.lines.Line2D([left, 0.95], [y, y], color=GRID, linewidth=1))
        for j, cell in enumerate(activity["letters"]):
            if cell == "-":
                continue
            x = left + name_w + j * col_w
            fig.patches.append(
                matplotlib.patches.FancyBboxPatch(
                    (x + col_w * 0.3, y + row_h * 0.14),
                    col_w * 0.4,
                    row_h * 0.72,
                    boxstyle="round,pad=0,rounding_size=0.006",
                    transform=fig.transFigure,
                    facecolor=RACI_FILL[cell],
                    edgecolor="none",
                )
            )
            fig.text(
                x + col_w / 2,
                y + row_h / 2,
                cell,
                color=DARK_INK,
                fontsize=12,
                fontweight="bold",
                ha="center",
                va="center",
            )
    return fig


def render_all(out_dir: Path) -> list[Path]:
    """Write every management figure.

    Parameters
    ----------
    out_dir : pathlib.Path
        Destination folder (created if needed).

    Returns
    -------
    list of pathlib.Path
        The files written, one per name in :data:`FIGURES`.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    drawers = {"macro_process": macro_process, "ishikawa": ishikawa, "gut_matrix": gut_matrix, "raci": raci}
    written = []
    for name in FIGURES:
        path = out_dir / f"{name}.png"
        _save(drawers[name](), path)
        written.append(path)
    return written


if __name__ == "__main__":
    for written_path in render_all(management.MANAGEMENT_DIR / "figures"):
        print(f"wrote {written_path.relative_to(ROOT).as_posix()}")
