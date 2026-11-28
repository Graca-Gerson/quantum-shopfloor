"""Draw the project figures, each in 16:9 (1920 x 1080) and 9:16 (1080 x 1920), plus a social preview.

Every number comes from src/figures.py, which reads the result files; nothing here is typed by
hand. The output is reproducible byte for byte: no randomness, the bundled DejaVu font and no
timestamp or software tag in the PNG metadata.

Run from the repository root::

    python scripts/make_figures.py            # writes into figures/
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only; no window, same output on every system

import matplotlib.lines  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # allow "python scripts/make_figures.py" from the repository root
    sys.path.insert(0, str(ROOT))

from src import figures  # noqa: E402

DPI = 160
FORMATS = {"16x9": (1920, 1080), "9x16": (1080, 1920)}
SOCIAL_SIZE = (1280, 640)
FIGURES = ("fig1_forecast", "fig2_qaoa_vs_random", "fig3_hit_rate", "fig4_circuit_cost", "fig5_angle_defect")

# Dark surface and inks, and categorical colours validated on that surface. A colour follows its
# entity across all figures and the demo; references (registered lead time, random guessing) are grey.
SURFACE, INK, INK_2, GRID, AXIS = "#191919", "#efefef", "#9c9c9c", "#303030", "#474747"
COLOR = {
    "qaoa": "#338ced",
    "greedy_value_per_block": "#e76624",
    "earliest_due_date": "#00a888",
    "highest_risk": "#9887ef",
    "model": "#e24d8b",  # the AI forecast; never shown next to the greedy orange (too close)
    "reference": "#8a8a8a",
    "rises": "#e76624",
}
NAMES = {
    "greedy_value_per_block": "Greedy: value per block",
    "highest_risk": "Highest risk first",
    "earliest_due_date": "Earliest due date first",
    "qaoa_ideal_p1": "QAOA, ideal, p = {p}",
}


def _pct(fraction: float, digits: int = 1) -> str:
    return f"{100 * fraction:.{digits}f}%"


# --- Canvas --------------------------------------------------------------------------------------


def _canvas(
    fmt: str, title: str, subtitle: str, note: str, n_panels: int = 2, left_ticks: bool = False, legend: bool = False
):
    """Figure with a title band, ``n_panels`` plot areas and a note band, for one format.

    Panels sit side by side in 16:9 and stacked in 9:16. Category names are written above
    their marks (not as y ticks), so long names never collide with the next panel; only
    charts with a numeric y axis (``left_ticks``) reserve a margin for tick labels.
    """
    width, height = FORMATS[fmt]
    fig = plt.figure(figsize=(width / DPI, height / DPI), dpi=DPI, facecolor=SURFACE)
    tall = fmt == "9x16"
    size = {"title": 19 if tall else 22, "sub": 12.5 if tall else 13, "note": 11 if tall else 11}
    margin = 0.07 if tall else 0.06
    # Lines are broken by their measured width, so every text stays inside the margins in both formats.
    text_width = 1 - 2 * margin
    title_text = _fit(fig, title, size["title"], text_width, bold=True)
    fig.text(margin, 0.965, title_text, color=INK, fontsize=size["title"], fontweight="bold", va="top")
    sub_y = 0.965 - (0.04 if tall else 0.085) - (0.028 if tall else 0.045) * title_text.count("\n")
    sub_text = _fit(fig, subtitle, size["sub"], text_width)
    sub = fig.text(margin, sub_y, sub_text, color=INK_2, fontsize=size["sub"], va="top")
    fig.text(margin, 0.025, _fit(fig, note, size["note"], text_width), color=INK_2, fontsize=size["note"], va="bottom")
    # The plots start below the measured subtitle (and the legend band, if any), never over it.
    sub_bottom = sub.get_window_extent(fig.canvas.get_renderer()).y0 / fig.bbox.height
    fig.qs_legend_y = sub_bottom - (0.02 if tall else 0.035)
    header = (0.075 if tall else 0.12) + ((0.03 if tall else 0.05) if legend else 0.0)
    tick = 0.07 if left_ticks else 0.0
    axes = []
    if tall:  # stacked panels, full width
        plot_top, plot_bottom, gap = sub_bottom - header, 0.17, 0.09
        h = (plot_top - plot_bottom - gap * (n_panels - 1)) / n_panels
        boxes = [(margin, plot_top - (i + 1) * h - i * gap, 1 - 2 * margin, h) for i in range(n_panels)]
        tick *= 1.6
    else:  # side by side
        plot_top, plot_bottom, gap = sub_bottom - header, 0.19, 0.08
        w = (1 - 2 * margin - gap * (n_panels - 1)) / n_panels
        boxes = [(margin + i * (w + gap), plot_bottom, w, plot_top - plot_bottom) for i in range(n_panels)]
    for x, y, w, h in boxes:
        ax = fig.add_axes((x + tick, y, w - tick - 0.02, h))
        _style(ax, size["sub"])
        ax.qs_title_xy = (x, y + h + (0.025 if tall else 0.04))  # panel title sits above the block
        axes.append(ax)
    return fig, axes, size


def _fit(fig: Figure, text: str, fontsize: float, width: float, bold: bool = False) -> str:
    """Break ``text`` into lines no wider than ``width`` (a fraction of the figure), measured."""
    renderer = fig.canvas.get_renderer()
    limit = width * fig.bbox.width
    probe = fig.text(0, 0, "", fontsize=fontsize, fontweight="bold" if bold else "normal")
    lines, current = [], ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        probe.set_text(candidate)
        if current and probe.get_window_extent(renderer).width > limit:
            lines.append(current)
            current = word
        else:
            current = candidate
    lines.append(current)
    probe.remove()
    return "\n".join(lines)


def _style(ax, fontsize: float) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(1)
    ax.tick_params(colors=INK_2, labelsize=fontsize - 1.5, length=0)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def _panel_title(ax, text: str, fontsize: float) -> None:
    x, y = ax.qs_title_xy
    ax.figure.text(x, y, text, color=INK, fontsize=fontsize + 0.5, fontweight="bold", va="bottom")


def _hbars(ax, labels, values, colors, texts, fontsize, xmax) -> None:
    """Horizontal bars, top to bottom, each named above its bar, with the value at the bar's tip."""
    y = list(range(len(labels)))[::-1]
    ax.set_ylim(-0.45, len(labels) - 0.2)
    # Thin marks: at most 48 px thick whatever the panel height (twice the 24 px screen rule, for slides).
    px_per_unit = ax.get_position().height * ax.figure.bbox.height / (len(labels) + 0.25)
    ax.barh(y, values, color=colors, height=min(0.30, 48 / px_per_unit))
    for yi, value, text, label in zip(y, values, texts, labels, strict=True):
        ax.text(0, yi + 0.22, label, color=INK, fontsize=fontsize - 0.5, va="bottom", ha="left")
        ax.text(value + xmax * 0.012, yi, text, color=INK, fontsize=fontsize, va="center", fontweight="bold")
    ax.set_yticks([])
    ax.set_xlim(0, xmax)


def _save(fig: Figure, path: Path) -> None:
    # No "Software" tag and no timestamp: the same input always gives the same bytes.
    fig.savefig(path, dpi=DPI, facecolor=SURFACE, metadata={"Software": None})
    plt.close(fig)


# --- The five figures ----------------------------------------------------------------------------


def fig1_forecast(fmt: str) -> Figure:
    """Forecast: MAE and balanced accuracy of the AI against the registered lead time."""
    d = figures.forecast_data()
    fig, (mae, ba), size = _canvas(
        fmt,
        "AI predicts lead times better than the registered value",
        f"Test set: the last {100 * d['test_share']:.0f} % of orders in time, never seen in training. "
        "Example Factory (fictional).",
        "Balanced accuracy of the registered lead time is 0.50 by construction: the due date is the registered lead "
        f"time plus a buffer, so it never predicts a delay. Linear regression (not chosen on validation): MAE "
        f"{d['linear_mae']:.2f} day, balanced accuracy {d['linear_ba']:.2f}.",
    )
    labels = ["AI (gradient boosting)", "Registered lead time"]
    colors = [COLOR["model"], COLOR["reference"]]
    _hbars(
        mae,
        labels,
        [d["model_mae"], d["registered_mae"]],
        colors,
        [f"{d['model_mae']:.2f} day", f"{d['registered_mae']:.2f} days"],
        size["sub"],
        2.2,
    )
    _panel_title(mae, "Mean absolute error, days (lower is better)", size["sub"])
    _hbars(
        ba,
        labels,
        [d["model_ba"], d["registered_ba"]],
        colors,
        [f"{d['model_ba']:.2f}", f"{d['registered_ba']:.2f}"],
        size["sub"],
        1.0,
    )
    _panel_title(ba, "Balanced accuracy, 'will be late' (higher is better)", size["sub"])
    return fig


def fig2_qaoa_vs_random(fmt: str) -> Figure:
    """QAOA at p = 1 against random guessing: P(feasible) rises, P(optimum) does not."""
    d = figures.qaoa_vs_random_data()
    fig, (feas, opt), size = _canvas(
        fmt,
        "QAOA learns the rule, not the quality",
        f"Ideal simulator, p = {d['chosen_p']}, {d['n_books']} books. Each dot is one book; the white tick and the "
        "number mark the median.",
        "P(feasible): probability of an allocation that fits the overtime. P(optimum): probability of the best "
        f"allocation. Random guessing finds the optimum with probability 1/2^{d['n_orders']}, the same value in all "
        f"{d['n_books']} books. QAOA fits more often by asking for less: {d['median_mean_blocks']:.1f} blocks per "
        f"sample against {d['uniform_median_mean_blocks']:.1f} for random guessing (medians), and its most probable "
        f"fitting plan never uses more than {d['max_decision_blocks']} of the {d['capacity_blocks']} blocks.",
    )
    rows = [(f"QAOA, p = {d['chosen_p']}", COLOR["qaoa"]), ("Random guessing", COLOR["reference"])]
    _strip(
        feas,
        rows,
        [d["p_feasible"], d["uniform_p_feasible"]],
        [d["median_p_feasible"], d["median_uniform_p_feasible"]],
        [f"{d['median_p_feasible']:.2f}", f"{d['median_uniform_p_feasible']:.2f}"],
        (0, 1.08),
        size["sub"],
    )
    _panel_title(feas, "P(feasible): it fits by asking for fewer blocks", size["sub"])
    uniform = [d["uniform_p_optimum"]] * len(d["p_optimum"])
    _strip(
        opt,
        rows,
        [[100 * p for p in d["p_optimum"]], [100 * p for p in uniform]],
        [100 * d["median_p_optimum"], 100 * d["uniform_p_optimum"]],
        [_pct(d["median_p_optimum"], 3), f"{_pct(d['uniform_p_optimum'], 3)} (1/2^{d['n_orders']})"],
        (0, 2.0),
        size["sub"],
    )
    opt.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.5))  # ticks a reader can trust: 0.5 % steps
    opt.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}%"))
    _panel_title(opt, "P(optimum): no better than chance", size["sub"])
    return fig


def _strip(ax, rows, values, medians, median_texts, xlim, fontsize) -> None:
    """One row of dots per method (named above the row), a median tick and its value."""
    y = list(range(len(rows)))[::-1]
    for yi, (name, color), vals, med, text in zip(y, rows, values, medians, median_texts, strict=True):
        ax.scatter(vals, [yi] * len(vals), s=60, color=color, alpha=0.8, edgecolors=SURFACE, linewidths=1.5, zorder=3)
        ax.plot([med, med], [yi - 0.18, yi + 0.18], color=INK, linewidth=2.5, zorder=4)
        ax.text(xlim[0], yi + 0.26, name, color=INK, fontsize=fontsize - 0.5, va="bottom", ha="left")
        ax.text(med, yi - 0.24, text, color=INK, fontsize=fontsize, ha="center", va="top", fontweight="bold")
    ax.set_yticks([])
    ax.set_ylim(-0.6, len(rows) - 0.25)
    ax.set_xlim(*xlim)


def fig3_hit_rate(fmt: str) -> Figure:
    """How often each method's plan is the optimum, and the value it loses on average."""
    data = figures.hit_rate_data()
    fig, (hit, gap), size = _canvas(
        fmt,
        "A simple greedy rule wins today",
        "How often each plan is the best one, and how much value it loses against the best plan.",
        f"Rules: all {data[0]['n_books']} books. QAOA: the {data[-1]['n_books']}-book pre-registered sub-batch, "
        "its decision being the most probable allocation that fits the overtime. Earliest due date first misses "
        f"the optimum in {_pct(1 - data[2]['hit_rate'])} of the books.",
    )
    labels = [f"{NAMES[m['key']].format(p=m.get('p'))} (n = {m['n_books']})" for m in data]
    colors = [COLOR["qaoa" if m["key"] == "qaoa_ideal_p1" else m["key"]] for m in data]
    _hbars(
        hit,
        labels,
        [100 * m["hit_rate"] for m in data],
        colors,
        [_pct(m["hit_rate"]) for m in data],
        size["sub"],
        112,
    )
    _panel_title(hit, "Plan is the optimum (% of books)", size["sub"])
    _hbars(
        gap,
        labels,
        [m["mean_gap_pct"] for m in data],
        colors,
        [f"{m['mean_gap_pct']:.1f}%" for m in data],
        size["sub"],
        80,
    )
    _panel_title(gap, "Value lost against the optimum (mean %)", size["sub"])
    return fig


def fig4_circuit_cost(fmt: str) -> Figure:
    """Two-qubit gates of the QAOA circuit before routing and on the fake Heron backend."""
    d = figures.circuit_data()
    fig, (ax,), size = _canvas(
        fmt,
        "On a chip's layout the circuit gets expensive",
        f"The capacity penalty couples all {d['n_qubits']} qubits pairwise ({d['couplings']} couplings, two CZ "
        "each). A heavy-hex chip only couples neighbours, so routing adds SWAPs. Showcase book, transpiled at "
        f"level {d['optimization_level']}.",
        f"Depth after transpilation: {d['depth_p1']} for p = {d['p']}, {d['cvar_depth']} for the CVaR circuit "
        f"(p = {d['cvar_p']}, a secondary analysis decided after the primary result). Backend: {d['fake_backend']}, "
        "a noisy simulator of an IBM Heron processor.",
        n_panels=1,
    )
    labels = [
        f"QAOA p = {d['p']}, all-to-all (before routing)",
        f"QAOA p = {d['p']} on {d['fake_backend']}",
        f"CVaR p = {d['cvar_p']} on {d['fake_backend']}",
    ]
    values = [d["logical_two_qubit_gates_p1"], d["two_qubit_gates_p1"], d["cvar_two_qubit_gates"]]
    _hbars(ax, labels, values, [COLOR["qaoa"]] * 3, [f"{v} CZ" for v in values], size["sub"], 800)
    _panel_title(ax, "Two-qubit (CZ) gates per circuit", size["sub"])
    return fig


def fig5_angle_defect(fmt: str) -> Figure:
    """Transparency: the first ideal run and the corrected, official one."""
    d = figures.defect_data()
    before, after = d["before"], d["after"]
    fig, (first, fixed), size = _canvas(
        fmt,
        "A mistake I made, found by a test and corrected",
        f"Best expected energy per book for p = {', '.join(map(str, d['p_values']))}. Depth p + 1 contains depth p, "
        "so the energy can never rise.",
        "Cause: the search drew β from [0, π/2], half its period; corrected to [0, π). Median P(optimum) at "
        f"p = {d['p_values'][0]}: {_pct(before['median_p_optimum'], 3)} (first run) and "
        f"{_pct(after['median_p_optimum'], 3)} (official), against {_pct(after['uniform_p_optimum'], 3)} for random "
        "guessing: the verdict moved only because the median crossed chance by a margin indistinguishable from it, "
        f"so {before['verdict']} → {after['verdict']} by the letter of the table, not a success. "
        "Both runs are kept in results/.",
        left_ticks=True,
        legend=True,
    )
    for ax, run, name in ((first, before, "First run (withdrawn)"), (fixed, after, "Corrected run (OFFICIAL)")):
        for energies in run["energies"]:
            rises = any(b > a + 1e-9 for a, b in zip(energies, energies[1:], strict=False))
            color, z = (COLOR["rises"], 3) if rises else (COLOR["reference"], 2)
            ax.plot(d["p_values"], energies, color=color, linewidth=2, alpha=0.9, zorder=z, solid_capstyle="round")
        ax.set_xticks(d["p_values"], [f"p = {p}" for p in d["p_values"]], color=INK)
        ax.grid(axis="y", color=GRID, linewidth=1)
        ax.grid(axis="x", visible=False)
        ax.set_xlim(d["p_values"][0] - 0.15, d["p_values"][-1] + 0.15)
        _panel_title(ax, f"{name}: rises in {run['non_monotone']} of {len(run['energies'])}", size["sub"])
    shared = [e for run in (before, after) for book in run["energies"] for e in book]
    for ax in (first, fixed):
        ax.set_ylim(min(shared) - 0.1, max(shared) + 0.1)
    for ax in (first, fixed):
        ax.spines["left"].set_visible(True)
        ax.spines["left"].set_color(AXIS)
        ax.set_ylabel("best expected energy (normalised)", color=INK_2, fontsize=size["note"])
    # Legend outside the plots, under the subtitle, so it never covers a line.
    handles = [
        matplotlib.lines.Line2D(
            [], [], color=COLOR["rises"], linewidth=3, label="energy rises with p: the search failed"
        ),
        matplotlib.lines.Line2D([], [], color=COLOR["reference"], linewidth=3, label="energy falls or stays"),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(first.qs_title_xy[0], fig.qs_legend_y),
        frameon=False,
        labelcolor=INK,
        fontsize=size["note"],
        ncol=2,
        handlelength=1.6,
        borderaxespad=0,
    )
    return fig


def social_preview() -> Figure:
    """1280 x 640 card for the repository's social preview."""
    w, h = SOCIAL_SIZE
    fig = plt.figure(figsize=(w / DPI, h / DPI), dpi=DPI, facecolor=SURFACE)
    fc, qr, hits = figures.forecast_data(), figures.qaoa_vs_random_data(), figures.hit_rate_data()
    greedy = next(m for m in hits if m["key"] == "greedy_value_per_block")
    edd = next(m for m in hits if m["key"] == "earliest_due_date")  # the greedy rule is never quoted alone
    fig.text(0.06, 0.86, "quantum-shopfloor", color=INK_2, fontsize=11, va="top")
    fig.text(
        0.06,
        0.74,
        "AI predicts. Quantum doesn't decide yet,\nand I measured why.",
        color=INK,
        fontsize=19,
        fontweight="bold",
        va="top",
        linespacing=1.25,
    )
    facts = [
        f"AI: {fc['model_mae']:.2f}-day lead-time error vs {fc['registered_mae']:.2f} for the registered value",
        f"QAOA (ideal, median of {qr['n_books']} books): P(optimum) {_pct(qr['median_p_optimum'], 3)} vs "
        f"{_pct(qr['uniform_p_optimum'], 3)} random",
        f"Greedy rule: optimal in {_pct(greedy['hit_rate'])} of books (earliest due date: {_pct(edd['hit_rate'])})",
    ]
    for i, text in enumerate(facts):
        y = 0.36 - i * 0.1
        # Neutral round bullets: each line names its subject, so no colour has to carry identity here.
        fig.add_artist(
            matplotlib.lines.Line2D([0.072], [y], marker="o", markersize=7, color=INK_2, transform=fig.transFigure)
        )
        fig.text(0.095, y, text, color=INK, fontsize=11, va="center")
    fig.text(
        0.06,
        0.05,
        "Example Factory is fictional; synthetic data. No quantum advantage claimed.",
        color=INK_2,
        fontsize=9,
        va="bottom",
    )
    return fig


def render_all(out_dir: Path) -> list[Path]:
    """Write every figure in both formats, and the social preview.

    Parameters
    ----------
    out_dir : pathlib.Path
        Destination folder (created if needed).

    Returns
    -------
    list of pathlib.Path
        The files written.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name in FIGURES:
        draw = globals()[name]
        for fmt in FORMATS:
            path = out_dir / f"{name}_{fmt}.png"
            _save(draw(fmt), path)
            written.append(path)
    path = out_dir / "social_preview.png"
    _save(social_preview(), path)
    written.append(path)
    return written


if __name__ == "__main__":
    for written_path in render_all(ROOT / "figures"):
        print(f"wrote {written_path.relative_to(ROOT).as_posix()}")
