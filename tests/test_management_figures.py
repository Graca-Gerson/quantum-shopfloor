"""Tests of the management figures: sizes, reproducibility and drift of the committed PNGs."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np
import pytest

from src import management

ROOT = Path(__file__).resolve().parents[1]
FIGURE_DIR = management.MANAGEMENT_DIR / "figures"


@pytest.fixture(scope="module")
def rendered(tmp_path_factory) -> Path:
    from scripts import make_management_figures

    out = tmp_path_factory.mktemp("management_figures")
    make_management_figures.render_all(out)
    return out


def test_every_management_figure_is_written_in_16x9(rendered) -> None:
    from scripts import make_management_figures

    names = sorted(p.name for p in rendered.glob("*.png"))
    assert names == sorted(f"{name}.png" for name in make_management_figures.FIGURES)
    for path in rendered.glob("*.png"):
        height, width = mpimg.imread(path).shape[:2]
        assert (width, height) == (1920, 1080), path.name


def test_management_rendering_is_reproducible_byte_for_byte(rendered, tmp_path) -> None:
    from scripts import make_management_figures

    make_management_figures.render_all(tmp_path)
    for path in sorted(rendered.glob("*.png")):
        assert (tmp_path / path.name).read_bytes() == path.read_bytes(), path.name


def test_committed_management_figures_match_the_sources(rendered) -> None:
    # Drift guard: the PNGs in docs/management/figures/ show exactly what tasks.csv and diagrams.toml say.
    for path in sorted(rendered.glob("*.png")):
        committed = FIGURE_DIR / path.name
        assert committed.exists(), f"{path.name} missing; run: python scripts/make_management_figures.py"
        assert np.array_equal(mpimg.imread(committed), mpimg.imread(path)), path.name


def test_raci_cells_get_one_colour_per_letter() -> None:
    from scripts import make_management_figures

    colours = make_management_figures.RACI_FILL
    assert set(colours) == set(management.RACI_CELLS) - {"-"}
    # A/R shares the accountable colour: the letters on the cell tell them apart, not the colour alone.
    assert colours["A/R"] == colours["A"]
    assert len({colours[c] for c in ("R", "A", "C", "I")}) == 4


def test_gut_bar_colour_marks_closed_risks_as_reference() -> None:
    from scripts import make_figures, make_management_figures

    assert make_management_figures.gut_colour("closed") == make_figures.COLOR["reference"]
    assert make_management_figures.gut_colour("open") != make_figures.COLOR["reference"]


def test_gut_label_names_every_status_except_open() -> None:
    # A mitigated risk keeps the blue bar of a risk still tracked, so its label must say it is
    # mitigated; otherwise the chart would show it as open.
    from scripts import make_management_figures

    row = {"rank": 3, "code": "R3", "title": "Some risk"}
    assert make_management_figures.gut_label({**row, "status": "open"}) == "3. R3 · Some risk"
    for status in ("mitigated", "closed"):
        assert make_management_figures.gut_label({**row, "status": status}) == f"3. R3 · Some risk — {status}"


def test_gut_subtitle_names_the_statuses_behind_each_colour() -> None:
    from scripts import make_management_figures

    statuses = set(management.STATUSES["risk"])
    grey = make_management_figures.gut_colour("closed")
    blue = {s for s in statuses if make_management_figures.gut_colour(s) != grey}
    for status in statuses:
        assert status in make_management_figures.GUT_SUBTITLE, status
    assert blue == {"open", "mitigated"}


def test_a_title_or_note_longer_than_one_line_is_refused() -> None:
    # The bands of every figure sit at fixed heights; a wrapped title or note would overlap them.
    from scripts import make_management_figures

    with pytest.raises(ValueError, match="one line"):
        make_management_figures._figure("Short title", "Subtitle", "word " * 120)
    with pytest.raises(ValueError, match="one line"):
        make_management_figures._figure("word " * 40, "Subtitle", "Short note")


def test_gut_note_dates_the_scores_with_the_last_assessment() -> None:
    from scripts import make_management_figures

    # The scores and the statuses have dates of their own: the scores were last set on 2026-12-02
    # (R6 re-scored), the statuses as of the day of the plan.
    note = make_management_figures.gut_note()
    scored, as_of = management.scores_as_of(), management.plan_as_of()
    assert scored == dt.date(2026, 12, 2) and scored <= as_of
    assert f"Scores as assessed on {scored.isoformat()}; statuses as of {as_of.isoformat()}" in note
    assert "2026-11-29" not in note
