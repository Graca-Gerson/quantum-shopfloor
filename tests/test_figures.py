"""Tests for the figures: every plotted number comes from a result file, and rendering is reproducible.

src/figures.py extracts what each figure shows; scripts/make_figures.py draws it. These tests tie
each extracted number to its source and check the files the script writes (two formats each).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import statistics
import subprocess
from pathlib import Path

import matplotlib
import matplotlib.image as mpimg
import matplotlib.text
import numpy as np
import pytest

from src import figures, order_book, qaoa, qubo

ROOT = Path(__file__).resolve().parents[1]
FIRST_RUN_COMMIT = "6979d34"  # the ideal run before the angle-search correction (plan's change log)
FIRST_RUN_SHA256 = "58038f4768aeea3f3ab21ba89697a332ee5c316de6efce38284eac6a6145b71c"  # of that commit's file


def _result(name: str) -> dict:
    return json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf-8"))


# --- 1. Forecast --------------------------------------------------------------------------------


def test_forecast_figure_uses_the_test_metrics() -> None:
    m = _result("forecast_metrics")["test_metrics"]
    d = figures.forecast_data()
    assert d["model_mae"] == m["gradient_boosting"]["mae_days"]
    assert d["registered_mae"] == m["registered_lead_time"]["mae_days"]
    assert d["model_ba"] == m["gradient_boosting"]["balanced_accuracy_late"]
    assert d["registered_ba"] == m["registered_lead_time"]["balanced_accuracy_late"] == 0.5
    assert d["linear_mae"] == m["linear_regression"]["mae_days"]  # the slightly lower test MAE is reported too
    assert d["chosen_model"] == _result("forecast_metrics")["chosen_model"] == "gradient_boosting"


# --- 2. QAOA against random guessing -------------------------------------------------------------


def test_qaoa_versus_random_uses_the_official_ideal_p1_books() -> None:
    ideal = _result("qaoa_ideal")
    d = figures.qaoa_vs_random_data()
    books = ideal["books"]
    assert d["p_optimum"] == [b["by_p"]["1"]["p_optimum"] for b in books]
    assert d["p_feasible"] == [b["by_p"]["1"]["p_feasible"] for b in books]
    assert d["uniform_p_feasible"] == [b["uniform"]["p_feasible"] for b in books]
    assert d["uniform_p_optimum"] == qaoa.UNIFORM_P_OPTIMUM == ideal["uniform_p_optimum"]
    assert d["median_p_optimum"] == ideal["summary_by_p"]["1"]["median_p_optimum"]
    assert d["median_p_feasible"] == ideal["summary_by_p"]["1"]["median_p_feasible"]
    assert d["median_uniform_p_feasible"] == ideal["median_uniform_p_feasible"]
    assert d["median_p_optimum"] == pytest.approx(statistics.median(d["p_optimum"]))
    assert len(books) == qaoa.N_IDEAL_BOOKS


def test_qaoa_versus_random_says_how_qaoa_fits_the_overtime() -> None:
    # The block counts are derived once, in results/demo_plan.json (src/demo.py, tested there).
    s = _result("demo_plan")["summary"]
    d = figures.qaoa_vs_random_data()
    assert d["median_mean_blocks"] == s["qaoa_median_mean_blocks"]
    assert d["uniform_median_mean_blocks"] == s["uniform_median_mean_blocks"]
    assert d["max_decision_blocks"] == s["qaoa_max_decision_blocks"]
    assert d["capacity_blocks"] == _result("demo_plan")["capacity_blocks"]


def test_qaoa_versus_random_figure_prints_the_block_counts() -> None:
    from scripts import make_figures

    d = figures.qaoa_vs_random_data()
    for fmt in make_figures.FORMATS:
        fig = make_figures.fig2_qaoa_vs_random(fmt)
        text = " ".join(" ".join(t.get_text().split()) for t in fig.findobj(matplotlib.text.Text))  # undo wrapping
        # Same two decimals as the demo and the docs.
        assert f"{d['median_mean_blocks']:.2f} blocks" in text and f"{d['uniform_median_mean_blocks']:.2f}" in text
        assert "5.71 blocks" in text and "7.75" in text
        assert f"{d['max_decision_blocks']} of the {d['capacity_blocks']} blocks" in text
        make_figures.plt.close(fig)


# --- 3. Rules and QAOA against the optimum -------------------------------------------------------


def test_hit_rates_state_how_many_books_each_method_was_measured_on() -> None:
    batch, ideal = _result("order_book_batch"), _result("qaoa_ideal")
    d = {m["key"]: m for m in figures.hit_rate_data()}
    assert list(d) == ["greedy_value_per_block", "highest_risk", "earliest_due_date", "qaoa_ideal_p1"]
    for rule in ("greedy_value_per_block", "highest_risk", "earliest_due_date"):
        assert d[rule]["hit_rate"] == pytest.approx(1 - batch["rules"][rule]["miss_rate"])
        assert d[rule]["mean_gap_pct"] == batch["rules"][rule]["mean_gap_pct"]
        assert d[rule]["n_books"] == batch["n_books"] == 200
    books = ideal["books"]
    assert d["qaoa_ideal_p1"]["n_books"] == len(books) == 20  # QAOA ran on the pre-registered sub-batch only
    assert d["qaoa_ideal_p1"]["hit_rate"] == sum(b["by_p"]["1"]["decision_is_optimum"] for b in books) / 20
    assert d["qaoa_ideal_p1"]["hit_rate"] == ideal["summary_by_p"]["1"]["optimum_hits"] / 20
    gaps = [100 * (1 - b["by_p"]["1"]["decision_ratio"]) for b in books]
    assert d["qaoa_ideal_p1"]["mean_gap_pct"] == pytest.approx(statistics.mean(gaps))
    assert d["greedy_value_per_block"]["hit_rate"] == pytest.approx(0.885)
    assert 1 - d["earliest_due_date"]["hit_rate"] == pytest.approx(0.855)


# --- 4. Circuit cost -----------------------------------------------------------------------------


def test_circuit_cost_comes_from_the_formulation_and_the_transpiled_showcase() -> None:
    noisy, cvar = _result("qaoa_noisy"), _result("qaoa_cvar_noisy")
    showcase = next(b for b in noisy["books"] if b["showcase"])
    showcase_cvar = next(b for b in cvar["books"] if b["showcase"])
    d = figures.circuit_data()
    index = _result("order_book_batch")["showcase"]["index"]
    book = order_book.sample_books(order_book.build_context(), n_books=index + 1)[index]
    problem = qaoa.prepare(qubo.from_book(book))
    couplings = sum(1 for label in problem.cost_operator.paulis.to_labels() if label.count("Z") == 2)
    assert couplings == qubo.N_QUBITS * (qubo.N_QUBITS - 1) // 2 == 55  # the penalty couples every pair
    assert d["couplings"] == couplings
    assert d["logical_two_qubit_gates_p1"] == 2 * couplings  # one RZZ = two CZ, before any routing
    assert d["two_qubit_gates_p1"] == showcase["circuit"]["two_qubit_gates"] == 194
    assert d["depth_p1"] == showcase["circuit"]["depth"] == 300
    assert d["cvar_p"] == cvar["p"] == 3
    assert d["cvar_two_qubit_gates"] == showcase_cvar["circuit"]["two_qubit_gates"] == 666
    assert d["cvar_depth"] == showcase_cvar["circuit"]["depth"]
    assert d["fake_backend"] == noisy["fake_backend"]


# --- 5. Transparency: the angle-search defect ---------------------------------------------------


def test_first_run_file_is_the_exact_result_of_the_first_commit() -> None:
    saved = (ROOT / figures.FIRST_RUN_PATH).read_bytes()
    assert hashlib.sha256(saved).hexdigest() == FIRST_RUN_SHA256  # checked everywhere, CI's shallow clone too
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("no git history in this copy")
    blob = subprocess.run(
        ["git", "show", f"{FIRST_RUN_COMMIT}:results/qaoa_ideal.json"], cwd=ROOT, capture_output=True, check=False
    )
    if blob.returncode != 0:
        pytest.skip("shallow clone without the first-run commit")
    assert hashlib.sha256(saved).hexdigest() == hashlib.sha256(blob.stdout).hexdigest()


def test_defect_figure_shows_both_runs_and_marks_the_official_one() -> None:
    d = figures.defect_data()
    first = json.loads((ROOT / figures.FIRST_RUN_PATH).read_text(encoding="utf-8"))
    official = _result("qaoa_ideal")
    assert d["official"] == "after" and d["after"]["verdict"] == official["verdict"] == "partial success"
    assert d["before"]["verdict"] == first["verdict"] == "failure"
    for run, source in (("before", first), ("after", official)):
        expected = [[b["by_p"][str(p)]["expected_energy"] for p in (1, 2, 3)] for b in source["books"]]
        assert d[run]["energies"] == expected
        assert d[run]["median_p_optimum"] == source["summary_by_p"]["1"]["median_p_optimum"]
    assert d["before"]["non_monotone"] == 15 and d["after"]["non_monotone"] == 0  # as in the change log


# --- Rendering -----------------------------------------------------------------------------------


def _size(path: Path) -> tuple[int, int]:
    height, width = mpimg.imread(path).shape[:2]
    return width, height


@pytest.fixture(scope="module")
def rendered(tmp_path_factory) -> Path:
    from scripts import make_figures

    out = tmp_path_factory.mktemp("figures")
    make_figures.render_all(out)
    return out


def test_every_figure_is_written_in_both_formats(rendered) -> None:
    from scripts import make_figures

    for name in make_figures.FIGURES:
        for fmt, size in make_figures.FORMATS.items():
            path = rendered / f"{name}_{fmt}.png"
            assert path.exists(), path.name
            assert _size(path) == size, path.name
    assert _size(rendered / "social_preview.png") == make_figures.SOCIAL_SIZE


def test_rendering_is_reproducible_byte_for_byte(rendered, tmp_path) -> None:
    from scripts import make_figures

    make_figures.render_all(tmp_path)
    for path in sorted(rendered.glob("*.png")):
        assert (tmp_path / path.name).read_bytes() == path.read_bytes(), path.name


def test_committed_figures_match_the_code(rendered) -> None:
    # Drift guard: the PNGs in figures/ show exactly what the script draws from today's results.
    # Pixels, not bytes: the PNG compression may differ between image-library builds.
    for path in sorted(rendered.glob("*.png")):
        committed = ROOT / "figures" / path.name
        assert committed.exists(), path.name
        assert np.array_equal(mpimg.imread(committed), mpimg.imread(path)), path.name
