"""Runs the pre-registered QAOA layers and saves their results.

Layer 1 (ideal): the first 20 books of the batch, depths p = 1, 2, 3, exact probabilities;
the depth is chosen by the pre-registered rule and the verdict read from the plan's table.
Layer 2 (noisy): the showcase plus five other books, at the chosen depth and with the
ideal-layer angles, on Aer with the noise model of the pre-registered fake Heron backend.

Run from the repository root::

    python -m src.experiment ideal    # writes results/qaoa_ideal.json
    python -m src.experiment noisy    # needs the ideal results; writes results/qaoa_noisy.json

Secondary analysis (decided after seeing the primary result; never replaces it): the same two
layers with the CVaR objective at alpha = 0.1::

    python -m src.experiment cvar-ideal   # writes results/qaoa_cvar_ideal.json
    python -m src.experiment cvar-noisy   # writes results/qaoa_cvar_noisy.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from src import order_book, qaoa, qubo

ROOT = Path(__file__).resolve().parents[1]
IDEAL_PATH = ROOT / "results" / "qaoa_ideal.json"
NOISY_PATH = ROOT / "results" / "qaoa_noisy.json"
CVAR_IDEAL_PATH = ROOT / "results" / "qaoa_cvar_ideal.json"
CVAR_NOISY_PATH = ROOT / "results" / "qaoa_cvar_noisy.json"


def _save(payload: dict, path: Path) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def load(path: Path) -> dict:
    """Read a saved results file.

    Parameters
    ----------
    path : pathlib.Path
        ``IDEAL_PATH`` or ``NOISY_PATH``.

    Returns
    -------
    dict
        The saved payload.
    """
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _rule_comparison(book: order_book.Book, decision_value: float) -> dict:
    """Value of each planning rule, and whether the QAOA decision is at least as good."""
    out = {}
    for name, rule in order_book.RULES.items():
        value = rule(book).value
        out[name] = {"value": float(value), "qaoa_at_least_as_good": bool(decision_value >= value - 1e-12)}
    return out


def run_ideal(books: list[order_book.Book], cvar_alpha: float | None = None) -> dict:
    """Ideal layer over the QAOA sub-batch.

    Parameters
    ----------
    books : list of order_book.Book
        The batch in seed order; the first ``qaoa.N_IDEAL_BOOKS`` are used.
    cvar_alpha : float, optional
        Optimize CVaR at this ``alpha`` instead of the expected energy (secondary analysis).

    Returns
    -------
    dict
        Per-book metrics and angles for every depth, medians, the chosen depth and the verdict.
    """
    rows = []
    for index, book in enumerate(books[: qaoa.N_IDEAL_BOOKS]):
        problem = qaoa.prepare(qubo.from_book(book))
        base = qaoa.uniform_baseline(problem)
        by_p = {}
        # Angles are searched on the exact simulator only (pre-registered); the same angles are
        # reused unchanged by the noisy layer and the hardware run. Each deeper circuit also starts
        # from the previous angles padded with a zero layer (exactly the previous energy) and from
        # INTERP; with each start keeping its better point, the best energy cannot rise with depth.
        results = qaoa.optimize_depths(problem, cvar_alpha=cvar_alpha)
        for p in qaoa.P_VALUES:
            opt = results[p]
            m = qaoa.metrics(problem, qaoa.simulate(problem, opt.params))
            m["feasible_gain"] = m["p_feasible"] - base["p_feasible"]
            m["rules"] = _rule_comparison(book, m["decision_value"])
            by_p[str(p)] = {
                **m,
                "params": [float(x) for x in opt.params],
                "expected_energy": qaoa.expected_energy(problem, opt.params),
                "objective_value": opt.energy,
                "n_evaluations": opt.n_evaluations,
                "n_starts": opt.n_starts,
                "winning_start": ("interp", "padded previous")[opt.best_start]
                if p > 1 and opt.best_start < 2
                else "random",
            }
        rows.append(
            {
                "index": index,
                "optimum": list(problem.optimum),
                "optimum_value": float(problem.decision_values[problem.optimum_index]),
                "uniform": base,
                "hamiltonian_scale": problem.scale,
                "by_p": by_p,
            }
        )
        print(f"book {index}: " + ", ".join(f"p={p} P(opt)={by_p[str(p)]['p_optimum']:.4f}" for p in qaoa.P_VALUES))

    summary = {}
    for p in qaoa.P_VALUES:
        col = [r["by_p"][str(p)] for r in rows]
        summary[str(p)] = {
            "median_p_optimum": float(np.median([c["p_optimum"] for c in col])),
            "median_p_feasible": float(np.median([c["p_feasible"] for c in col])),
            "median_feasible_gain": float(np.median([c["feasible_gain"] for c in col])),
            "optimum_hits": int(sum(c["decision_is_optimum"] for c in col)),
            "median_decision_ratio": float(np.median([c["decision_ratio"] for c in col])),
            "min_decision_ratio": float(np.min([c["decision_ratio"] for c in col])),
            "median_best_sample_ratio": float(np.median([c["best_sample_ratio"] for c in col])),
            "qaoa_at_least_as_good_as": {
                name: int(sum(c["rules"][name]["qaoa_at_least_as_good"] for c in col)) for name in order_book.RULES
            },
        }
    chosen = qaoa.choose_p({p: summary[str(p)]["median_p_optimum"] for p in qaoa.P_VALUES})
    col = [r["by_p"][str(chosen)] for r in rows]
    verdict = qaoa.verdict_ideal(
        [c["p_optimum"] for c in col],
        [c["feasible_gain"] for c in col],
        hits=int(sum(c["decision_is_optimum"] for c in col)),
    )
    return {
        "layer": "ideal (exact statevector)",
        "objective": "expected energy" if cvar_alpha is None else f"CVaR, alpha = {cvar_alpha}",
        "analysis": "primary (pre-registered)"
        if cvar_alpha is None
        else "secondary (decided after the primary result)",
        "n_books": len(rows),
        "uniform_p_optimum": qaoa.UNIFORM_P_OPTIMUM,
        "median_uniform_p_feasible": float(np.median([r["uniform"]["p_feasible"] for r in rows])),
        "summary_by_p": summary,
        "chosen_p": chosen,
        "verdict": verdict,
        "books": rows,
    }


def run_noisy(books: list[order_book.Book], ideal: dict, showcase: int) -> dict:
    """Noisy layer: chosen depth, ideal-layer angles, fake Heron noise, 4,096 shots.

    Parameters
    ----------
    books : list of order_book.Book
        The batch in seed order.
    ideal : dict
        Output of :func:`run_ideal`.
    showcase : int
        Index of the showcase book.

    Returns
    -------
    dict
        Fake-backend choice with its numbers, per-book metrics, circuit cost and the verdict.
    """
    summaries = qaoa.fake_backend_summaries()
    name = qaoa.choose_fake_backend(summaries)
    backend = qaoa.load_fake_backend(name)
    p = ideal["chosen_p"]
    rows = []
    for index in qaoa.noisy_book_indices(showcase):
        problem = qaoa.prepare(qubo.from_book(books[index]))
        ideal_row = ideal["books"][index]["by_p"][str(p)]
        run = qaoa.run_noisy(problem, np.array(ideal_row["params"]), backend)
        m = qaoa.metrics(problem, run.probabilities, resample=False)  # measured shots
        m["rules"] = _rule_comparison(books[index], m["decision_value"])
        rows.append(
            {
                "index": index,
                "showcase": index == showcase,
                **m,
                "ideal_p_optimum": ideal_row["p_optimum"],
                "fraction_of_ideal": m["p_optimum"] / ideal_row["p_optimum"] if ideal_row["p_optimum"] > 0 else 0.0,
                "uniform_p_feasible": qaoa.uniform_baseline(problem)["p_feasible"],
                "circuit": {
                    "depth": run.depth,
                    "two_qubit_gates": run.two_qubit_gates,
                    "initial_layout": run.initial_layout,
                    "final_layout": run.layout,
                },
                "simulation": {
                    "simulated_qubits": run.simulated_qubits,
                    "active_qubits": run.active_qubits,
                    "required_memory_mb": run.required_memory_mb,
                    "method": run.method,
                },
            }
        )
        print(
            f"book {index}: P(opt)={m['p_optimum']:.4f} (ideal {ideal_row['p_optimum']:.4f}), "
            f"depth {run.depth}, 2q {run.two_qubit_gates}"
        )
    verdict = qaoa.verdict_noisy([r["p_optimum"] for r in rows], [r["fraction_of_ideal"] for r in rows])
    return {
        "layer": "noisy simulator (Aer with the fake backend's noise model)",
        "objective": ideal.get("objective", "expected energy"),
        "analysis": ideal.get("analysis", "primary (pre-registered)"),
        "fake_backend_candidates": summaries,
        "fake_backend_rule": "lowest median CZ error; within 5 %, lowest median readout error",
        "fake_backend": name,
        "p": p,
        "shots": qaoa.SHOTS,
        "optimization_level": qaoa.OPTIMIZATION_LEVEL,
        "seed": qaoa.SEED,
        "uniform_p_optimum": qaoa.UNIFORM_P_OPTIMUM,
        "median_p_optimum": float(np.median([r["p_optimum"] for r in rows])),
        "median_fraction_of_ideal": float(np.median([r["fraction_of_ideal"] for r in rows])),
        "verdict": verdict,
        "books": rows,
    }


def main(argv: list[str]) -> int:
    """Command-line entry point.

    Parameters
    ----------
    argv : list of str
        ``["ideal"]``, ``["noisy"]``, ``["cvar-ideal"]`` or ``["cvar-noisy"]``.

    Returns
    -------
    int
        Exit status.
    """
    books = order_book.sample_books(order_book.build_context())
    showcase = order_book.load_results()["showcase"]["index"]
    if argv[:1] == ["ideal"]:
        payload = run_ideal(books)
        _save(payload, IDEAL_PATH)
    elif argv[:1] == ["noisy"]:
        payload = run_noisy(books, load(IDEAL_PATH), showcase)
        _save(payload, NOISY_PATH)
    elif argv[:1] == ["cvar-ideal"]:
        payload = run_ideal(books, cvar_alpha=qaoa.CVAR_ALPHA)
        _save(payload, CVAR_IDEAL_PATH)
    elif argv[:1] == ["cvar-noisy"]:
        payload = run_noisy(books, load(CVAR_IDEAL_PATH), showcase)
        _save(payload, CVAR_NOISY_PATH)
    else:
        print(__doc__)
        return 2
    print("verdict:", payload["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
